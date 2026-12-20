#include "VideoTranscoder.h"

#include "EffectProcessor.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavcodec/defs.h>
#include <libavfilter/avfilter.h>
#include <libavfilter/buffersink.h>
#include <libavfilter/buffersrc.h>
#include <libavformat/avformat.h>
#include <libavutil/dict.h>
#include <libavutil/error.h>
#include <libavutil/frame.h>
#include <libavutil/hwcontext.h>
#include <libavutil/mathematics.h>
#include <libavutil/mem.h>
#include <libavutil/opt.h>
#include <libavutil/pixdesc.h>
#include <libswscale/swscale.h>
}

#include <algorithm>
#include <cstdint>
#include <csignal>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
    std::string ffmpegError(int error) {
        char message[AV_ERROR_MAX_STRING_SIZE] = {};
        av_strerror(error, message, sizeof(message));
        return message;
    }

    void checkAv(int result, const std::string &operation) {
        if (result < 0) {
            throw std::runtime_error(operation + ": " + ffmpegError(result));
        }
    }

    void copyMetadata(
        AVDictionary **destination,
        const AVDictionary *source,
        const char *operation) {
        checkAv(av_dict_copy(destination, source, 0), operation);
    }

    void copyChapters(const AVFormatContext *input, AVFormatContext *output) {
        if (input->nb_chapters == 0) {
            return;
        }
        output->chapters = static_cast<AVChapter **>(
            av_calloc(input->nb_chapters, sizeof(*output->chapters)));
        if (output->chapters == nullptr) {
            throw std::runtime_error("Could not allocate output chapters");
        }

        for (unsigned int i = 0; i < input->nb_chapters; ++i) {
            const AVChapter *inputChapter = input->chapters[i];
            if (inputChapter == nullptr) {
                throw std::runtime_error("Input contains an invalid chapter");
            }
            AVChapter *outputChapter =
                    static_cast<AVChapter *>(av_mallocz(sizeof(*outputChapter)));
            if (outputChapter == nullptr) {
                throw std::runtime_error("Could not allocate an output chapter");
            }
            output->chapters[i] = outputChapter;
            output->nb_chapters = i + 1;
            outputChapter->id = inputChapter->id;
            outputChapter->time_base = inputChapter->time_base;
            outputChapter->start = inputChapter->start;
            outputChapter->end = inputChapter->end;
            copyMetadata(
                &outputChapter->metadata, inputChapter->metadata, "Copy chapter metadata");
        }
    }

    void appendProcessingMetadata(
        AVFormatContext *output,
        const FrameEffect &effect,
        int inputWidth,
        int inputHeight) {
        const std::vector<std::string> descriptions =
                effect.processingMetadata(inputWidth, inputHeight);
        if (descriptions.empty()) {
            return;
        }

        std::string marker = "nvConvert: ";
        for (std::size_t i = 0; i < descriptions.size(); ++i) {
            if (i != 0) {
                marker += "; ";
            }
            marker += descriptions[i];
        }
        const AVDictionaryEntry *existing =
                av_dict_get(output->metadata, "comment", nullptr, 0);
        if (existing != nullptr && existing->value != nullptr && *existing->value != '\0') {
            marker = std::string(existing->value) + "\n" + marker;
        }
        checkAv(
            av_dict_set(&output->metadata, "comment", marker.c_str(), 0),
            "Add nvConvert processing metadata");
    }

    bool isHdrTransfer(AVColorTransferCharacteristic transfer) {
        return transfer == AVCOL_TRC_SMPTE2084 ||
               transfer == AVCOL_TRC_ARIB_STD_B67;
    }

    bool hasHdrMetadata(const AVFrame &frame) {
        constexpr AVFrameSideDataType hdrSideData[] = {
            AV_FRAME_DATA_MASTERING_DISPLAY_METADATA,
            AV_FRAME_DATA_CONTENT_LIGHT_LEVEL,
            AV_FRAME_DATA_DYNAMIC_HDR_PLUS,
            AV_FRAME_DATA_DOVI_METADATA,
        };
        for (const AVFrameSideDataType type: hdrSideData) {
            if (av_frame_get_side_data(&frame, type) != nullptr) {
                return true;
            }
        }
        return false;
    }

    void rejectHdrInput(
        const AVFrame &frame,
        AVColorTransferCharacteristic streamTransfer) {
        const AVColorTransferCharacteristic transfer =
                frame.color_trc != AVCOL_TRC_UNSPECIFIED
                    ? frame.color_trc
                    : streamTransfer;
        if (isHdrTransfer(transfer) || hasHdrMetadata(frame)) {
            throw std::runtime_error(
                "TrueHDR expects SDR input; the source is tagged as PQ/HLG or carries HDR metadata");
        }
    }

    struct InputFormatDeleter {
        void operator()(AVFormatContext *context) const {
            if (context != nullptr) {
                avformat_close_input(&context);
            }
        }
    };

    struct OutputFormatDeleter {
        void operator()(AVFormatContext *context) const {
            if (context != nullptr) {
                if (context->pb != nullptr) {
                    avio_closep(&context->pb);
                }
                avformat_free_context(context);
            }
        }
    };

    struct CodecContextDeleter {
        void operator()(AVCodecContext *context) const {
            avcodec_free_context(&context);
        }
    };

    struct FrameDeleter {
        void operator()(AVFrame *frame) const {
            av_frame_free(&frame);
        }
    };

    struct PacketDeleter {
        void operator()(AVPacket *packet) const {
            av_packet_free(&packet);
        }
    };

    struct BufferRefDeleter {
        void operator()(AVBufferRef *reference) const {
            av_buffer_unref(&reference);
        }
    };

    struct SwsContextDeleter {
        void operator()(SwsContext *context) const {
            sws_freeContext(context);
        }
    };

    using InputFormatPtr = std::unique_ptr<AVFormatContext, InputFormatDeleter>;
    using OutputFormatPtr = std::unique_ptr<AVFormatContext, OutputFormatDeleter>;
    using CodecContextPtr = std::unique_ptr<AVCodecContext, CodecContextDeleter>;
    using FramePtr = std::unique_ptr<AVFrame, FrameDeleter>;
    using PacketPtr = std::unique_ptr<AVPacket, PacketDeleter>;
    using BufferRefPtr = std::unique_ptr<AVBufferRef, BufferRefDeleter>;
    using SwsContextPtr = std::unique_ptr<SwsContext, SwsContextDeleter>;

    volatile std::sig_atomic_t g_interrupted = 0;

    void handleInterrupt(int) {
        g_interrupted = 1;
    }

    int ffmpegInterruptCallback(void *) {
        return g_interrupted != 0;
    }

    class InterruptHandler {
    public:
        InterruptHandler()
            : previousSigint_(std::signal(SIGINT, handleInterrupt))
              , previousSigterm_(SIG_ERR) {
            if (previousSigint_ == SIG_ERR) {
                throw std::runtime_error("Could not install interrupt signal handlers");
            }
            previousSigterm_ = std::signal(SIGTERM, handleInterrupt);
            if (previousSigterm_ == SIG_ERR) {
                std::signal(SIGINT, previousSigint_);
                throw std::runtime_error("Could not install interrupt signal handlers");
            }
            g_interrupted = 0;
        }

        ~InterruptHandler() {
            std::signal(SIGINT, previousSigint_);
            std::signal(SIGTERM, previousSigterm_);
        }

        InterruptHandler(const InterruptHandler &) = delete;

        InterruptHandler &operator=(const InterruptHandler &) = delete;

    private:
        using SignalHandler = void (*)(int);
        SignalHandler previousSigint_;
        SignalHandler previousSigterm_;
    };

    std::string formatTimestamp(int64_t microseconds) {
        const int64_t hours = microseconds / 3'600'000'000LL;
        microseconds %= 3'600'000'000LL;
        const int64_t minutes = microseconds / 60'000'000LL;
        microseconds %= 60'000'000LL;
        const int64_t seconds = microseconds / 1'000'000LL;
        const int64_t fraction = microseconds % 1'000'000LL;
        std::ostringstream value;
        value << std::setfill('0') << std::setw(2) << hours << ':'
                << std::setw(2) << minutes << ':' << std::setw(2) << seconds
                << '.' << std::setw(6) << fraction;
        return value.str();
    }

    std::string formatProgressTime(int64_t microseconds) {
        int64_t centiseconds = microseconds / 10'000;
        if (microseconds % 10'000 >= 5'000) {
            ++centiseconds;
        }
        const int64_t hours = centiseconds / 360'000;
        centiseconds %= 360'000;
        const int64_t minutes = centiseconds / 6'000;
        centiseconds %= 6'000;
        const int64_t seconds = centiseconds / 100;
        const int64_t fraction = centiseconds % 100;
        std::ostringstream value;
        value << std::setfill('0') << std::setw(2) << hours << ':'
                << std::setw(2) << minutes << ':' << std::setw(2) << seconds
                << '.' << std::setw(2) << fraction;
        return value.str();
    }

    class ProgressReporter {
    public:
        ProgressReporter(int64_t durationUs, bool machineReadable)
            : durationUs_(durationUs),
              machineReadable_(machineReadable),
              startedAt_(Clock::now()),
              lastUpdateAt_(startedAt_) {
        }

        void update(int64_t frames, int64_t pts, AVRational timeBase, int64_t size, bool force, bool end) {
            const auto now = Clock::now();
            if (firstPts_ == AV_NOPTS_VALUE && pts != AV_NOPTS_VALUE) {
                firstPts_ = pts;
            }
            if (!force && now - lastUpdateAt_ < std::chrono::seconds(1)) {
                return;
            }
            lastUpdateAt_ = now;
            int64_t outputTimeUs = 0;
            if (pts != AV_NOPTS_VALUE && firstPts_ != AV_NOPTS_VALUE) {
                outputTimeUs = av_rescale_q(pts - firstPts_, timeBase, AV_TIME_BASE_Q);
                if (outputTimeUs < 0) {
                    outputTimeUs = 0;
                }
            }
            const double elapsed =
                    std::chrono::duration<double>(now - startedAt_).count();
            const double fps = elapsed > 0.0 ? static_cast<double>(frames) / elapsed : 0.0;
            const double speed = elapsed > 0.0
                                     ? static_cast<double>(outputTimeUs) / (elapsed * AV_TIME_BASE)
                                     : 0.0;

            if (machineReadable_) {
                std::cout << "frame=" << frames << '\n'
                        << "fps=" << std::fixed << std::setprecision(2) << fps << '\n'
                        << "out_time_us=" << outputTimeUs << '\n'
                        << "out_time=" << formatTimestamp(outputTimeUs) << '\n'
                        << "total_size=" << size << '\n'
                        << "speed=" << std::fixed << std::setprecision(3) << speed << "x\n";
                if (durationUs_ > 0) {
                    const double percent = 100.0 * outputTimeUs / durationUs_;
                    std::cout << "progress_percent=" << std::fixed << std::setprecision(2)
                            << percent << '\n';
                }
                std::cout << "progress=" << (end ? "end" : "continue") << '\n' << std::flush;
            } else {
                std::cerr << "\rframe=" << frames
                        << " fps=" << std::fixed << std::setprecision(2) << fps
                        << " time=" << formatProgressTime(outputTimeUs)
                        << " speed=" << std::fixed << std::setprecision(2) << speed << "x"
                        << " size=";
                if (size >= 0) {
                    std::cerr << std::fixed << std::setprecision(2)
                            << static_cast<double>(size) / 1'000'000.0 << "MB";
                } else {
                    std::cerr << "N/A";
                }
                if (durationUs_ > 0) {
                    std::cerr << " progress=" << std::fixed << std::setprecision(1)
                            << (100.0 * outputTimeUs / durationUs_) << '%';
                }
                std::cerr << (end ? '\n' : ' ') << std::flush;
            }
        }

    private:
        using Clock = std::chrono::steady_clock;
        int64_t durationUs_;
        bool machineReadable_;
        Clock::time_point startedAt_;
        Clock::time_point lastUpdateAt_;
        int64_t firstPts_ = AV_NOPTS_VALUE;
    };

    AVPixelFormat getCudaPixelFormat(AVCodecContext *, const AVPixelFormat *formats) {
        for (const AVPixelFormat *format = formats; *format != AV_PIX_FMT_NONE; ++format) {
            if (*format == AV_PIX_FMT_CUDA) {
                return *format;
            }
        }
        return AV_PIX_FMT_NONE;
    }

    const char *nvencEncoderName(AVCodecID codecId) {
        switch (codecId) {
            case AV_CODEC_ID_H264:
                return "h264_nvenc";
            case AV_CODEC_ID_HEVC:
                return "hevc_nvenc";
            case AV_CODEC_ID_AV1:
                return "av1_nvenc";
            default:
                return nullptr;
        }
    }

    bool isNvencEncoder(const AVCodec *codec) {
        return codec != nullptr &&
               std::string(codec->name).find("_nvenc") != std::string::npos &&
               (codec->id == AV_CODEC_ID_H264 || codec->id == AV_CODEC_ID_HEVC ||
                codec->id == AV_CODEC_ID_AV1);
    }

    bool exceeds4kResolution(int width, int height) {
        return std::max(width, height) > 3840 || std::min(width, height) > 2160;
    }

    int sourceBitDepth(
        const AVCodecParameters *parameters,
        const AVCodecContext *decoderContext) {
        const AVPixelFormat decoderFormats[] = {
            decoderContext->sw_pix_fmt,
            decoderContext->pix_fmt,
            static_cast<AVPixelFormat>(parameters->format)
        };
        for (const AVPixelFormat format: decoderFormats) {
            const AVPixFmtDescriptor *descriptor = av_pix_fmt_desc_get(format);
            if (descriptor != nullptr && descriptor->nb_components > 0) {
                return descriptor->comp[0].depth;
            }
        }
        if (decoderContext->bits_per_raw_sample > 0) {
            return decoderContext->bits_per_raw_sample;
        }
        if (parameters->bits_per_raw_sample > 0) {
            return parameters->bits_per_raw_sample;
        }
        if (parameters->codec_id == AV_CODEC_ID_HEVC &&
            parameters->profile == AV_PROFILE_HEVC_MAIN_10) {
            return 10;
        }
        if (parameters->codec_id == AV_CODEC_ID_H264 &&
            parameters->profile == AV_PROFILE_H264_HIGH_10) {
            return 10;
        }
        return 8;
    }

    const AVCodec *findSoftwareEncoder(AVCodecID codecId) {
        if (codecId == AV_CODEC_ID_H264) {
            const AVCodec *openh264 = avcodec_find_encoder_by_name("libopenh264");
            if (openh264 != nullptr) {
                return openh264;
            }
        }

        void *iterator = nullptr;
        const AVCodec *codec = nullptr;
        while ((codec = av_codec_iterate(&iterator)) != nullptr) {
            if (av_codec_is_encoder(codec) && codec->id == codecId &&
                (codec->capabilities & AV_CODEC_CAP_HARDWARE) == 0 &&
                std::string(codec->name).find("_nvenc") == std::string::npos) {
                return codec;
            }
        }
        return nullptr;
    }

    int swsColorspaceId(AVColorSpace colorspace, int height) {
        switch (colorspace) {
            case AVCOL_SPC_BT709:
                return SWS_CS_ITU709;
            case AVCOL_SPC_BT2020_NCL:
            case AVCOL_SPC_BT2020_CL:
                return SWS_CS_BT2020;
            case AVCOL_SPC_FCC:
                return SWS_CS_FCC;
            case AVCOL_SPC_SMPTE240M:
                return SWS_CS_SMPTE240M;
            case AVCOL_SPC_BT470BG:
            case AVCOL_SPC_SMPTE170M:
                return SWS_CS_ITU601;
            default:
                return height >= 720 ? SWS_CS_ITU709 : SWS_CS_ITU601;
        }
    }

    FramePtr makeFrame() {
        FramePtr frame(av_frame_alloc());
        if (!frame) {
            throw std::runtime_error("Could not allocate an FFmpeg frame");
        }
        return frame;
    }

    PacketPtr makePacket() {
        PacketPtr packet(av_packet_alloc());
        if (!packet) {
            throw std::runtime_error("Could not allocate an FFmpeg packet");
        }
        return packet;
    }

    struct FilterGraphDeleter {
        void operator()(AVFilterGraph *graph) const {
            avfilter_graph_free(&graph);
        }
    };

    using FilterGraphPtr = std::unique_ptr<AVFilterGraph, FilterGraphDeleter>;

    class VideoFilter {
    public:
        VideoFilter(
            std::string description,
            AVRational inputTimeBase,
            AVRational inputFrameRate,
            AVRational inputSampleAspectRatio)
            : description_(std::move(description)),
              inputTimeBase_(inputTimeBase),
              inputFrameRate_(inputFrameRate),
              inputSampleAspectRatio_(inputSampleAspectRatio) {
        }

        void process(const AVFrame &frame, int64_t pts, const FrameSink &sink) {
            if (graph_ == nullptr) {
                initialize(frame);
            }

            FramePtr filterInput = makeFrame();
            checkAv(av_frame_ref(filterInput.get(), &frame), "Reference frame for video filter");
            filterInput->pts = pts;
            checkAv(
                av_buffersrc_add_frame_flags(
                    source_, filterInput.get(), AV_BUFFERSRC_FLAG_KEEP_REF),
                "Submit frame to FFmpeg video filter");
            drain(sink);
        }

        void finish(const FrameSink &sink) {
            if (graph_ == nullptr) {
                return;
            }
            checkAv(av_buffersrc_add_frame_flags(source_, nullptr, 0), "Flush FFmpeg video filter");
            drain(sink);
        }

    private:
        void initialize(const AVFrame &frame) {
            const char *pixelFormat = av_get_pix_fmt_name(
                static_cast<AVPixelFormat>(frame.format));
            if (pixelFormat == nullptr) {
                throw std::runtime_error("Could not determine pixel format for FFmpeg video filter");
            }
            AVRational sampleAspectRatio = frame.sample_aspect_ratio;
            if (sampleAspectRatio.num <= 0 || sampleAspectRatio.den <= 0) {
                sampleAspectRatio = inputSampleAspectRatio_;
            }
            if (sampleAspectRatio.num <= 0 || sampleAspectRatio.den <= 0) {
                sampleAspectRatio = AVRational{1, 1};
            }
            std::ostringstream arguments;
            arguments << "video_size=" << frame.width << 'x' << frame.height
                    << ":pix_fmt=" << pixelFormat
                    << ":time_base=" << inputTimeBase_.num << '/' << inputTimeBase_.den
                    << ":pixel_aspect=" << sampleAspectRatio.num << '/'
                    << sampleAspectRatio.den;
            if (inputFrameRate_.num > 0 && inputFrameRate_.den > 0) {
                arguments << ":frame_rate=" << inputFrameRate_.num << '/'
                        << inputFrameRate_.den;
            }

            FilterGraphPtr graph(avfilter_graph_alloc());
            if (graph == nullptr) {
                throw std::runtime_error("Could not allocate FFmpeg video filter graph");
            }
            AVFilterContext *source = nullptr;
            AVFilterContext *sink = nullptr;
            checkAv(
                avfilter_graph_create_filter(
                    &source, avfilter_get_by_name("buffer"), "nvconvert_in",
                    arguments.str().c_str(), nullptr, graph.get()),
                "Create FFmpeg video filter input");
            checkAv(
                avfilter_graph_create_filter(
                    &sink, avfilter_get_by_name("buffersink"), "nvconvert_out",
                    nullptr, nullptr, graph.get()),
                "Create FFmpeg video filter output");

            AVBufferSrcParameters *sourceParameters = av_buffersrc_parameters_alloc();
            if (sourceParameters == nullptr) {
                throw std::runtime_error("Could not allocate FFmpeg filter input parameters");
            }
            sourceParameters->format = frame.format;
            sourceParameters->width = frame.width;
            sourceParameters->height = frame.height;
            sourceParameters->time_base = inputTimeBase_;
            sourceParameters->sample_aspect_ratio = sampleAspectRatio;
            if (inputFrameRate_.num > 0 && inputFrameRate_.den > 0) {
                sourceParameters->frame_rate = inputFrameRate_;
            }
            sourceParameters->color_space = frame.colorspace;
            sourceParameters->color_range = frame.color_range;
            sourceParameters->alpha_mode = frame.alpha_mode;
            sourceParameters->chroma_location = frame.chroma_location;
            const int sourceParametersResult =
                    av_buffersrc_parameters_set(source, sourceParameters);
            av_free(sourceParameters);
            checkAv(sourceParametersResult, "Configure FFmpeg video filter input properties");

            AVFilterInOut *inputs = avfilter_inout_alloc();
            AVFilterInOut *outputs = avfilter_inout_alloc();
            if (inputs == nullptr || outputs == nullptr) {
                avfilter_inout_free(&inputs);
                avfilter_inout_free(&outputs);
                throw std::runtime_error("Could not allocate FFmpeg filter graph endpoints");
            }
            outputs->name = av_strdup("in");
            outputs->filter_ctx = source;
            outputs->pad_idx = 0;
            inputs->name = av_strdup("out");
            inputs->filter_ctx = sink;
            inputs->pad_idx = 0;
            if (outputs->name == nullptr || inputs->name == nullptr) {
                avfilter_inout_free(&inputs);
                avfilter_inout_free(&outputs);
                throw std::runtime_error("Could not allocate FFmpeg filter graph endpoint names");
            }

            const int parseResult = avfilter_graph_parse_ptr(
                graph.get(), description_.c_str(), &inputs, &outputs, nullptr);
            avfilter_inout_free(&inputs);
            avfilter_inout_free(&outputs);
            checkAv(parseResult, "Parse FFmpeg video filter graph");
            checkAv(avfilter_graph_config(graph.get(), nullptr), "Configure FFmpeg video filter graph");

            const int outputWidth = av_buffersink_get_w(sink);
            const int outputHeight = av_buffersink_get_h(sink);
            if (outputWidth != frame.width || outputHeight != frame.height) {
                throw std::runtime_error(
                    "The --vf graph must preserve frame dimensions; use a dimension-preserving filter");
            }
            outputTimeBase_ = av_buffersink_get_time_base(sink);
            if (outputTimeBase_.num <= 0 || outputTimeBase_.den <= 0) {
                throw std::runtime_error("FFmpeg video filter returned an invalid time base");
            }

            source_ = source;
            sink_ = sink;
            graph_ = std::move(graph);
        }

        void drain(const FrameSink &sink) {
            FramePtr filteredFrame = makeFrame();
            for (;;) {
                const int result = av_buffersink_get_frame(sink_, filteredFrame.get());
                if (result == AVERROR(EAGAIN) || result == AVERROR_EOF) {
                    return;
                }
                checkAv(result, "Receive frame from FFmpeg video filter");
                if (filteredFrame->pts == AV_NOPTS_VALUE) {
                    throw std::runtime_error("FFmpeg video filter produced a frame without a timestamp");
                }
                const int64_t pts = av_rescale_q(
                    filteredFrame->pts, outputTimeBase_, inputTimeBase_);
                sink(*filteredFrame, pts);
                av_frame_unref(filteredFrame.get());
            }
        }

        std::string description_;
        AVRational inputTimeBase_;
        AVRational inputFrameRate_;
        AVRational inputSampleAspectRatio_;
        AVRational outputTimeBase_{0, 1};
        FilterGraphPtr graph_;
        AVFilterContext *source_ = nullptr;
        AVFilterContext *sink_ = nullptr;
    };

    class VideoEncoder {
    public:
        VideoEncoder(
            AVFormatContext *input,
            AVFormatContext *output,
            AVStream *inputStream,
            int inputWidth,
            int inputHeight,
            AVBufferRef *cudaDeviceContext,
            const AVCodecContext *decoderContext,
            FrameEffect &effect,
            const VideoEncodingOptions &encodingOptions)
            : output_(output),
              inputStream_(inputStream),
              inputWidth_(inputWidth),
              inputHeight_(inputHeight),
              effect_(effect),
              outputTimeBase_(av_div_q(inputStream->time_base, AVRational{effect.frameMultiplier(), 1})) {
            const bool hdr = effect_.isHdrOutput();
            const int inputBitDepth = sourceBitDepth(inputStream_->codecpar, decoderContext);
            if (inputBitDepth > 10) {
                throw std::runtime_error(
                    "The 10-bit processing pipeline does not support input above 10-bit depth");
            }
            sourceInputBitDepth_ = inputBitDepth;
            tenBitOutput_ = inputBitDepth > 8 || hdr;
            const bool tenBitOutput = tenBitOutput_;
            const bool manualCodec = !encodingOptions.codecName.empty();
            const VideoDimensions outputDimensions =
                    effect_.outputDimensions(inputWidth_, inputHeight_);
            const int outputWidth = outputDimensions.width;
            const int outputHeight = outputDimensions.height;
            if (outputWidth <= 0 || outputHeight <= 0) {
                throw std::runtime_error("Effect returned invalid output dimensions");
            }
            if ((outputWidth & 1) != 0 || (outputHeight & 1) != 0) {
                throw std::runtime_error("The selected video encoder requires even output dimensions");
            }
            const bool outputExceeds4k = exceeds4kResolution(outputWidth, outputHeight);
            const AVCodecID preferredCodecId =
                    hdr || (tenBitOutput && inputStream_->codecpar->codec_id == AV_CODEC_ID_H264) ||
                    (!manualCodec && outputExceeds4k &&
                     inputStream_->codecpar->codec_id == AV_CODEC_ID_H264)
                        ? AV_CODEC_ID_HEVC
                        : inputStream_->codecpar->codec_id;
            const char *nvencName = nvencEncoderName(preferredCodecId);
            const AVCodec *requestedCodec = manualCodec
                                                ? avcodec_find_encoder_by_name(encodingOptions.codecName.c_str())
                                                : (nvencName == nullptr
                                                       ? nullptr
                                                       : avcodec_find_encoder_by_name(nvencName));
            if (manualCodec && requestedCodec == nullptr) {
                throw std::runtime_error(
                    "Requested FFmpeg encoder is unavailable: " + encodingOptions.codecName);
            }
            const AVCodec *codec = requestedCodec;
            if (manualCodec && outputExceeds4k && isNvencEncoder(codec) &&
                codec->id == AV_CODEC_ID_H264) {
                codec = avcodec_find_encoder_by_name("hevc_nvenc");
                if (codec == nullptr) {
                    throw std::runtime_error(
                        "Output exceeds 4K; HEVC NVENC is required but unavailable");
                }
                std::cerr << "nvConvert: output exceeds 4K; using hevc_nvenc instead of "
                        << requestedCodec->name << '\n';
            } else if (!manualCodec && outputExceeds4k &&
                       inputStream_->codecpar->codec_id == AV_CODEC_ID_H264) {
                std::cerr << "nvConvert: output exceeds 4K; preferring HEVC encoding\n";
            }
            bool usingNvenc = codec != nullptr;
            usingNvenc = usingNvenc &&
                         std::string(codec->name).find("_nvenc") != std::string::npos;
            if (codec == nullptr && !manualCodec) {
                codec = findSoftwareEncoder(preferredCodecId);
            }
            if (codec == nullptr && !tenBitOutput && !hdr && !manualCodec &&
                preferredCodecId != AV_CODEC_ID_H264) {
                codec = findSoftwareEncoder(AV_CODEC_ID_H264);
            }
            if (codec == nullptr) {
                throw std::runtime_error(
                    "No matching encoder is available for the source video bit depth and codec");
            }
            const std::string selectedCodecName = codec->name;
            const bool usesLibX264 = selectedCodecName == "libx264" ||
                                     selectedCodecName == "libx264rgb";
            const bool usesLibX265 = selectedCodecName == "libx265";
            if (encodingOptions.crf && !usesLibX264 && !usesLibX265) {
                throw std::runtime_error("--crf is supported only with libx264 or libx265");
            }
            if (!encodingOptions.x264Params.empty() && !usesLibX264) {
                throw std::runtime_error(
                    "--x264-params requires the libx264 or libx264rgb encoder");
            }
            if (!encodingOptions.x265Params.empty() && !usesLibX265) {
                throw std::runtime_error("--x265-params requires an FFmpeg libx265 encoder");
            }
            if (!usingNvenc && !manualCodec) {
                std::cerr << "nvConvert: matching NVENC encoder is unavailable; using software encoder "
                        << codec->name << '\n';
            }

            stream_ = avformat_new_stream(output_, nullptr);
            if (stream_ == nullptr) {
                throw std::runtime_error("Could not create the output video stream");
            }

            const bool requestedGpuOutput = usingNvenc && isNvencEncoder(codec);
            const auto createGpuOutputPool = [&](AVPixelFormat swFormat) {
                gpuOutputFramesContext_.reset(
                    av_hwframe_ctx_alloc(directCudaDevice_.get()));
                if (!gpuOutputFramesContext_) {
                    std::cerr << "nvConvert: could not allocate the NVENC CUDA frame pool\n";
                    return false;
                }
                auto *framesContext =
                        reinterpret_cast<AVHWFramesContext *>(gpuOutputFramesContext_->data);
                framesContext->format = AV_PIX_FMT_CUDA;
                framesContext->sw_format = swFormat;
                framesContext->width = outputWidth;
                framesContext->height = outputHeight;
                framesContext->initial_pool_size = 0;
                const int initResult = av_hwframe_ctx_init(gpuOutputFramesContext_.get());
                if (initResult < 0) {
                    std::cerr << "nvConvert: could not initialize "
                            << av_get_pix_fmt_name(swFormat)
                            << " NVENC CUDA frames (" << ffmpegError(initResult) << ")\n";
                    gpuOutputFramesContext_.reset();
                    return false;
                }
                gpuDirectOutput_ =
                        effect_.setGpuOutputFramesContext(gpuOutputFramesContext_.get());
                if (!gpuDirectOutput_) {
                    gpuOutputFramesContext_.reset();
                    return false;
                }
                gpuOutputSwFormat_ = swFormat;
                return true;
            };
            if (requestedGpuOutput) {
                if (cudaDeviceContext != nullptr) {
                    directCudaDevice_.reset(av_buffer_ref(cudaDeviceContext));
                    if (!directCudaDevice_) {
                        throw std::runtime_error("Could not reference the CUDA device for NVENC output");
                    }
                } else {
                    AVDictionary *deviceOptions = nullptr;
                    av_dict_set(&deviceOptions, "primary_ctx", "1", 0);
                    AVBufferRef *device = nullptr;
                    const int deviceResult = av_hwdevice_ctx_create(
                        &device, AV_HWDEVICE_TYPE_CUDA, nullptr, deviceOptions, 0);
                    av_dict_free(&deviceOptions);
                    checkAv(deviceResult, "Create CUDA device for NVENC output");
                    directCudaDevice_.reset(device);
                }
                if (tenBitOutput &&
                    createGpuOutputPool(AV_PIX_FMT_X2BGR10LE)) {
                    std::cerr << "nvConvert: trying packed RGB10A2 CUDA frames directly with NVENC\n";
                } else if (createGpuOutputPool(
                    tenBitOutput ? AV_PIX_FMT_P010LE : AV_PIX_FMT_NV12)) {
                    std::cerr << "nvConvert: NVENC selected; using GPU-resident "
                            "effect output frames\n";
                } else {
                    gpuOutputFramesContext_.reset();
                    directCudaDevice_.reset();
                    gpuDirectOutput_ = false;
                }
            }
            const AVRational frameRate = [&]() {
                AVRational rate = av_guess_frame_rate(input, inputStream_, nullptr);
                if (rate.num <= 0 || rate.den <= 0) {
                    rate = AVRational{30, 1};
                }
                return av_mul_q(rate, AVRational{effect.frameMultiplier(), 1});
            }();
            const int64_t outputPixels =
                    static_cast<int64_t>(outputWidth) * outputHeight;
            const int64_t defaultBitRate = (tenBitOutput || hdr ? 12'000'000LL : 8'000'000LL) *
                                           outputPixels * effect.frameMultiplier() / (1920LL * 1080LL);

            const auto configureEncoder = [&](const AVCodec *selectedCodec, bool nvenc) {
                codecContext_.reset(avcodec_alloc_context3(selectedCodec));
                if (!codecContext_) {
                    throw std::runtime_error("Could not allocate the video encoder context");
                }
                codecContext_->width = outputWidth;
                codecContext_->height = outputHeight;
                codecContext_->time_base = outputTimeBase_;
                codecContext_->framerate = frameRate;
                codecContext_->pix_fmt = gpuDirectOutput_
                                             ? AV_PIX_FMT_CUDA
                                             : (tenBitOutput
                                                    ? (nvenc ? AV_PIX_FMT_P010LE : AV_PIX_FMT_YUV420P10LE)
                                                    : (nvenc ? AV_PIX_FMT_NV12 : AV_PIX_FMT_YUV420P));
                if (gpuDirectOutput_) {
                    codecContext_->hw_frames_ctx = av_buffer_ref(gpuOutputFramesContext_.get());
                    if (codecContext_->hw_frames_ctx == nullptr) {
                        throw std::runtime_error("Could not reference NVENC CUDA frame pool");
                    }
                }
                const bool constantQuality =
                        encodingOptions.cq.has_value() || encodingOptions.crf.has_value();
                codecContext_->bit_rate = constantQuality ? 0 : defaultBitRate;
                if (!constantQuality && codecContext_->bit_rate < 1'000'000) {
                    codecContext_->bit_rate = 1'000'000;
                }
                codecContext_->gop_size = 60;
                codecContext_->max_b_frames = 0;
                codecContext_->sample_aspect_ratio = inputStream_->sample_aspect_ratio;
                codecContext_->color_range = inputStream_->codecpar->color_range;
                codecContext_->colorspace = inputStream_->codecpar->color_space;
                codecContext_->color_primaries = inputStream_->codecpar->color_primaries;
                codecContext_->color_trc = inputStream_->codecpar->color_trc;
                if (hdr) {
                    if (selectedCodec->id == AV_CODEC_ID_HEVC) {
                        codecContext_->profile =
                                tenBitOutput ? AV_PROFILE_HEVC_MAIN_10 : AV_PROFILE_HEVC_MAIN;
                    } else if (selectedCodec->id == AV_CODEC_ID_AV1) {
                        codecContext_->profile = AV_PROFILE_AV1_MAIN;
                    }
                    codecContext_->color_range = AVCOL_RANGE_MPEG;
                    codecContext_->colorspace = AVCOL_SPC_BT2020_NCL;
                    codecContext_->color_primaries = AVCOL_PRI_BT2020;
                    codecContext_->color_trc = AVCOL_TRC_SMPTE2084;
                } else if (tenBitOutput && selectedCodec->id == AV_CODEC_ID_HEVC) {
                    codecContext_->profile = AV_PROFILE_HEVC_MAIN_10;
                } else if (selectedCodec->id == AV_CODEC_ID_H264 &&
                           inputStream_->codecpar->codec_id == AV_CODEC_ID_H264) {
                    codecContext_->profile = inputStream_->codecpar->profile;
                } else if (selectedCodec->id == AV_CODEC_ID_HEVC) {
                    codecContext_->profile = AV_PROFILE_HEVC_MAIN;
                }
                if ((output_->oformat->flags & AVFMT_GLOBALHEADER) != 0) {
                    codecContext_->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
                }

                AVDictionary *codecOptions = nullptr;
                if (!encodingOptions.preset.empty()) {
                    av_dict_set(&codecOptions, "preset", encodingOptions.preset.c_str(), 0);
                } else if (nvenc) {
                    av_dict_set(&codecOptions, "preset", "p5", 0);
                }
                if (nvenc && gpuDirectOutput_ &&
                    gpuOutputSwFormat_ == AV_PIX_FMT_X2BGR10LE) {
                    av_dict_set(&codecOptions, "rgb_mode", "yuv420", 0);
                }
                if (!encodingOptions.tune.empty()) {
                    av_dict_set(&codecOptions, "tune", encodingOptions.tune.c_str(), 0);
                }
                if (encodingOptions.qmin) {
                    const int result =
                            av_dict_set_int(&codecOptions, "qmin", *encodingOptions.qmin, 0);
                    if (result < 0) {
                        av_dict_free(&codecOptions);
                        checkAv(result, "Set encoder qmin option");
                    }
                }
                if (encodingOptions.qmax) {
                    const int result =
                            av_dict_set_int(&codecOptions, "qmax", *encodingOptions.qmax, 0);
                    if (result < 0) {
                        av_dict_free(&codecOptions);
                        checkAv(result, "Set encoder qmax option");
                    }
                }
                if (encodingOptions.cq) {
                    if (codecContext_->priv_data == nullptr ||
                        av_opt_set_double(
                            codecContext_->priv_data, "cq", *encodingOptions.cq,
                            AV_OPT_SEARCH_CHILDREN) < 0) {
                        av_dict_free(&codecOptions);
                        throw std::runtime_error(
                            "Selected encoder " + std::string(selectedCodec->name) +
                            " does not support --cq");
                    }
                }
                if (encodingOptions.crf) {
                    if (codecContext_->priv_data == nullptr) {
                        av_dict_free(&codecOptions);
                        throw std::runtime_error(
                            "Selected encoder does not expose the FFmpeg crf option");
                    }
                    const int crfResult = av_opt_set_double(
                        codecContext_->priv_data, "crf", *encodingOptions.crf,
                        AV_OPT_SEARCH_CHILDREN);
                    if (crfResult < 0) {
                        av_dict_free(&codecOptions);
                        throw std::runtime_error(
                            "Selected encoder " + std::string(selectedCodec->name) +
                            " does not support --crf: " + ffmpegError(crfResult));
                    }
                }
                if (!encodingOptions.x264Params.empty()) {
                    const int result = av_dict_set(
                        &codecOptions, "x264-params", encodingOptions.x264Params.c_str(), 0);
                    if (result < 0) {
                        av_dict_free(&codecOptions);
                        checkAv(result, "Set libx264 parameters");
                    }
                }
                if (!encodingOptions.x265Params.empty()) {
                    const int result = av_dict_set(
                        &codecOptions, "x265-params", encodingOptions.x265Params.c_str(), 0);
                    if (result < 0) {
                        av_dict_free(&codecOptions);
                        checkAv(result, "Set libx265 parameters");
                    }
                }
                const int openResult =
                        avcodec_open2(codecContext_.get(), selectedCodec, &codecOptions);
                const AVDictionaryEntry *unconsumedOption =
                        av_dict_get(codecOptions, "", nullptr, AV_DICT_IGNORE_SUFFIX);
                const std::string unconsumedOptionName =
                        unconsumedOption == nullptr ? std::string{} : unconsumedOption->key;
                av_dict_free(&codecOptions);
                if (openResult >= 0 && !unconsumedOptionName.empty()) {
                    throw std::runtime_error(
                        "Selected encoder did not accept option: " + unconsumedOptionName);
                }
                return openResult;
            };

            int openResult = configureEncoder(codec, usingNvenc);
            if (openResult < 0 && usingNvenc && gpuDirectOutput_ &&
                gpuOutputSwFormat_ == AV_PIX_FMT_X2BGR10LE) {
                std::cerr << "nvConvert: NVENC rejected packed RGB10A2 input ("
                        << ffmpegError(openResult)
                        << "); retrying with the CUDA P010 output path\n";
                codecContext_.reset();
                effect_.setGpuOutputFramesContext(nullptr);
                gpuOutputFramesContext_.reset();
                gpuDirectOutput_ = false;
                gpuOutputSwFormat_ = AV_PIX_FMT_NONE;
                if (createGpuOutputPool(AV_PIX_FMT_P010LE)) {
                    openResult = configureEncoder(codec, true);
                }
            }
            if (openResult < 0 && usingNvenc && !manualCodec) {
                const AVCodec *fallback = findSoftwareEncoder(preferredCodecId);
                if (fallback == nullptr && !tenBitOutput && !hdr) {
                    fallback = findSoftwareEncoder(AV_CODEC_ID_H264);
                }
                if (fallback == nullptr) {
                    checkAv(openResult, std::string("Open NVENC encoder ") + codec->name);
                }
                std::cerr << "nvConvert: could not open " << codec->name
                        << " (" << ffmpegError(openResult)
                        << "); falling back to software encoder " << fallback->name << '\n';
                if (gpuDirectOutput_) {
                    codecContext_.reset();
                    effect_.setGpuOutputFramesContext(nullptr);
                    gpuDirectOutput_ = false;
                    gpuOutputFramesContext_.reset();
                    directCudaDevice_.reset();
                    gpuOutputSwFormat_ = AV_PIX_FMT_NONE;
                }
                codec = fallback;
                usingNvenc = false;
                openResult = configureEncoder(codec, false);
            }
            checkAv(openResult, std::string("Open video encoder ") + codec->name);
            checkAv(
                avcodec_parameters_from_context(stream_->codecpar, codecContext_.get()),
                "Copy encoder parameters");
            stream_->codecpar->codec_tag = 0;
            stream_->time_base = codecContext_->time_base;
            stream_->sample_aspect_ratio = codecContext_->sample_aspect_ratio;
            if (hdr) {
                stream_->codecpar->chroma_location = AVCHROMA_LOC_LEFT;
            }
            if (encodingOptions.copyMetadata) {
                copyMetadata(
                    &stream_->metadata, inputStream_->metadata, "Copy video stream metadata");
            }
            if (encodingOptions.addProcessingMarker) {
                appendProcessingMetadata(output_, effect_, inputWidth_, inputHeight_);
            }
            stream_->disposition = inputStream_->disposition;

            if (!gpuDirectOutput_) {
                encoderFrame_ = makeFrame();
                encoderFrame_->format = codecContext_->pix_fmt;
                encoderFrame_->width = codecContext_->width;
                encoderFrame_->height = codecContext_->height;
                checkAv(av_frame_get_buffer(encoderFrame_.get(), 32), "Allocate encoder frame");
            }
            packet_ = makePacket();
        }

        void encode(const AVFrame &outputFrame, int64_t pts) {
            const bool cudaOutputFrame =
                    gpuDirectOutput_ && outputFrame.format == AV_PIX_FMT_CUDA;
            const VideoDimensions outputDimensions =
                    effect_.outputDimensions(inputWidth_, inputHeight_);
            if (outputFrame.width != outputDimensions.width ||
                outputFrame.height != outputDimensions.height ||
                (!cudaOutputFrame &&
                 outputFrame.format != effect_.outputPixelFormat())) {
                throw std::runtime_error("Effect produced a frame with unexpected dimensions or pixel format");
            }

            if (cudaOutputFrame) {
                FramePtr encoderInput = makeFrame();
                checkAv(
                    av_frame_ref(encoderInput.get(), &outputFrame),
                    "Reference GPU effect output frame");
                encoderInput->pts = pts;
                encoderInput->color_range = codecContext_->color_range;
                encoderInput->colorspace = codecContext_->colorspace;
                encoderInput->color_primaries = codecContext_->color_primaries;
                encoderInput->color_trc = codecContext_->color_trc;
                checkAv(
                    avcodec_send_frame(codecContext_.get(), encoderInput.get()),
                    "Send GPU frame to NVENC");
                writeAvailablePackets();
                return;
            }

            checkAv(av_frame_make_writable(encoderFrame_.get()), "Make encoder frame writable");
            outputToEncoder_.reset(
                sws_getCachedContext(
                    outputToEncoder_.release(),
                    outputFrame.width,
                    outputFrame.height,
                    static_cast<AVPixelFormat>(outputFrame.format),
                    encoderFrame_->width,
                    encoderFrame_->height,
                    codecContext_->pix_fmt,
                    SWS_BICUBIC,
                    nullptr,
                    nullptr,
                    nullptr));
            if (outputToEncoder_ == nullptr) {
                throw std::runtime_error("Could not create effect-output-to-encoder converter");
            }
            const int outputColorSpace = swsColorspaceId(
                codecContext_->colorspace, codecContext_->height);
            const int *outputCoefficients = sws_getCoefficients(outputColorSpace);
            const int outputIsFullRange =
                    codecContext_->color_range == AVCOL_RANGE_JPEG ? 1 : 0;
            checkAv(
                sws_setColorspaceDetails(
                    outputToEncoder_.get(), outputCoefficients, 1, outputCoefficients,
                    outputIsFullRange,
                    0, 1 << 16, 1 << 16),
                "Configure output color conversion");

            const int encodedRows = sws_scale(
                outputToEncoder_.get(),
                outputFrame.data,
                outputFrame.linesize,
                0,
                outputFrame.height,
                encoderFrame_->data,
                encoderFrame_->linesize);
            if (encodedRows != encoderFrame_->height) {
                throw std::runtime_error("FFmpeg produced an incomplete encoder frame");
            }

            encoderFrame_->pts = pts;
            encoderFrame_->color_range = codecContext_->color_range;
            encoderFrame_->colorspace = codecContext_->colorspace;
            encoderFrame_->color_primaries = codecContext_->color_primaries;
            encoderFrame_->color_trc = codecContext_->color_trc;
            checkAv(
                avcodec_send_frame(codecContext_.get(), encoderFrame_.get()),
                "Send frame to video encoder");
            writeAvailablePackets();
        }

        int sourceInputBitDepth() const {
            return sourceInputBitDepth_;
        }

        void finish() {
            checkAv(avcodec_send_frame(codecContext_.get(), nullptr), "Flush video encoder");
            writeAvailablePackets();
        }

    private:
        void writeAvailablePackets() {
            for (;;) {
                const int result = avcodec_receive_packet(codecContext_.get(), packet_.get());
                if (result == AVERROR(EAGAIN) || result == AVERROR_EOF) {
                    return;
                }
                checkAv(result, "Receive video packet");

                av_packet_rescale_ts(packet_.get(), codecContext_->time_base, stream_->time_base);
                packet_->stream_index = stream_->index;
                checkAv(av_interleaved_write_frame(output_, packet_.get()), "Write output video packet");
                av_packet_unref(packet_.get());
            }
        }

        AVFormatContext *output_;
        AVStream *inputStream_;
        int inputWidth_;
        int inputHeight_;
        AVStream *stream_ = nullptr;
        FrameEffect &effect_;
        AVRational outputTimeBase_;
        CodecContextPtr codecContext_{nullptr};
        FramePtr encoderFrame_;
        PacketPtr packet_;
        SwsContextPtr outputToEncoder_{nullptr};
        BufferRefPtr directCudaDevice_{nullptr};
        BufferRefPtr gpuOutputFramesContext_{nullptr};
        AVPixelFormat gpuOutputSwFormat_ = AV_PIX_FMT_NONE;
        int sourceInputBitDepth_ = 8;
        bool tenBitOutput_ = false;
        bool gpuDirectOutput_ = false;
    };

    void writeAudioPacket(
        AVPacket *packet,
        AVFormatContext *input,
        AVFormatContext *output,
        const std::vector<int> &streamMap) {
        const int inputIndex = packet->stream_index;
        if (inputIndex < 0 || static_cast<size_t>(inputIndex) >= streamMap.size() ||
            streamMap[static_cast<size_t>(inputIndex)] < 0) {
            return;
        }

        AVStream *inputStream = input->streams[inputIndex];
        AVStream *outputStream = output->streams[streamMap[static_cast<size_t>(inputIndex)]];
        av_packet_rescale_ts(packet, inputStream->time_base, outputStream->time_base);
        packet->stream_index = outputStream->index;
        checkAv(av_interleaved_write_frame(output, packet), "Write output audio packet");
    }
} // namespace

void printCodecBuildSupport() {
    constexpr const char *encoderNames[] = {
        "libx264",
        "libx265",
        "libopenh264",
        "h264_nvenc",
        "hevc_nvenc",
        "av1_nvenc"
    };

    std::cout << "FFmpeg encoder build support:\n";
    for (const char *name: encoderNames) {
        const AVCodec *codec = avcodec_find_encoder_by_name(name);
        std::cout << "  " << name << ": "
                << (codec == nullptr ? "not compiled" : "compiled");
        if (codec != nullptr && codec->long_name != nullptr) {
            std::cout << " - " << codec->long_name;
        }
        std::cout << '\n';
    }
    std::cout << "NVENC entries indicate FFmpeg build support only; GPU and driver availability "
            "is not tested.\n";
}

bool transcodeVideo(
    const std::string &inputPath,
    const std::string &outputPath,
    FrameEffect &effect,
    const VideoEncodingOptions &encodingOptions) {
    InterruptHandler interruptHandler;
    AVFormatContext *inputRaw = avformat_alloc_context();
    if (inputRaw == nullptr) {
        throw std::runtime_error("Could not allocate input format context");
    }
    inputRaw->interrupt_callback.callback = ffmpegInterruptCallback;
    inputRaw->interrupt_callback.opaque = nullptr;
    const int openInputResult =
            avformat_open_input(&inputRaw, inputPath.c_str(), nullptr, nullptr);
    if (openInputResult < 0) {
        if (inputRaw != nullptr) {
            avformat_close_input(&inputRaw);
        }
        checkAv(openInputResult, "Open input video");
    }
    InputFormatPtr input(inputRaw);
    checkAv(avformat_find_stream_info(input.get(), nullptr), "Read input stream information");
    av_dump_format(input.get(), 0, inputPath.c_str(), 0);
    std::cerr << '\n';

    const int videoIndex = av_find_best_stream(
        input.get(), AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    checkAv(videoIndex, "Find input video stream");

    AVStream *inputVideoStream = input->streams[videoIndex];
    const AVColorTransferCharacteristic inputTransfer = inputVideoStream->codecpar->color_trc;
    if (effect.isHdrOutput() && isHdrTransfer(inputTransfer)) {
        throw std::runtime_error("TrueHDR expects SDR input; the source is tagged as PQ or HLG HDR");
    }

    const AVCodec *decoder = avcodec_find_decoder(inputVideoStream->codecpar->codec_id);
    if (decoder == nullptr) {
        throw std::runtime_error("No decoder found for the input video codec");
    }

    CodecContextPtr decoderContext;
    AVBufferRef *hwDevice = nullptr;
    const auto openDecoder = [&](bool useCuda) {
        CodecContextPtr candidate(avcodec_alloc_context3(decoder));
        if (!candidate) {
            throw std::runtime_error("Could not allocate the video decoder context");
        }
        checkAv(
            avcodec_parameters_to_context(candidate.get(), inputVideoStream->codecpar),
            "Copy input video decoder parameters");
        candidate->pkt_timebase = inputVideoStream->time_base;
        if (useCuda) {
            candidate->get_format = getCudaPixelFormat;
            candidate->hw_device_ctx = av_buffer_ref(hwDevice);
            if (candidate->hw_device_ctx == nullptr) {
                throw std::runtime_error("Could not reference the CUDA decoder device");
            }
        }
        const int result = avcodec_open2(candidate.get(), decoder, nullptr);
        if (result >= 0) {
            decoderContext = std::move(candidate);
        }
        return result;
    };

    bool decoderSupportsCuda = false;
    for (int i = 0;; ++i) {
        const AVCodecHWConfig *config = avcodec_get_hw_config(decoder, i);
        if (config == nullptr) {
            break;
        }
        if (config->device_type == AV_HWDEVICE_TYPE_CUDA &&
            (config->methods & AV_CODEC_HW_CONFIG_METHOD_HW_DEVICE_CTX) != 0) {
            decoderSupportsCuda = true;
            break;
        }
    }

    bool usingCudaDecoder = false;
    if (decoderSupportsCuda) {
        AVDictionary *deviceOptions = nullptr;
        av_dict_set(&deviceOptions, "primary_ctx", "1", 0);
        const int deviceResult = av_hwdevice_ctx_create(
            &hwDevice, AV_HWDEVICE_TYPE_CUDA, nullptr, deviceOptions, 0);
        av_dict_free(&deviceOptions);
        if (deviceResult >= 0) {
            const int openResult = openDecoder(true);
            if (openResult >= 0) {
                usingCudaDecoder = true;
            } else {
                std::cerr << "nvConvert: CUDA decoder initialization failed ("
                        << ffmpegError(openResult) << "); falling back to software decoding\n";
            }
        } else {
            std::cerr << "nvConvert: CUDA decoder device is unavailable ("
                    << ffmpegError(deviceResult) << "); falling back to software decoding\n";
        }
    }
    av_buffer_unref(&hwDevice);
    if (!usingCudaDecoder) {
        checkAv(openDecoder(false), "Open input video decoder");
    } else {
        std::cerr << "nvConvert: using FFmpeg CUDA/NVDEC decoding\n";
    }

    AVFormatContext *outputRaw = nullptr;
    checkAv(
        avformat_alloc_output_context2(
            &outputRaw, nullptr, nullptr, outputPath.c_str()),
        "Create output container");
    if (outputRaw == nullptr) {
        throw std::runtime_error("Could not infer output container from the output path");
    }
    OutputFormatPtr output(outputRaw);

    std::vector<int> audioStreamMap(input->nb_streams, -1);
    for (unsigned int i = 0; i < input->nb_streams; ++i) {
        AVStream *inStream = input->streams[i];
        if (static_cast<int>(i) == videoIndex ||
            inStream->codecpar->codec_type != AVMEDIA_TYPE_AUDIO) {
            continue;
        }
        AVStream *outStream = avformat_new_stream(output.get(), nullptr);
        if (outStream == nullptr) {
            throw std::runtime_error("Could not create an output audio stream");
        }
        checkAv(
            avcodec_parameters_copy(outStream->codecpar, inStream->codecpar),
            "Copy audio stream parameters");
        outStream->codecpar->codec_tag = 0;
        outStream->time_base = inStream->time_base;
        if (encodingOptions.copyMetadata) {
            copyMetadata(&outStream->metadata, inStream->metadata, "Copy audio stream metadata");
        }
        outStream->disposition = inStream->disposition;
        audioStreamMap[i] = outStream->index;
    }
    if (encodingOptions.copyMetadata) {
        copyMetadata(&output->metadata, input->metadata, "Copy container metadata");
        copyChapters(input.get(), output.get());
    }

    VideoEncoder encoder(
        input.get(),
        output.get(),
        inputVideoStream,
        decoderContext->width,
        decoderContext->height,
        decoderContext->hw_device_ctx,
        decoderContext.get(),
        effect,
        encodingOptions);
    if ((output->oformat->flags & AVFMT_NOFILE) == 0) {
        checkAv(avio_open(&output->pb, outputPath.c_str(), AVIO_FLAG_WRITE), "Open output file");
    }
    AVDictionary *muxerOptions = nullptr;
    if (output->oformat->name != nullptr &&
        std::string(output->oformat->name).find("mov") != std::string::npos) {
        av_dict_set(&muxerOptions, "movflags", "+empty_moov+default_base_moof", 0);
        av_dict_set(&muxerOptions, "frag_duration", "2000000", 0);
    }
    const int headerResult = avformat_write_header(output.get(), &muxerOptions);
    const AVDictionaryEntry *unconsumedOption =
            av_dict_get(muxerOptions, "", nullptr, AV_DICT_IGNORE_SUFFIX);
    const std::string unconsumedOptionName =
            unconsumedOption == nullptr ? std::string{} : unconsumedOption->key;
    av_dict_free(&muxerOptions);
    checkAv(headerResult, "Write output container header");
    if (!unconsumedOptionName.empty()) {
        throw std::runtime_error(
            "Output muxer did not accept option: " + unconsumedOptionName);
    }

    int64_t durationUs = AV_NOPTS_VALUE;
    if (inputVideoStream->duration != AV_NOPTS_VALUE && inputVideoStream->duration > 0) {
        durationUs = av_rescale_q(
            inputVideoStream->duration, inputVideoStream->time_base, AV_TIME_BASE_Q);
    } else if (input->duration != AV_NOPTS_VALUE && input->duration > 0) {
        durationUs = input->duration;
    }
    const AVRational outputTimeBase =
            av_div_q(inputVideoStream->time_base, AVRational{effect.frameMultiplier(), 1});
    ProgressReporter progress(
        durationUs > 0 ? durationUs : 0, encodingOptions.machineProgress);
    int64_t outputFrameCount = 0;
    int64_t lastOutputPts = AV_NOPTS_VALUE;

    FramePtr decodedFrame = makeFrame();
    FramePtr downloadedFrame = makeFrame();
    PacketPtr packet = makePacket();
    SwsContextPtr decoderToWorking{nullptr};
    bool reportedCudaInputFallback = false;
    const AVRational inputFrameRate = av_guess_frame_rate(input.get(), inputVideoStream, nullptr);
    int64_t fallbackFrameDuration = inputFrameRate.num > 0 && inputFrameRate.den > 0
                                        ? av_rescale_q(1, av_inv_q(inputFrameRate), inputVideoStream->time_base)
                                        : 1;
    if (fallbackFrameDuration <= 0) {
        fallbackFrameDuration = 1;
    }
    int64_t nextInputPts = inputVideoStream->start_time != AV_NOPTS_VALUE
                               ? inputVideoStream->start_time
                               : 0;

    std::unique_ptr<VideoFilter> frameFilter;
    if (!encodingOptions.videoFilter.empty()) {
        frameFilter = std::make_unique<VideoFilter>(
            encodingOptions.videoFilter,
            inputVideoStream->time_base,
            inputFrameRate,
            inputVideoStream->sample_aspect_ratio);
    }

    const FrameSink sink = [&](const AVFrame &frame, int64_t pts) {
        encoder.encode(frame, pts);
        ++outputFrameCount;
        lastOutputPts = pts;
        const int64_t outputSize = output->pb != nullptr
                                       ? avio_tell(output->pb)
                                       : -1;
        progress.update(
            outputFrameCount, pts, outputTimeBase, outputSize, false, false);
    };

    const FrameSink processEffectFrame = [&](const AVFrame &frame, int64_t pts) {
        AVPixelFormat frameFormat = static_cast<AVPixelFormat>(frame.format);
        if (frame.format == AV_PIX_FMT_CUDA) {
            if (frame.hw_frames_ctx == nullptr || frame.hw_frames_ctx->data == nullptr) {
                throw std::runtime_error("Filtered CUDA frame has no hardware frame context");
            }
            const auto *hardwareFrames =
                    reinterpret_cast<const AVHWFramesContext *>(frame.hw_frames_ctx->data);
            if (hardwareFrames->format != AV_PIX_FMT_CUDA) {
                throw std::runtime_error("Filtered frame references a non-CUDA frame pool");
            }
            if (!effect.supportsCudaInput(frame)) {
                throw std::runtime_error(
                    "The selected effect cannot consume the CUDA output of this --vf graph");
            }
            frameFormat = hardwareFrames->sw_format;
        }
        const AVPixFmtDescriptor *frameDescriptor = av_pix_fmt_desc_get(frameFormat);
        if (frameDescriptor != nullptr && frameDescriptor->nb_components > 0 &&
            frameDescriptor->comp[0].depth > 10) {
            throw std::runtime_error(
                "The 10-bit processing pipeline does not support filtered frames above 10-bit depth");
        }

        FramePtr workingFrame;
        const AVFrame *effectInput = &frame;
        // VSR/VFG require RGB10A2; 8-bit sources expand here, while 10-bit sources retain precision.
        if (frame.format != AV_PIX_FMT_CUDA && effect.requiresRgb10A2Input() &&
            frame.format != AV_PIX_FMT_X2BGR10LE) {
            workingFrame = makeFrame();
            workingFrame->format = AV_PIX_FMT_X2BGR10LE;
            workingFrame->width = frame.width;
            workingFrame->height = frame.height;
            checkAv(
                av_frame_get_buffer(workingFrame.get(), 32),
                "Allocate decoded RGB10A2 frame");

            decoderToWorking.reset(
                sws_getCachedContext(
                    decoderToWorking.release(),
                    frame.width,
                    frame.height,
                    static_cast<AVPixelFormat>(frame.format),
                    frame.width,
                    frame.height,
                    AV_PIX_FMT_X2BGR10LE,
                    SWS_BICUBIC,
                    nullptr,
                    nullptr,
                    nullptr));
            if (decoderToWorking == nullptr) {
                throw std::runtime_error("Could not create decoder-to-RGB10A2 converter");
            }

            const AVColorSpace inputColorSpace =
                    frame.colorspace != AVCOL_SPC_UNSPECIFIED
                        ? static_cast<AVColorSpace>(frame.colorspace)
                        : inputVideoStream->codecpar->color_space;
            const int sourceColorSpace = swsColorspaceId(inputColorSpace, frame.height);
            const int *colorCoefficients = sws_getCoefficients(sourceColorSpace);
            const AVColorRange inputColorRange =
                    frame.color_range != AVCOL_RANGE_UNSPECIFIED
                        ? static_cast<AVColorRange>(frame.color_range)
                        : inputVideoStream->codecpar->color_range;
            const int sourceIsFullRange = inputColorRange == AVCOL_RANGE_JPEG ? 1 : 0;
            checkAv(
                sws_setColorspaceDetails(
                    decoderToWorking.get(), colorCoefficients, sourceIsFullRange,
                    colorCoefficients, 1, 0, 1 << 16, 1 << 16),
                "Configure decoder color conversion");

            checkAv(
                av_frame_copy_props(workingFrame.get(), &frame),
                "Copy decoded frame properties");
            const int convertedRows = sws_scale(
                decoderToWorking.get(),
                frame.data,
                frame.linesize,
                0,
                frame.height,
                workingFrame->data,
                workingFrame->linesize);
            if (convertedRows != frame.height) {
                throw std::runtime_error("FFmpeg produced an incomplete RGB10A2 frame");
            }
            effectInput = workingFrame.get();
        }
        effect.process(*effectInput, pts, sink);
    };

    const auto decodeAvailableFrames = [&]() {
        for (;;) {
            if (g_interrupted != 0) {
                return;
            }
            const int result = avcodec_receive_frame(decoderContext.get(), decodedFrame.get());
            if (result == AVERROR(EAGAIN) || result == AVERROR_EOF) {
                return;
            }
            checkAv(result, "Decode input video frame");

            AVFrame *frame = decodedFrame.get();
            if (effect.isHdrOutput()) {
                rejectHdrInput(*frame, inputTransfer);
            }
            if (decodedFrame->format == AV_PIX_FMT_CUDA) {
                const auto *hardwareFrames = decodedFrame->hw_frames_ctx == nullptr
                                                 ? nullptr
                                                 : reinterpret_cast<const AVHWFramesContext *>(
                                                     decodedFrame->hw_frames_ctx->data);
                if (hardwareFrames == nullptr || hardwareFrames->format != AV_PIX_FMT_CUDA) {
                    throw std::runtime_error(
                        "CUDA-decoded frame has no valid hardware frame context");
                }
                if (frameFilter != nullptr || !effect.supportsCudaInput(*decodedFrame)) {
                    if (!reportedCudaInputFallback) {
                        std::cerr << "nvConvert: downloading CUDA-decoded frames for CPU "
                                "filter/effect processing\n";
                        reportedCudaInputFallback = true;
                    }
                    av_frame_unref(downloadedFrame.get());
                    checkAv(
                        av_hwframe_transfer_data(
                            downloadedFrame.get(), decodedFrame.get(), 0),
                        "Download CUDA-decoded frame for CPU effect input");
                    checkAv(
                        av_frame_copy_props(downloadedFrame.get(), decodedFrame.get()),
                        "Copy CUDA-decoded frame properties");
                    frame = downloadedFrame.get();
                }
            }

            if (frame->width != decoderContext->width ||
                frame->height != decoderContext->height) {
                throw std::runtime_error("Video dimensions changed mid-stream; this input is not supported");
            }
            const AVPixelFormat frameFormat = frame->format == AV_PIX_FMT_CUDA
                                                  ? reinterpret_cast<const AVHWFramesContext *>(frame->hw_frames_ctx->
                                                      data)->sw_format
                                                  : static_cast<AVPixelFormat>(frame->format);
            const AVPixFmtDescriptor *frameDescriptor =
                    av_pix_fmt_desc_get(frameFormat);
            if (frameDescriptor != nullptr && frameDescriptor->nb_components > 0 &&
                frameDescriptor->comp[0].depth > 10) {
                throw std::runtime_error(
                    "The 10-bit processing pipeline does not support input above 10-bit depth");
            }
            if (frameDescriptor != nullptr && frameDescriptor->nb_components > 0 &&
                frameDescriptor->comp[0].depth != encoder.sourceInputBitDepth()) {
                throw std::runtime_error(
                    "Decoded input bit depth does not match the bit depth reported by its stream");
            }
            if (frame->colorspace == AVCOL_SPC_UNSPECIFIED) {
                frame->colorspace = decoderContext->colorspace;
            }
            if (frame->color_range == AVCOL_RANGE_UNSPECIFIED) {
                frame->color_range = decoderContext->color_range;
            }

            int64_t inputPts = frame->best_effort_timestamp;
            if (inputPts == AV_NOPTS_VALUE) {
                inputPts = frame->pts != AV_NOPTS_VALUE
                               ? frame->pts
                               : nextInputPts;
            }
            nextInputPts = inputPts + fallbackFrameDuration;
            if (frameFilter != nullptr) {
                frameFilter->process(*frame, inputPts, processEffectFrame);
            } else {
                processEffectFrame(*frame, inputPts);
            }
            av_frame_unref(decodedFrame.get());
            av_frame_unref(downloadedFrame.get());
        }
    };

    for (;;) {
        if (g_interrupted != 0) {
            break;
        }
        const int result = av_read_frame(input.get(), packet.get());
        if (result == AVERROR_EOF) {
            break;
        }
        if (result == AVERROR_EXIT && g_interrupted != 0) {
            break;
        }
        checkAv(result, "Read input packet");

        if (packet->stream_index == videoIndex) {
            checkAv(
                avcodec_send_packet(decoderContext.get(), packet.get()),
                "Send packet to video decoder");
            decodeAvailableFrames();
        } else {
            writeAudioPacket(packet.get(), input.get(), output.get(), audioStreamMap);
        }
        av_packet_unref(packet.get());
    }

    checkAv(avcodec_send_packet(decoderContext.get(), nullptr), "Flush video decoder");
    decodeAvailableFrames();
    if (frameFilter != nullptr) {
        frameFilter->finish(processEffectFrame);
    }
    effect.finish(sink);
    encoder.finish();
    checkAv(av_write_trailer(output.get()), "Write output container trailer");
    const int64_t outputSize = output->pb != nullptr
                                   ? avio_tell(output->pb)
                                   : -1;
    progress.update(
        outputFrameCount, lastOutputPts, outputTimeBase, outputSize, true, true);
    if (g_interrupted != 0) {
        std::cerr << "nvConvert: interrupted; finalized the output file\n";
        return true;
    }
    return false;
}
