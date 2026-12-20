#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "NvidiaVideoEffects.h"
#include "base/CudaImageConversion.h"

#include <nvCVStatus.h>
#include <nvVideoEffects.h>
#include <nvVFXVideoFrameGeneration.h>
#include <nvVFXVideoSuperRes.h>
#include <nvVFXTrueHDR.h>

extern "C" {
#include <libavutil/error.h>
#include <libavutil/hwcontext.h>
#include <libavutil/pixdesc.h>
#include <libswscale/swscale.h>
}

#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>

char *g_nvVFXSDKPath = nullptr;

namespace {
    constexpr CUstream kCudaStream = nullptr;

    std::string statusMessage(NvCV_Status status) {
        switch (status) {
            case NVCV_ERR_PIXELFORMAT:
                return "NVCV_ERR_PIXELFORMAT (-9): the specified pixel format is not supported";
            case NVCV_ERR_UNSUPPORTEDGPU:
                return "NVCV_ERR_UNSUPPORTEDGPU (-17): the GPU is not supported";
            case NVCV_ERR_UNSUPPORTEDDRIVER:
                return "NVCV_ERR_UNSUPPORTEDDRIVER (-19): the driver is not supported";
            case NVCV_ERR_MODELDEPENDENCIES:
                return "NVCV_ERR_MODELDEPENDENCIES (-20)";
            case NVCV_ERR_CUDA_UNSUPPORTED:
                return "NVCV_ERR_CUDA_UNSUPPORTED (-901): the device operation is unsupported";
            default:
                return "NvCV_Status " + std::to_string(static_cast<int>(status));
        }
    }

    void checkNv(NvCV_Status status, const char *operation) {
        if (status != NVCV_SUCCESS) {
            throw std::runtime_error(std::string(operation) + " failed with " + statusMessage(status));
        }
    }

    void checkAv(int result, const char *operation) {
        if (result < 0) {
            char error[AV_ERROR_MAX_STRING_SIZE] = {};
            av_strerror(result, error, sizeof(error));
            throw std::runtime_error(std::string(operation) + ": " + error);
        }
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

    template<typename Call>
    void checkVfxRuntime(const char *operation, const char *effect, Call &&call) {
        SetLastError(ERROR_SUCCESS);
        const NvCV_Status status = call();
        const DWORD loaderError = GetLastError();
        if (status == NVCV_SUCCESS) {
            return;
        }

        std::string message = std::string(operation) + "(" + effect + ") failed with " +
                              statusMessage(status) + ".";
        if (loaderError == ERROR_MOD_NOT_FOUND) {
            message += " Windows loader error: " +
                    std::system_category().message(static_cast<int>(loaderError)) + ".";
            message += " Check that the NVIDIA VFX core and effect runtime DLLs are present "
                    "and available on the DLL search path.";
        } else if (status == NVCV_ERR_LIBRARY) {
            message += " Check that the NVIDIA VFX core and effect runtime DLLs are present "
                    "and available on the DLL search path.";
        }
        if (std::string(effect) == "VideoFrameGeneration" &&
            (status == NVCV_ERR_UNSUPPORTEDGPU ||
             status == NVCV_ERR_UNSUPPORTEDDRIVER ||
             status == NVCV_ERR_MODELDEPENDENCIES ||
             status == NVCV_ERR_CUDA_UNSUPPORTED)) {
            message += " The VFG SDK rejected the active GPU, driver, or model/runtime "
                    "combination.";
            if (status == NVCV_ERR_MODELDEPENDENCIES) {
                message += " Install a model/runtime package that supports this system.";
            } else {
                message += " Use a GPU and driver supported by this VFG package.";
            }
        }
        throw std::runtime_error(message);
    }

    struct FrameDeleter {
        void operator()(AVFrame *frame) const {
            av_frame_free(&frame);
        }
    };

    using FramePtr = std::unique_ptr<AVFrame, FrameDeleter>;

    bool hasContiguousNv12Storage(const AVFrame &frame) {
        if (frame.data[0] == nullptr || frame.data[1] == nullptr ||
            frame.linesize[0] <= 0 || frame.linesize[0] != frame.linesize[1] ||
            frame.height <= 0) {
            return false;
        }
        const uintptr_t yAddress = reinterpret_cast<uintptr_t>(frame.data[0]);
        const uint64_t planeSize =
                static_cast<uint64_t>(frame.linesize[0]) * static_cast<uint64_t>(frame.height);
        if (planeSize > std::numeric_limits<uintptr_t>::max() - yAddress) {
            return false;
        }
        return reinterpret_cast<uintptr_t>(frame.data[1]) == yAddress + planeSize;
    }

    FramePtr makeFrame(AVPixelFormat format, int width, int height) {
        FramePtr frame(av_frame_alloc());
        if (!frame) {
            throw std::runtime_error("Could not allocate an effect output frame");
        }
        frame->format = format;
        frame->width = width;
        frame->height = height;
        const int result = av_frame_get_buffer(frame.get(), 32);
        if (result < 0) {
            char error[AV_ERROR_MAX_STRING_SIZE] = {};
            av_strerror(result, error, sizeof(error));
            throw std::runtime_error(std::string("Allocate effect output frame: ") + error);
        }
        return frame;
    }

    void checkInput(const AVFrame &input) {
        if (input.data[0] == nullptr || input.width <= 0 || input.height <= 0) {
            throw std::runtime_error("NVIDIA effects require a valid video frame");
        }
        if (input.format == AV_PIX_FMT_CUDA && input.hw_frames_ctx != nullptr) {
            return;
        }
        if (input.format != AV_PIX_FMT_X2BGR10LE) {
            throw std::runtime_error(
                "NVIDIA effects require 10-bit RGB10A2 working frames");
        }
    }

    bool supportsCudaYuvInput(const AVFrame &input) {
        if (input.format != AV_PIX_FMT_CUDA || input.hw_frames_ctx == nullptr ||
            input.hw_frames_ctx->data == nullptr ||
            input.width % 2 != 0 || input.height % 2 != 0) {
            return false;
        }
        const auto *frames =
                reinterpret_cast<const AVHWFramesContext *>(input.hw_frames_ctx->data);
        return frames != nullptr && frames->format == AV_PIX_FMT_CUDA &&
               (frames->sw_format == AV_PIX_FMT_NV12 || frames->sw_format == AV_PIX_FMT_P010LE);
    }

    bool supportsCudaEffectInput(const AVFrame &input) {
        if (input.format != AV_PIX_FMT_CUDA || input.hw_frames_ctx == nullptr ||
            input.hw_frames_ctx->data == nullptr ||
            input.width % 2 != 0 || input.height % 2 != 0) {
            return false;
        }
        const auto *frames =
                reinterpret_cast<const AVHWFramesContext *>(input.hw_frames_ctx->data);
        return frames != nullptr && frames->format == AV_PIX_FMT_CUDA &&
               (frames->sw_format == AV_PIX_FMT_NV12 ||
                frames->sw_format == AV_PIX_FMT_P010LE ||
                frames->sw_format == AV_PIX_FMT_X2BGR10LE);
    }

    class NvidiaEffectBase : public FrameEffect {
    public:
        ~NvidiaEffectBase() override {
            if (effect_ != nullptr) {
                NvVFX_DestroyEffect(effect_);
            }
            av_buffer_unref(&gpuOutputFramesContext_);
            NvCVImage_Dealloc(&inputGpu_);
            NvCVImage_Dealloc(&currentGpu_);
            NvCVImage_Dealloc(&outputGpu_);
            NvCVImage_Dealloc(&transferTemporary_);
        }

        int frameMultiplier() const override {
            return 1;
        }

        void finish(const FrameSink &) override {
        }

        bool setGpuOutputFramesContext(AVBufferRef *framesContext) override {
            if (framesContext == nullptr) {
                av_buffer_unref(&gpuOutputFramesContext_);
                return false;
            }
            if (!supportsGpuOutput() || framesContext->data == nullptr) {
                return false;
            }
            const auto *hardwareFrames =
                    reinterpret_cast<const AVHWFramesContext *>(framesContext->data);
            if (hardwareFrames == nullptr || hardwareFrames->format != AV_PIX_FMT_CUDA ||
                !supportsGpuOutputFormat(hardwareFrames->sw_format)) {
                throw std::runtime_error("NVENC CUDA output pool has an incompatible pixel format");
            }
            av_buffer_unref(&gpuOutputFramesContext_);
            gpuOutputFramesContext_ = av_buffer_ref(framesContext);
            if (gpuOutputFramesContext_ == nullptr) {
                throw std::runtime_error("Could not reference the NVENC CUDA frame pool");
            }
            return true;
        }

    protected:
        virtual bool supportsGpuOutput() const {
            return false;
        }

        virtual AVPixelFormat gpuOutputFormat() const {
            return AV_PIX_FMT_P010LE;
        }

        virtual bool supportsGpuOutputFormat(AVPixelFormat format) const {
            return format == gpuOutputFormat();
        }

        void createEffect(const char *selector) {
            checkVfxRuntime(
                "NvVFX_CreateEffect", selector, [&] {
                    return NvVFX_CreateEffect(selector, &effect_);
                });
        }

        void setStream() {
            checkNv(
                NvVFX_SetCudaStream(effect_, NVVFX_CUDA_STREAM, kCudaStream),
                "NvVFX_SetCudaStream");
        }

        void allocateWorkingImage(NvCVImage &image, int width, int height) {
            checkNv(
                NvCVImage_Alloc(
                    &image,
                    static_cast<unsigned int>(width),
                    static_cast<unsigned int>(height),
                    NVCV_RGB10A2,
                    NVCV_P32,
                    NVCV_CHUNKY,
                    NVCV_GPU,
                    32),
                "NvCVImage_Alloc(RGB10A2)");
        }

        bool usesRgb10A2GpuOutput() const {
            if (gpuOutputFramesContext_ == nullptr || gpuOutputFramesContext_->data == nullptr) {
                return false;
            }
            const auto *frames =
                    reinterpret_cast<const AVHWFramesContext *>(gpuOutputFramesContext_->data);
            return frames->sw_format == AV_PIX_FMT_X2BGR10LE;
        }

        FramePtr allocateGpuOutputFrame(int width, int height) {
            FramePtr output(av_frame_alloc());
            if (!output) {
                throw std::runtime_error("Could not allocate an NVENC CUDA output frame");
            }
            const int result = av_hwframe_get_buffer(gpuOutputFramesContext_, output.get(), 0);
            if (result < 0) {
                char error[AV_ERROR_MAX_STRING_SIZE] = {};
                av_strerror(result, error, sizeof(error));
                throw std::runtime_error(
                    std::string("Allocate NVENC CUDA output frame: ") + error);
            }
            if (output->format != AV_PIX_FMT_CUDA || output->width != width ||
                output->height != height || output->data[0] == nullptr ||
                output->linesize[0] <= 0 || output->hw_frames_ctx == nullptr ||
                output->hw_frames_ctx->data == nullptr) {
                throw std::runtime_error("NVENC CUDA output frame has invalid RGB10A2 storage");
            }
            const auto *frames =
                    reinterpret_cast<const AVHWFramesContext *>(output->hw_frames_ctx->data);
            if (frames->sw_format != AV_PIX_FMT_X2BGR10LE) {
                throw std::runtime_error("NVENC output frame pool is not packed RGB10A2");
            }
            return output;
        }

        void initializeGpuRgb10A2View(const AVFrame &frame, NvCVImage &image) {
            checkNv(
                NvCVImage_Init(
                    &image,
                    static_cast<unsigned int>(frame.width),
                    static_cast<unsigned int>(frame.height),
                    frame.linesize[0],
                    frame.data[0],
                    NVCV_RGB10A2,
                    NVCV_P32,
                    NVCV_CHUNKY,
                    NVCV_GPU),
                "NvCVImage_Init(NVENC RGB10A2 frame)");
        }

        FramePtr prepareGpuOutputFrame(
            FramePtr output,
            const AVFrame &properties,
            int64_t pts) {
            checkNv(NvVFX_CudaStreamSynchronize(kCudaStream), "NvVFX_CudaStreamSynchronize");
            checkAv(av_frame_copy_props(output.get(), &properties), "Copy effect output properties");
            output->pts = pts;
            return output;
        }

        void transferInput(const AVFrame &input, NvCVImage &destination) {
            checkInput(input);
            setOutputColorspace(input);
            if (input.format == AV_PIX_FMT_CUDA) {
                const auto *hardwareFrames =
                        reinterpret_cast<const AVHWFramesContext *>(input.hw_frames_ctx->data);
                if (hardwareFrames == nullptr) {
                    throw std::runtime_error("CUDA effect input has no hardware frame context");
                }
                if (hardwareFrames->sw_format == AV_PIX_FMT_X2BGR10LE) {
                    NvCVImage source{};
                    checkNv(
                        NvCVImage_Init(
                            &source,
                            static_cast<unsigned int>(input.width),
                            static_cast<unsigned int>(input.height),
                            input.linesize[0],
                            input.data[0],
                            NVCV_RGB10A2,
                            NVCV_P32,
                            NVCV_CHUNKY,
                            NVCV_GPU),
                        "NvCVImage_Init(CUDA RGB10A2 effect input)");
                    source.colorspace = outputColorspace_;
                    destination.colorspace = outputColorspace_;
                    checkNv(
                        NvCVImage_Transfer(
                            &source, &destination, 1.0F, kCudaStream, &transferTemporary_),
                        "NvCVImage_Transfer(CUDA RGB10A2 effect input)");
                    return;
                }
                transferCudaYuvToRgb10A2(input, destination, *hardwareFrames, outputColorspace_);
                return;
            }

            destination.colorspace = outputColorspace_;
            cudaImageConverter_.copyRgb10A2ToGpu(input, destination);
        }

        void transferRgba8Input(const AVFrame &input, NvCVImage &destination) {
            if (input.format != AV_PIX_FMT_RGBA || input.data[0] == nullptr) {
                throw std::runtime_error("TrueHDR requires an 8-bit RGBA input frame");
            }
            setOutputColorspace(input);
            NvCVImage source{};
            checkNv(
                NvCVImage_Init(
                    &source,
                    static_cast<unsigned int>(input.width),
                    static_cast<unsigned int>(input.height),
                    input.linesize[0],
                    input.data[0],
                    NVCV_RGBA,
                    NVCV_U8,
                    NVCV_INTERLEAVED,
                    NVCV_CPU),
                "NvCVImage_Init(RGBA8 input)");
            source.colorspace = outputColorspace_;
            checkNv(
                NvCVImage_Transfer(&source, &destination, 1.0F, kCudaStream, &transferTemporary_),
                "NvCVImage_Transfer(RGBA8 input)");
        }

        void transferCudaYuvToRgb10A2(
            const AVFrame &input,
            NvCVImage &destination,
            const AVHWFramesContext &hardwareFrames,
            unsigned int colorspace) {
            if (!transferCudaYuvInput(input, destination, colorspace, "RGB10A2")) {
                cudaImageConverter_.convertYuv420ToRgb10A2(
                    input, hardwareFrames, destination, colorspace);
            }
        }

        void transferCudaYuvToRgba8(
            const AVFrame &input,
            NvCVImage &destination,
            const AVHWFramesContext &hardwareFrames,
            unsigned int colorspace) {
            if (!transferCudaYuvInput(input, destination, colorspace, "RGBA8")) {
                cudaImageConverter_.convertYuv420ToRgba8(
                    input, hardwareFrames, destination, colorspace);
            }
        }

        void convertRgb10A2ToCudaYuv(
            NvCVImage &source,
            AVFrame &destination,
            unsigned int colorspace) {
            if (transferRgb10A2ToCudaYuv(source, destination, colorspace)) {
                return;
            }
            const auto *hardwareFrames =
                    reinterpret_cast<const AVHWFramesContext *>(destination.hw_frames_ctx->data);
            if (hardwareFrames->sw_format == AV_PIX_FMT_P010LE) {
                cudaImageConverter_.convertRgb10A2ToP010(source, destination, colorspace);
            } else if (hardwareFrames->sw_format == AV_PIX_FMT_NV12) {
                cudaImageConverter_.convertRgb10A2ToNv12(source, destination, colorspace);
            } else {
                throw std::runtime_error("NVENC CUDA output format is unsupported");
            }
        }

        void transferWorkingOutput(
            NvCVImage &source,
            const AVFrame &properties,
            int width,
            int height,
            const FrameSink &sink,
            int64_t pts) {
            source.colorspace = outputColorspace_;
            if (gpuOutputFramesContext_ != nullptr) {
                FramePtr output(av_frame_alloc());
                if (!output) {
                    throw std::runtime_error("Could not allocate an NVENC output frame");
                }
                const int bufferResult =
                        av_hwframe_get_buffer(gpuOutputFramesContext_, output.get(), 0);
                if (bufferResult < 0) {
                    char error[AV_ERROR_MAX_STRING_SIZE] = {};
                    av_strerror(bufferResult, error, sizeof(error));
                    throw std::runtime_error(std::string("Allocate NVENC CUDA frame: ") + error);
                }
                if (usesRgb10A2GpuOutput()) {
                    NvCVImage destination{};
                    initializeGpuRgb10A2View(*output, destination);
                    source.colorspace = outputColorspace_;
                    destination.colorspace = outputColorspace_;
                    checkNv(
                        NvCVImage_Transfer(
                            &source, &destination, 1.0F, kCudaStream, &transferTemporary_),
                        "NvCVImage_Transfer(RGB10A2 output to NVENC)");
                } else {
                    if (output->data[0] == nullptr || output->data[1] == nullptr ||
                        output->linesize[0] <= 0 || output->linesize[1] <= 0 ||
                        output->hw_frames_ctx == nullptr || output->hw_frames_ctx->data == nullptr) {
                        throw std::runtime_error("NVENC CUDA YUV frame has invalid plane storage");
                    }
                    convertRgb10A2ToCudaYuv(source, *output, outputColorspace_);
                }
                checkNv(NvVFX_CudaStreamSynchronize(kCudaStream), "NvVFX_CudaStreamSynchronize");
                checkAv(av_frame_copy_props(output.get(), &properties), "Copy effect output properties");
                output->pts = pts;
                sink(*output, pts);
                return;
            }

            FramePtr output = makeFrame(AV_PIX_FMT_X2BGR10LE, width, height);
            NvCVImage destination{};
            checkNv(
                NvCVImage_Init(
                    &destination,
                    static_cast<unsigned int>(width),
                    static_cast<unsigned int>(height),
                    output->linesize[0],
                    output->data[0],
                    NVCV_RGB10A2,
                    NVCV_P32,
                    NVCV_CHUNKY,
                    NVCV_CPU),
                "NvCVImage_Init(RGB10A2 output)");
            destination.colorspace = outputColorspace_;
            checkNv(
                NvCVImage_Transfer(&source, &destination, 1.0F, kCudaStream, nullptr),
                "NvCVImage_Transfer(RGB10A2 output)");
            checkNv(NvVFX_CudaStreamSynchronize(kCudaStream), "NvVFX_CudaStreamSynchronize");
            checkAv(av_frame_copy_props(output.get(), &properties), "Copy effect output properties");
            output->pts = pts;
            sink(*output, pts);
        }

        NvVFX_Handle effect_ = nullptr;
        NvCVImage inputGpu_{};
        NvCVImage currentGpu_{};
        NvCVImage outputGpu_{};
        NvCVImage transferTemporary_{};
        CudaImageConverter cudaImageConverter_;
        AVBufferRef *gpuOutputFramesContext_ = nullptr;
        unsigned int outputColorspace_ = NVCV_709 | NVCV_CHROMA_MPEG2;

    private:
        bool transferCudaYuvInput(
            const AVFrame &input,
            NvCVImage &destination,
            unsigned int colorspace,
            const char *destinationFormat) {
            if (transferInputDisabled_ ||
                input.format != AV_PIX_FMT_CUDA ||
                input.hw_frames_ctx == nullptr || input.hw_frames_ctx->data == nullptr) {
                return false;
            }
            const auto *frames =
                    reinterpret_cast<const AVHWFramesContext *>(input.hw_frames_ctx->data);
            if (frames->format != AV_PIX_FMT_CUDA ||
                (frames->sw_format != AV_PIX_FMT_NV12 &&
                 frames->sw_format != AV_PIX_FMT_P010LE)) {
                return false;
            }
            const char *sourceFormat =
                    frames->sw_format == AV_PIX_FMT_P010LE ? "P010" : "NV12";
            const bool supportedDestination =
                    (destination.pixelFormat == NVCV_RGB ||
                     destination.pixelFormat == NVCV_RGBA) &&
                    (destination.componentType == NVCV_U8 ||
                     destination.componentType == NVCV_F32);
            if (frames->sw_format != AV_PIX_FMT_NV12 || !supportedDestination) {
                reportConversionFallback(
                    reportedInputTransferFallback_,
                    "NVDEC-to-Effect",
                    sourceFormat,
                    destinationFormat);
                transferInputDisabled_ = true;
                return false;
            }
            if (!hasContiguousNv12Storage(input)) {
                reportConversionFallback(
                    reportedInputTransferFallback_,
                    "NVDEC-to-Effect",
                    sourceFormat,
                    destinationFormat);
                transferInputDisabled_ = true;
                return false;
            }

            NvCVImage source{};
            const NvCV_Status initStatus = NvCVImage_Init(
                &source,
                static_cast<unsigned int>(input.width),
                static_cast<unsigned int>(input.height),
                input.linesize[0],
                input.data[0],
                NVCV_YUV420,
                NVCV_U8,
                NVCV_NV12,
                NVCV_GPU);
            if (initStatus != NVCV_SUCCESS) {
                reportConversionFallback(
                    reportedInputTransferFallback_,
                    "NVDEC-to-Effect",
                    sourceFormat,
                    destinationFormat);
                transferInputDisabled_ = true;
                return false;
            }
            source.colorspace = colorspace;
            destination.colorspace = colorspace;
            const NvCV_Status transferStatus = NvCVImage_Transfer(
                &source, &destination, 1.0F, kCudaStream, &transferTemporary_);
            if (transferStatus != NVCV_SUCCESS) {
                reportConversionFallback(
                    reportedInputTransferFallback_,
                    "NVDEC-to-Effect",
                    sourceFormat,
                    destinationFormat);
                transferInputDisabled_ = true;
                return false;
            }
            return true;
        }

        bool transferRgb10A2ToCudaYuv(
            NvCVImage &source,
            AVFrame &destination,
            unsigned int colorspace) {
            if (transferOutputDisabled_ ||
                destination.format != AV_PIX_FMT_CUDA ||
                destination.hw_frames_ctx == nullptr ||
                destination.hw_frames_ctx->data == nullptr) {
                return false;
            }
            const auto *frames =
                    reinterpret_cast<const AVHWFramesContext *>(destination.hw_frames_ctx->data);
            if (frames->sw_format != AV_PIX_FMT_NV12 &&
                frames->sw_format != AV_PIX_FMT_P010LE) {
                return false;
            }
            if ((source.pixelFormat != NVCV_RGB && source.pixelFormat != NVCV_RGBA) ||
                (source.componentType != NVCV_U8 && source.componentType != NVCV_F32) ||
                frames->sw_format != AV_PIX_FMT_NV12) {
                reportConversionFallback(
                    reportedOutputTransferFallback_,
                    "Effect-to-NVENC",
                    "RGB10A2",
                    frames->sw_format == AV_PIX_FMT_P010LE ? "P010" : "NV12");
                transferOutputDisabled_ = true;
                return false;
            }
            if (!hasContiguousNv12Storage(destination)) {
                reportConversionFallback(
                    reportedOutputTransferFallback_,
                    "Effect-to-NVENC",
                    "RGB10A2",
                    "NV12");
                transferOutputDisabled_ = true;
                return false;
            }

            NvCVImage converted{};
            const NvCV_Status initStatus = NvCVImage_Init(
                &converted,
                static_cast<unsigned int>(destination.width),
                static_cast<unsigned int>(destination.height),
                destination.linesize[0],
                destination.data[0],
                NVCV_YUV420,
                NVCV_U8,
                NVCV_NV12,
                NVCV_GPU);
            if (initStatus != NVCV_SUCCESS) {
                reportConversionFallback(
                    reportedOutputTransferFallback_,
                    "Effect-to-NVENC",
                    "RGB10A2",
                    "NV12");
                transferOutputDisabled_ = true;
                return false;
            }
            source.colorspace = colorspace;
            converted.colorspace = colorspace;
            const NvCV_Status transferStatus = NvCVImage_Transfer(
                &source, &converted, 1.0F, kCudaStream, &transferTemporary_);
            if (transferStatus != NVCV_SUCCESS) {
                reportConversionFallback(
                    reportedOutputTransferFallback_,
                    "Effect-to-NVENC",
                    "RGB10A2",
                    "NV12");
                transferOutputDisabled_ = true;
                return false;
            }
            return true;
        }

        void reportConversionFallback(
            bool &reported,
            const char *stage,
            const char *sourceFormat,
            const char *destinationFormat) {
            if (reported) {
                return;
            }
            std::cerr << "nvConvert: " << stage << ": "
                    << sourceFormat << " to " << destinationFormat
                    << "; using CUDA conversion kernels\n";
            reported = true;
        }

        bool reportedInputTransferFallback_ = false;
        bool reportedOutputTransferFallback_ = false;
        bool transferInputDisabled_ = false;
        bool transferOutputDisabled_ = false;

    protected:
        void setOutputColorspace(const AVFrame &input) {
            switch (input.colorspace) {
                case AVCOL_SPC_BT709:
                    outputColorspace_ = NVCV_709;
                    break;
                case AVCOL_SPC_BT2020_NCL:
                case AVCOL_SPC_BT2020_CL:
                    outputColorspace_ = NVCV_2020;
                    break;
                case AVCOL_SPC_BT470BG:
                case AVCOL_SPC_SMPTE170M:
                    outputColorspace_ = NVCV_601;
                    break;
                default:
                    outputColorspace_ = input.height >= 720 ? NVCV_709 : NVCV_601;
                    break;
            }
            if (input.color_range == AVCOL_RANGE_JPEG) {
                outputColorspace_ |= NVCV_FULL_RANGE;
            }
            outputColorspace_ |= NVCV_CHROMA_MPEG2;
        }
    };

    class VideoSuperResolution final : public NvidiaEffectBase {
    public:
        explicit VideoSuperResolution(const EffectOptions &options)
            : scale_(options.scale),
              targetShortSide_(options.targetShortSide),
              strength_(options.strength),
              quality_(options.quality) {
            createEffect(NVVFX_FX_VIDEO_SUPER_RES);
        }

        VideoDimensions outputDimensions(int inputWidth, int inputHeight) const override {
            return calculateVsrOutputDimensions(
                inputWidth, inputHeight, scale_, targetShortSide_);
        }

        std::vector<std::string> processingMetadata(int inputWidth, int inputHeight) const override {
            const VideoDimensions dimensions = outputDimensions(inputWidth, inputHeight);
            return {"VSR:" + std::to_string(dimensions.width) + "x" +
                    std::to_string(dimensions.height) + ",q=" + std::to_string(quality_)
            };
        }

        AVPixelFormat outputPixelFormat() const override {
            return AV_PIX_FMT_X2BGR10LE;
        }

    protected:
        bool supportsCudaInput(const AVFrame &input) const override {
            return supportsCudaEffectInput(input);
        }

        bool supportsGpuOutput() const override {
            return true;
        }

        bool supportsGpuOutputFormat(AVPixelFormat format) const override {
            return format == AV_PIX_FMT_P010LE || format == AV_PIX_FMT_NV12 ||
                   format == AV_PIX_FMT_X2BGR10LE;
        }

    public:
        void process(const AVFrame &input, int64_t inputPts, const FrameSink &sink) override {
            checkInput(input);
            if (input.height < 90 || input.height > 2160 ||
                (scale_ == 3.0F && input.height > 720) ||
                (scale_ == 4.0F && input.height > 540)) {
                throw std::runtime_error(
                    "Input height is outside the resolution range supported by VideoSuperRes for this scale");
            }

            const VideoDimensions output =
                    outputDimensions(input.width, input.height);
            const int width = output.width;
            const int height = output.height;

            if (!loaded_) {
                allocateWorkingImage(inputGpu_, input.width, input.height);
                allocateWorkingImage(outputGpu_, width, height);

                checkNv(
                    NvVFX_SetU32(
                        effect_, NVVFX_IMAGE_ENCODING_MODE, NVVFX_IMAGE_ENCODING_RGB10A2),
                    "NvVFX_SetU32(ImageEncodingMode)");
                checkNv(
                    NvVFX_SetImage(effect_, NVVFX_INPUT_IMAGE, &inputGpu_),
                    "NvVFX_SetImage(input)");
                checkNv(
                    NvVFX_SetImage(effect_, NVVFX_OUTPUT_IMAGE, &outputGpu_),
                    "NvVFX_SetImage(output)");
                setStream();
                checkNv(
                    NvVFX_SetU32(effect_, NVVFX_QUALITY_LEVEL, quality_),
                    "NvVFX_SetU32(QualityLevel)");
                checkNv(
                    NvVFX_SetF32(effect_, NVVFX_STRENGTH, strength_),
                    "NvVFX_SetF32(Strength)");
                checkVfxRuntime(
                    "NvVFX_Load", "VideoSuperRes", [&] {
                        return NvVFX_Load(effect_);
                    });
                inputWidth_ = input.width;
                inputHeight_ = input.height;
                loaded_ = true;
            } else if (input.width != inputWidth_ || input.height != inputHeight_) {
                throw std::runtime_error("Input dimensions changed while VideoSuperRes was running");
            }

            FramePtr encoderOutput;
            NvCVImage encoderOutputImage{};
            const bool directRgbOutput = usesRgb10A2GpuOutput();
            if (directRgbOutput) {
                encoderOutput = allocateGpuOutputFrame(width, height);
                initializeGpuRgb10A2View(*encoderOutput, encoderOutputImage);
            }
            transferInput(input, inputGpu_);
            if (directRgbOutput) {
                encoderOutputImage.colorspace = outputColorspace_;
                checkNv(
                    NvVFX_SetImage(effect_, NVVFX_OUTPUT_IMAGE, &encoderOutputImage),
                    "NvVFX_SetImage(NVENC RGB10A2 output)");
            }
            checkNv(NvVFX_Run(effect_, 0), "NvVFX_Run(VideoSuperRes)");
            if (directRgbOutput) {
                encoderOutput = prepareGpuOutputFrame(std::move(encoderOutput), input, inputPts);
                sink(*encoderOutput, inputPts);
            } else {
                transferWorkingOutput(outputGpu_, input, width, height, sink, inputPts);
            }
        }

    private:
        float scale_;
        unsigned int targetShortSide_;
        float strength_;
        unsigned int quality_;
        int inputWidth_ = 0;
        int inputHeight_ = 0;
        bool loaded_ = false;
    };

    class VideoFrameGeneration final : public NvidiaEffectBase {
    public:
        explicit VideoFrameGeneration(const EffectOptions &options)
            : multiplier_(options.multiplier),
              mode_(options.vfgMode),
              automaticShotChangeDetection_(options.automaticShotChangeDetection) {
            createEffect(NVVFX_FX_VIDEO_FRAME_GENERATION);
        }

        VideoDimensions outputDimensions(int inputWidth, int inputHeight) const override {
            return {inputWidth, inputHeight};
        }

        std::vector<std::string> processingMetadata(int, int) const override {
            const char *mode = mode_ == 0 ? "L" : mode_ == 1 ? "M" : "H";
            return {"VFG:x" + std::to_string(multiplier_) + ",mod=" + mode};
        }

        int frameMultiplier() const override {
            return static_cast<int>(multiplier_);
        }

        AVPixelFormat outputPixelFormat() const override {
            return AV_PIX_FMT_X2BGR10LE;
        }

    protected:
        bool supportsCudaInput(const AVFrame &input) const override {
            return supportsCudaEffectInput(input);
        }

        bool supportsGpuOutput() const override {
            return true;
        }

        bool supportsGpuOutputFormat(AVPixelFormat format) const override {
            return format == AV_PIX_FMT_P010LE || format == AV_PIX_FMT_NV12 ||
                   format == AV_PIX_FMT_X2BGR10LE;
        }

    public:
        void process(const AVFrame &input, int64_t inputPts, const FrameSink &sink) override {
            checkInput(input);
            initialize(input);

            if (!hasPrevious_) {
                transferInput(input, previousFrameGpu());
                previousPts_ = inputPts;
                hasPrevious_ = true;
                transferWorkingOutput(
                    previousFrameGpu(), input, input.width, input.height, sink,
                    inputPts * static_cast<int64_t>(multiplier_));
                return;
            }
            if (inputPts <= previousPts_) {
                throw std::runtime_error("VideoFrameGeneration requires strictly increasing input timestamps");
            }

            NvCVImage &current = currentFrameGpu();
            NvCVImage &previous = previousFrameGpu();
            transferInput(input, current);
            checkNv(
                NvVFX_SetImage(effect_, NVVFX_INPUT_IMAGE_0, &previous),
                "NvVFX_SetImage(previous input)");
            checkNv(
                NvVFX_SetImage(effect_, NVVFX_INPUT_IMAGE_1, &current),
                "NvVFX_SetImage(current input)");
            checkNv(
                NvVFX_SetU32(effect_, NVVFXVIDEOFRAMEGENERATION_SHOT_CHANGE, 0),
                "NvVFX_SetU32(ShotChange)");

            const int64_t sourceSpan = inputPts - previousPts_;
            for (unsigned int index = 1; index < multiplier_; ++index) {
                FramePtr encoderOutput;
                NvCVImage encoderOutputImage{};
                const bool directRgbOutput = usesRgb10A2GpuOutput();
                if (directRgbOutput) {
                    encoderOutput = allocateGpuOutputFrame(input.width, input.height);
                    initializeGpuRgb10A2View(*encoderOutput, encoderOutputImage);
                    encoderOutputImage.colorspace = outputColorspace_;
                    checkNv(
                        NvVFX_SetImage(effect_, NVVFX_OUTPUT_IMAGE, &encoderOutputImage),
                        "NvVFX_SetImage(NVENC RGB10A2 output)");
                }
                checkNv(
                    NvVFX_SetU32(effect_, NVVFXVIDEOFRAMEGENERATION_FRAME_INDEX, index),
                    "NvVFX_SetU32(FrameIndex)");
                checkNv(NvVFX_Run(effect_, 0), "NvVFX_Run(VideoFrameGeneration)");
                const int64_t outputPts =
                        previousPts_ * static_cast<int64_t>(multiplier_) + sourceSpan * index;
                if (directRgbOutput) {
                    encoderOutput =
                            prepareGpuOutputFrame(std::move(encoderOutput), input, outputPts);
                    sink(*encoderOutput, outputPts);
                } else {
                    transferWorkingOutput(
                        outputGpu_, input, input.width, input.height, sink, outputPts);
                }
            }

            transferWorkingOutput(
                current, input, input.width, input.height, sink,
                inputPts * static_cast<int64_t>(multiplier_));
            previousUsesInputGpu_ = !previousUsesInputGpu_;
            previousPts_ = inputPts;
        }

    private:
        NvCVImage &previousFrameGpu() {
            return previousUsesInputGpu_ ? inputGpu_ : currentGpu_;
        }

        NvCVImage &currentFrameGpu() {
            return previousUsesInputGpu_ ? currentGpu_ : inputGpu_;
        }

        void initialize(const AVFrame &input) {
            if (loaded_) {
                if (input.width != inputWidth_ || input.height != inputHeight_) {
                    throw std::runtime_error("Input dimensions changed while VideoFrameGeneration was running");
                }
                return;
            }

            allocateWorkingImage(inputGpu_, input.width, input.height);
            allocateWorkingImage(currentGpu_, input.width, input.height);
            allocateWorkingImage(outputGpu_, input.width, input.height);

            setStream();
            checkNv(
                NvVFX_SetU32(effect_, NVVFX_INPUT_WIDTH, static_cast<unsigned int>(input.width)),
                "NvVFX_SetU32(InputWidth)");
            checkNv(
                NvVFX_SetU32(effect_, NVVFX_INPUT_HEIGHT, static_cast<unsigned int>(input.height)),
                "NvVFX_SetU32(InputHeight)");
            checkNv(
                NvVFX_SetU32(effect_, NVVFXVIDEOFRAMEGENERATION_MODE, mode_),
                "NvVFX_SetU32(Mode)");
            checkNv(
                NvVFX_SetU32(
                    effect_, NVVFXVIDEOFRAMEGENERATION_AUTOMATIC_SHOT_CHANGE_DETECTION_ENABLED,
                    automaticShotChangeDetection_ ? 1U : 0U),
                "NvVFX_SetU32(AutomaticShotChangeDetectionEnabled)");
            checkVfxRuntime(
                "NvVFX_Load", "VideoFrameGeneration", [&] {
                    return NvVFX_Load(effect_);
                });
            checkNv(
                NvVFX_SetImage(effect_, NVVFX_OUTPUT_IMAGE, &outputGpu_),
                "NvVFX_SetImage(output)");
            checkNv(
                NvVFX_SetU32(effect_, NVVFXVIDEOFRAMEGENERATION_FRAME_MULTIPLIER, multiplier_),
                "NvVFX_SetU32(FrameMultiplier)");
            inputWidth_ = input.width;
            inputHeight_ = input.height;
            loaded_ = true;
        }

        unsigned int multiplier_;
        unsigned int mode_;
        bool automaticShotChangeDetection_;
        int inputWidth_ = 0;
        int inputHeight_ = 0;
        int64_t previousPts_ = 0;
        bool previousUsesInputGpu_ = true;
        bool loaded_ = false;
        bool hasPrevious_ = false;
    };

    class TrueHdr final : public NvidiaEffectBase {
    public:
        explicit TrueHdr(const EffectOptions &options)
            : contrast_(options.contrast),
              saturation_(options.saturation),
              middleGray_(options.middleGray),
              luminance_(options.luminance),
              debandingOff_(options.debandingOff) {
            createEffect(NVVFX_FX_TRUE_HDR);
        }

        ~TrueHdr() override {
            if (inputToSdkFormat_ != nullptr) {
                sws_freeContext(inputToSdkFormat_);
            }
        }

        VideoDimensions outputDimensions(int inputWidth, int inputHeight) const override {
            return {inputWidth, inputHeight};
        }

        AVPixelFormat outputPixelFormat() const override {
            return AV_PIX_FMT_X2BGR10LE;
        }

        bool requiresRgb10A2Input() const override {
            return false;
        }

        bool isHdrOutput() const override {
            return true;
        }

        std::vector<std::string> processingMetadata(int, int) const override {
            return {
                "SDR>HDR:c" + std::to_string(contrast_) +
                ",s" + std::to_string(saturation_) +
                ",g" + std::to_string(middleGray_) +
                ",l" + std::to_string(luminance_) +
                ",db=" + (debandingOff_ ? "off" : "on")
            };
        }

    protected:
        bool supportsCudaInput(const AVFrame &input) const override {
            return supportsCudaYuvInput(input);
        }

        bool supportsGpuOutput() const override {
            return true;
        }

        AVPixelFormat gpuOutputFormat() const override {
            return AV_PIX_FMT_P010LE;
        }

        bool supportsGpuOutputFormat(AVPixelFormat format) const override {
            return format == AV_PIX_FMT_P010LE || format == AV_PIX_FMT_X2BGR10LE;
        }

    public:
        void process(const AVFrame &input, int64_t inputPts, const FrameSink &sink) override {
            if (input.data[0] == nullptr || input.width <= 0 || input.height <= 0) {
                throw std::runtime_error("TrueHDR requires a valid video frame");
            }
            const bool tenBitInput = isTenBitInput(input);
            if (input.format == AV_PIX_FMT_CUDA && !supportsCudaInput(input)) {
                throw std::runtime_error("TrueHDR supports CUDA NV12 and P010 input frames");
            }
            setOutputColorspace(input);
            initialize(input, tenBitInput);
            inputGpu_.colorspace = outputColorspace_;
            if (input.format == AV_PIX_FMT_CUDA) {
                const auto *hardwareFrames =
                        reinterpret_cast<const AVHWFramesContext *>(input.hw_frames_ctx->data);
                if (tenBitInput) {
                    transferCudaYuvToRgb10A2(
                        input, inputGpu_, *hardwareFrames, outputColorspace_);
                } else {
                    transferCudaYuvToRgba8(
                        input, inputGpu_, *hardwareFrames, outputColorspace_);
                }
            } else if (tenBitInput) {
                if (input.format == AV_PIX_FMT_X2BGR10LE) {
                    cudaImageConverter_.copyRgb10A2ToGpu(input, inputGpu_);
                } else {
                    FramePtr packedInput = convertSoftwareInput(input, AV_PIX_FMT_X2BGR10LE);
                    cudaImageConverter_.copyRgb10A2ToGpu(*packedInput, inputGpu_);
                }
            } else {
                if (input.format == AV_PIX_FMT_RGBA) {
                    transferRgba8Input(input, inputGpu_);
                } else {
                    FramePtr rgbaInput = convertSoftwareInput(input, AV_PIX_FMT_RGBA);
                    transferRgba8Input(*rgbaInput, inputGpu_);
                }
            }
            FramePtr encoderOutput;
            NvCVImage encoderOutputImage{};
            const bool directRgbOutput = usesRgb10A2GpuOutput();
            if (directRgbOutput) {
                encoderOutput = allocateGpuOutputFrame(input.width, input.height);
                initializeGpuRgb10A2View(*encoderOutput, encoderOutputImage);
                encoderOutputImage.colorspace =
                        NVCV_2020 | NVCV_FULL_RANGE | NVCV_CHROMA_MPEG2;
                checkNv(
                    NvVFX_SetImage(effect_, NVVFX_OUTPUT_IMAGE, &encoderOutputImage),
                    "NvVFX_SetImage(NVENC RGB10A2 output)");
            }
            checkNv(NvVFX_Run(effect_, 0), "NvVFX_Run(TrueHDR)");
            outputColorspace_ = NVCV_2020 | NVCV_FULL_RANGE | NVCV_CHROMA_MPEG2;

            if (directRgbOutput) {
                encoderOutput = prepareGpuOutputFrame(
                    std::move(encoderOutput), input, inputPts);
                setHdrProperties(*encoderOutput);
                sink(*encoderOutput, inputPts);
                return;
            }

            if (gpuOutputFramesContext_ != nullptr) {
                outputGpu_.colorspace = outputColorspace_;
                FramePtr output(av_frame_alloc());
                if (!output) {
                    throw std::runtime_error("Could not allocate a TrueHDR NVENC output frame");
                }
                const int bufferResult =
                        av_hwframe_get_buffer(gpuOutputFramesContext_, output.get(), 0);
                if (bufferResult < 0) {
                    char error[AV_ERROR_MAX_STRING_SIZE] = {};
                    av_strerror(bufferResult, error, sizeof(error));
                    throw std::runtime_error(std::string("Allocate TrueHDR P010 CUDA frame: ") + error);
                }
                convertRgb10A2ToCudaYuv(
                    outputGpu_, *output, NVCV_2020 | NVCV_CHROMA_MPEG2);
                checkNv(NvVFX_CudaStreamSynchronize(kCudaStream), "NvVFX_CudaStreamSynchronize");
                checkAv(av_frame_copy_props(output.get(), &input), "Copy TrueHDR output properties");
                setHdrProperties(*output);
                output->pts = inputPts;
                sink(*output, inputPts);
                return;
            }

            FramePtr output = makeFrame(AV_PIX_FMT_X2BGR10LE, input.width, input.height);
            NvCVImage destination{};
            checkNv(
                NvCVImage_Init(
                    &destination,
                    static_cast<unsigned int>(input.width),
                    static_cast<unsigned int>(input.height),
                    output->linesize[0],
                    output->data[0],
                    NVCV_RGB10A2,
                    NVCV_P32,
                    NVCV_INTERLEAVED,
                    NVCV_CPU),
                "NvCVImage_Init(TrueHDR output)");
            checkNv(
                NvCVImage_Transfer(&outputGpu_, &destination, 1.0F, kCudaStream, nullptr),
                "NvCVImage_Transfer(TrueHDR output)");
            checkNv(NvVFX_CudaStreamSynchronize(kCudaStream), "NvVFX_CudaStreamSynchronize");
            checkAv(av_frame_copy_props(output.get(), &input), "Copy TrueHDR output properties");
            setHdrProperties(*output);
            output->pts = inputPts;
            sink(*output, inputPts);
        }

    private:
        static bool isTenBitInput(const AVFrame &input) {
            AVPixelFormat format = static_cast<AVPixelFormat>(input.format);
            if (input.format == AV_PIX_FMT_CUDA) {
                if (input.hw_frames_ctx == nullptr || input.hw_frames_ctx->data == nullptr) {
                    throw std::runtime_error("TrueHDR CUDA input has no hardware frame context");
                }
                const auto *frames =
                        reinterpret_cast<const AVHWFramesContext *>(input.hw_frames_ctx->data);
                format = frames->sw_format;
            }
            const AVPixFmtDescriptor *descriptor = av_pix_fmt_desc_get(format);
            if (descriptor == nullptr || descriptor->nb_components == 0) {
                throw std::runtime_error("TrueHDR input has an unsupported pixel format");
            }
            if (descriptor->comp[0].depth > 10) {
                throw std::runtime_error("TrueHDR does not support input above 10-bit depth");
            }
            return descriptor->comp[0].depth > 8;
        }

        FramePtr convertSoftwareInput(const AVFrame &input, AVPixelFormat outputFormat) {
            FramePtr converted = makeFrame(outputFormat, input.width, input.height);
            inputToSdkFormat_ = sws_getCachedContext(
                inputToSdkFormat_,
                input.width,
                input.height,
                static_cast<AVPixelFormat>(input.format),
                input.width,
                input.height,
                outputFormat,
                SWS_BICUBIC,
                nullptr,
                nullptr,
                nullptr);
            if (inputToSdkFormat_ == nullptr) {
                throw std::runtime_error("Could not create TrueHDR input pixel-format converter");
            }
            const AVPixFmtDescriptor *inputDescriptor = av_pix_fmt_desc_get(
                static_cast<AVPixelFormat>(input.format));
            if (inputDescriptor == nullptr ||
                (inputDescriptor->flags & AV_PIX_FMT_FLAG_RGB) == 0) {
                const int *coefficients =
                        sws_getCoefficients(swsColorspaceId(input.colorspace, input.height));
                const int sourceIsFullRange = input.color_range == AVCOL_RANGE_JPEG ? 1 : 0;
                checkAv(
                    sws_setColorspaceDetails(
                        inputToSdkFormat_, coefficients, sourceIsFullRange,
                        coefficients, 1, 0, 1 << 16, 1 << 16),
                    "Configure TrueHDR input color conversion");
            }
            checkAv(
                av_frame_copy_props(converted.get(), &input),
                "Copy TrueHDR input properties");
            if (outputFormat == AV_PIX_FMT_RGBA) {
                converted->color_range = AVCOL_RANGE_JPEG;
            }
            const int convertedRows = sws_scale(
                inputToSdkFormat_,
                input.data,
                input.linesize,
                0,
                input.height,
                converted->data,
                converted->linesize);
            if (convertedRows != input.height) {
                throw std::runtime_error("FFmpeg produced an incomplete TrueHDR input frame");
            }
            return converted;
        }

        static void setHdrProperties(AVFrame &frame) {
            frame.color_range = AVCOL_RANGE_MPEG;
            frame.colorspace = AVCOL_SPC_BT2020_NCL;
            frame.color_primaries = AVCOL_PRI_BT2020;
            frame.color_trc = AVCOL_TRC_SMPTE2084;
        }

        void initialize(const AVFrame &input, bool tenBitInput) {
            if (loaded_) {
                if (input.width != inputWidth_ || input.height != inputHeight_) {
                    throw std::runtime_error("Input dimensions changed while TrueHDR was running");
                }
                if (tenBitInput != tenBitInput_) {
                    throw std::runtime_error("Input bit depth changed while TrueHDR was running");
                }
                return;
            }

            const auto inputPixelFormat = tenBitInput ? NVCV_RGB10A2 : NVCV_RGBA;
            const auto inputComponentType = tenBitInput ? NVCV_P32 : NVCV_U8;
            checkNv(
                NvCVImage_Alloc(
                    &inputGpu_,
                    static_cast<unsigned int>(input.width),
                    static_cast<unsigned int>(input.height),
                    inputPixelFormat,
                    inputComponentType,
                    NVCV_INTERLEAVED,
                    NVCV_GPU,
                    32),
                tenBitInput
                    ? "NvCVImage_Alloc(TrueHDR RGB10A2 input)"
                    : "NvCVImage_Alloc(TrueHDR RGBA8 input)");
            checkNv(
                NvCVImage_Alloc(
                    &outputGpu_,
                    static_cast<unsigned int>(input.width),
                    static_cast<unsigned int>(input.height),
                    NVCV_RGB10A2,
                    NVCV_P32,
                    NVCV_INTERLEAVED,
                    NVCV_GPU,
                    32),
                "NvCVImage_Alloc(TrueHDR output)");

            setStream();
            checkNv(
                NvVFX_SetU32(effect_, NVVFXTRUEHDR_CONTRAST, contrast_),
                "NvVFX_SetU32(Contrast)");
            checkNv(
                NvVFX_SetU32(effect_, NVVFXTRUEHDR_SATURATION, saturation_),
                "NvVFX_SetU32(Saturation)");
            checkNv(
                NvVFX_SetU32(effect_, NVVFXTRUEHDR_MIDDLE_GRAY, middleGray_),
                "NvVFX_SetU32(MiddleGray)");
            checkNv(
                NvVFX_SetU32(effect_, NVVFXTRUEHDR_LUMINANCE, luminance_),
                "NvVFX_SetU32(Luminance)");
            checkNv(
                NvVFX_SetU32(effect_, NVVFXTRUEHDR_DEBANDING_OFF, debandingOff_ ? 1U : 0U),
                "NvVFX_SetU32(DebandingOff)");
            inputGpu_.colorspace = outputColorspace_;
            checkNv(
                NvVFX_SetImage(effect_, NVVFX_INPUT_IMAGE, &inputGpu_),
                "NvVFX_SetImage(input)");
            checkNv(
                NvVFX_SetImage(effect_, NVVFX_OUTPUT_IMAGE, &outputGpu_),
                "NvVFX_SetImage(output)");
            checkVfxRuntime(
                "NvVFX_Load", "TrueHDR", [&] {
                    return NvVFX_Load(effect_);
                });
            inputWidth_ = input.width;
            inputHeight_ = input.height;
            tenBitInput_ = tenBitInput;
            loaded_ = true;
        }

        unsigned int contrast_;
        unsigned int saturation_;
        unsigned int middleGray_;
        unsigned int luminance_;
        bool debandingOff_;
        int inputWidth_ = 0;
        int inputHeight_ = 0;
        bool tenBitInput_ = false;
        bool loaded_ = false;
        SwsContext *inputToSdkFormat_ = nullptr;
    };
} // namespace

std::unique_ptr<FrameEffect> createNvidiaVideoEffect(const EffectOptions &options) {
    if (options.name == "vsr") {
        return std::make_unique<VideoSuperResolution>(options);
    }
    if (options.name == "vfg") {
        return std::make_unique<VideoFrameGeneration>(options);
    }
    if (options.name == "truehdr") {
        return std::make_unique<TrueHdr>(options);
    }
    throw std::runtime_error("Unknown NVIDIA effect: " + options.name);
}
