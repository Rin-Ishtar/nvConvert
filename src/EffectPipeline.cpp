#include "EffectProcessor.h"

extern "C" {
#include <libavutil/error.h>
#include <libavutil/hwcontext.h>
}

#include <algorithm>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>

namespace {
    struct BufferRefDeleter {
        void operator()(AVBufferRef *reference) const {
            av_buffer_unref(&reference);
        }
    };

    using BufferRefPtr = std::unique_ptr<AVBufferRef, BufferRefDeleter>;

    class EffectPipeline final : public FrameEffect {
    public:
        explicit EffectPipeline(std::vector<std::unique_ptr<FrameEffect> > effects)
            : effects_(std::move(effects)) {
            intermediateFramesContexts_.resize(effects_.size());
            intermediateFrameContextAttempted_.resize(effects_.size(), false);
            for (const auto &effect: effects_) {
                const int multiplier = effect->frameMultiplier();
                if (multiplier <= 0 ||
                    frameMultiplier_ > std::numeric_limits<int>::max() / multiplier) {
                    throw std::runtime_error("Combined effect frame multiplier is out of range");
                }
                frameMultiplier_ *= multiplier;
            }
        }

        VideoDimensions outputDimensions(int inputWidth, int inputHeight) const override {
            VideoDimensions dimensions{inputWidth, inputHeight};
            for (const auto &effect: effects_) {
                dimensions = effect->outputDimensions(dimensions.width, dimensions.height);
            }
            return dimensions;
        }

        int frameMultiplier() const override {
            return frameMultiplier_;
        }

        AVPixelFormat outputPixelFormat() const override {
            return effects_.back()->outputPixelFormat();
        }

        std::vector<std::string> processingMetadata(int inputWidth, int inputHeight) const override {
            std::vector<std::string> metadata;
            VideoDimensions dimensions{inputWidth, inputHeight};
            for (const auto &effect: effects_) {
                std::vector<std::string> effectMetadata =
                        effect->processingMetadata(dimensions.width, dimensions.height);
                metadata.insert(
                    metadata.end(), effectMetadata.begin(), effectMetadata.end());
                dimensions = effect->outputDimensions(dimensions.width, dimensions.height);
            }
            return metadata;
        }

        bool requiresRgb10A2Input() const override {
            return effects_.front()->requiresRgb10A2Input();
        }

        bool isHdrOutput() const override {
            for (const auto &effect: effects_) {
                if (effect->isHdrOutput()) {
                    return true;
                }
            }
            return false;
        }

        bool supportsCudaInput(const AVFrame &input) const override {
            return effects_.front()->supportsCudaInput(input);
        }

        void process(const AVFrame &input, int64_t pts, const FrameSink &sink) override {
            processFrom(0, input, pts, sink);
        }

        void finish(const FrameSink &sink) override {
            for (std::size_t index = 0; index < effects_.size(); ++index) {
                effects_[index]->finish(
                    [this, index, &sink](const AVFrame &frame, int64_t pts) {
                        processFrom(index + 1, frame, pts, sink);
                    });
            }
        }

        bool setGpuOutputFramesContext(AVBufferRef *framesContext) override {
            clearIntermediateFramesContexts();
            if (framesContext == nullptr) {
                outputDeviceContext_.reset();
                return effects_.back()->setGpuOutputFramesContext(nullptr);
            }

            if (!effects_.back()->setGpuOutputFramesContext(framesContext)) {
                outputDeviceContext_.reset();
                return false;
            }
            const auto *hardwareFrames =
                    reinterpret_cast<const AVHWFramesContext *>(framesContext->data);
            if (hardwareFrames == nullptr || hardwareFrames->device_ref == nullptr) {
                effects_.back()->setGpuOutputFramesContext(nullptr);
                throw std::runtime_error("NVENC output frame pool has no CUDA device context");
            }
            outputDeviceContext_.reset(av_buffer_ref(hardwareFrames->device_ref));
            if (outputDeviceContext_ == nullptr) {
                effects_.back()->setGpuOutputFramesContext(nullptr);
                throw std::runtime_error("Could not reference the CUDA device for effect pipeline");
            }
            return true;
        }

    private:
        void clearIntermediateFramesContexts() {
            for (std::size_t index = 0; index + 1 < effects_.size(); ++index) {
                effects_[index]->setGpuOutputFramesContext(nullptr);
                intermediateFramesContexts_[index].reset();
                intermediateFrameContextAttempted_[index] = false;
            }
        }

        bool ensureIntermediateFramesContext(std::size_t index, const AVFrame &input) {
            if (index + 1 >= effects_.size()) {
                return false;
            }
            const VideoDimensions dimensions =
                    effects_[index]->outputDimensions(input.width, input.height);
            const int width = dimensions.width;
            const int height = dimensions.height;
            if (width <= 0 || height <= 0) {
                throw std::runtime_error("Effect returned invalid intermediate dimensions");
            }

            if (intermediateFramesContexts_[index] != nullptr) {
                const auto *existing = reinterpret_cast<const AVHWFramesContext *>(
                    intermediateFramesContexts_[index]->data);
                if (existing == nullptr || existing->width != width || existing->height != height) {
                    throw std::runtime_error(
                        "Intermediate CUDA frame dimensions changed while effects were running");
                }
                return true;
            }
            if (intermediateFrameContextAttempted_[index]) {
                return false;
            }
            intermediateFrameContextAttempted_[index] = true;

            AVBufferRef *deviceContext = outputDeviceContext_.get();
            if (input.format == AV_PIX_FMT_CUDA &&
                input.hw_frames_ctx != nullptr && input.hw_frames_ctx->data != nullptr) {
                const auto *inputFrames =
                        reinterpret_cast<const AVHWFramesContext *>(input.hw_frames_ctx->data);
                if (inputFrames->device_ref != nullptr) {
                    if (deviceContext != nullptr &&
                        deviceContext->data != inputFrames->device_ref->data) {
                        throw std::runtime_error(
                            "Effect pipeline input and NVENC use different CUDA devices");
                    }
                    deviceContext = inputFrames->device_ref;
                }
            }
            if (deviceContext == nullptr) {
                reportIntermediateFallback("No CUDA device context is available");
                return false;
            }

            BufferRefPtr framesContext(av_hwframe_ctx_alloc(deviceContext));
            if (framesContext == nullptr) {
                reportIntermediateFallback("Could not allocate a CUDA frame context");
                return false;
            }
            auto *hardwareFrames =
                    reinterpret_cast<AVHWFramesContext *>(framesContext->data);
            hardwareFrames->format = AV_PIX_FMT_CUDA;
            hardwareFrames->sw_format = AV_PIX_FMT_X2BGR10LE;
            hardwareFrames->width = width;
            hardwareFrames->height = height;
            hardwareFrames->initial_pool_size = 0;
            const int initResult = av_hwframe_ctx_init(framesContext.get());
            if (initResult < 0) {
                char error[AV_ERROR_MAX_STRING_SIZE] = {};
                av_strerror(initResult, error, sizeof(error));
                reportIntermediateFallback(error);
                return false;
            }
            if (!effects_[index]->setGpuOutputFramesContext(framesContext.get())) {
                reportIntermediateFallback(
                    "The preceding effect rejected RGB10A2 CUDA output frames");
                return false;
            }

            intermediateFramesContexts_[index] = std::move(framesContext);
            if (!reportedGpuIntermediateOutput_) {
                std::cerr << "nvConvert: keeping intermediate effect frames in CUDA memory\n";
                reportedGpuIntermediateOutput_ = true;
            }
            return true;
        }

        void reportIntermediateFallback(const char *reason) {
            if (reportedGpuIntermediateFallback_) {
                return;
            }
            std::cerr << "nvConvert: CUDA intermediate frame pool unavailable ("
                    << reason << "); using host frames between effects\n";
            reportedGpuIntermediateFallback_ = true;
        }

        void processFrom(
            std::size_t index, const AVFrame &frame, int64_t pts, const FrameSink &sink) {
            if (index == effects_.size()) {
                sink(frame, pts);
                return;
            }
            if (index + 1 < effects_.size()) {
                ensureIntermediateFramesContext(index, frame);
            }
            effects_[index]->process(
                frame, pts,
                [this, index, &sink](const AVFrame &output, int64_t outputPts) {
                    processFrom(index + 1, output, outputPts, sink);
                });
        }

        std::vector<std::unique_ptr<FrameEffect> > effects_;
        std::vector<BufferRefPtr> intermediateFramesContexts_;
        std::vector<bool> intermediateFrameContextAttempted_;
        BufferRefPtr outputDeviceContext_{nullptr};
        int frameMultiplier_ = 1;
        bool reportedGpuIntermediateOutput_ = false;
        bool reportedGpuIntermediateFallback_ = false;
    };
} // namespace

void sortEffectsByPriority(std::vector<EffectOptions> &effects) {
    const auto effectPriority = [](const EffectOptions &effect) {
        if (effect.name == "truehdr") {
            return 0;
        }
        return effect.name == "vsr" ? 1 : 2;
    };
    std::stable_sort(
        effects.begin(), effects.end(), [&](const auto &left, const auto &right) {
            return effectPriority(left) < effectPriority(right);
        });
}

std::unique_ptr<FrameEffect> createEffectPipeline(
    const std::vector<EffectOptions> &effects) {
    if (effects.empty()) {
        throw std::runtime_error("At least one effect is required");
    }
    std::vector<EffectOptions> orderedEffects = effects;
    sortEffectsByPriority(orderedEffects);

    std::vector<std::unique_ptr<FrameEffect> > processors;
    processors.reserve(orderedEffects.size());
    for (const EffectOptions &effect: orderedEffects) {
        processors.push_back(createEffect(effect));
    }
    if (processors.size() == 1) {
        return std::move(processors.front());
    }
    return std::make_unique<EffectPipeline>(std::move(processors));
}
