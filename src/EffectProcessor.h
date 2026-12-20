#pragma once

#include <functional>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

extern "C" {
#include <libavutil/buffer.h>
#include <libavutil/frame.h>
#include <libavutil/pixfmt.h>
}

using FrameSink = std::function<void(const AVFrame &, int64_t)>;

struct VideoDimensions {
    int width;
    int height;
};

VideoDimensions calculateVsrOutputDimensions(
    int inputWidth, int inputHeight, float scale, int targetShortSide);

class FrameEffect {
public:
    virtual ~FrameEffect() = default;

    virtual VideoDimensions outputDimensions(int inputWidth, int inputHeight) const = 0;

    virtual int frameMultiplier() const = 0;

    virtual AVPixelFormat outputPixelFormat() const = 0;

    virtual std::vector<std::string> processingMetadata(int, int) const { return {}; }
    virtual bool requiresRgb10A2Input() const { return true; }
    virtual bool isHdrOutput() const { return false; }
    virtual bool supportsCudaInput(const AVFrame &) const { return false; }

    virtual void process(const AVFrame &inputFrame, int64_t inputPts, const FrameSink &sink) = 0;

    virtual void finish(const FrameSink &sink) = 0;

    virtual bool setGpuOutputFramesContext(AVBufferRef *) { return false; }
};

struct EffectOptions {
    std::string name;
    float scale = 2.0F;
    int targetShortSide = 0;
    float strength = 1.0F;
    unsigned int quality = 2;
    unsigned int multiplier = 2;
    unsigned int vfgMode = 1;
    bool automaticShotChangeDetection = true;
    unsigned int contrast = 100;
    unsigned int saturation = 100;
    unsigned int middleGray = 50;
    unsigned int luminance = 650;
    bool debandingOff = false;
};

void sortEffectsByPriority(std::vector<EffectOptions> & effects);

std::unique_ptr<FrameEffect> createEffect(const EffectOptions &options);

std::unique_ptr<FrameEffect> createEffectPipeline(
    const std::vector<EffectOptions> &effects);
