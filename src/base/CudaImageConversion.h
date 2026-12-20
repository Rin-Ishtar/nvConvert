#pragma once

#include <cuda.h>

extern "C" {
#include <libavutil/frame.h>
#include <libavutil/hwcontext.h>
}

#include <nvCVImage.h>

class CudaImageConverter {
public:
    CudaImageConverter() = default;

    CudaImageConverter(const CudaImageConverter &) = delete;

    CudaImageConverter &operator=(const CudaImageConverter &) = delete;

    ~CudaImageConverter();

    void convertYuv420ToRgb10A2(
        const AVFrame &input,
        const AVHWFramesContext &inputFrames,
        NvCVImage &destination,
        unsigned int colorspace);

    void convertYuv420ToRgba8(
        const AVFrame &input,
        const AVHWFramesContext &inputFrames,
        NvCVImage &destination,
        unsigned int colorspace);

    void copyRgb10A2ToGpu(const AVFrame &input, NvCVImage &destination);

    void convertRgb10A2ToP010(
        const NvCVImage &input,
        AVFrame &destination,
        unsigned int colorspace);

    void convertRgb10A2ToNv12(
        const NvCVImage &input,
        AVFrame &destination,
        unsigned int colorspace);

private:
    void ensureModule(AVBufferRef *deviceReference);

    void unloadModule() noexcept;

    void convertRgb10A2ToYuv420(
        const NvCVImage &input,
        AVFrame &destination,
        unsigned int colorspace,
        AVPixelFormat outputFormat);

    CUcontext context_ = nullptr;
    CUmodule module_ = nullptr;
    CUfunction yuv420ToRgb10A2_ = nullptr;
    CUfunction yuv420ToRgba8_ = nullptr;
    CUfunction rgb10A2ToYuv420_ = nullptr;
    AVBufferRef *deviceReference_ = nullptr;
};
