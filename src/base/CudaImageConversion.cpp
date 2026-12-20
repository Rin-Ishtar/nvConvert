#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "CudaImageConversion.h"
#include "CudaImageConversionPtx.h"

extern "C" {
#include <libavutil/hwcontext_cuda.h>
}

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <system_error>

namespace {
    template<typename Function>
    Function loadCudaFunction(HMODULE library, const char *name) {
        const FARPROC address = GetProcAddress(library, name);
        if (address == nullptr) {
            throw std::runtime_error(std::string("CUDA driver is missing entry point ") + name);
        }
        return reinterpret_cast<Function>(address);
    }

    class CudaDriverApi {
    public:
        CudaDriverApi() {
            HMODULE library = LoadLibraryExW(
                L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
            if (library == nullptr) {
                const DWORD error = GetLastError();
                throw std::runtime_error(
                    "Could not load the NVIDIA CUDA driver (nvcuda.dll): " +
                    std::system_category().message(static_cast<int>(error)));
            }

            try {
                init = loadCudaFunction<decltype(init)>(library, "cuInit");
                getErrorString =
                        loadCudaFunction<decltype(getErrorString)>(library, "cuGetErrorString");
                ctxPushCurrent =
                        loadCudaFunction<decltype(ctxPushCurrent)>(library, "cuCtxPushCurrent_v2");
                ctxPopCurrent =
                        loadCudaFunction<decltype(ctxPopCurrent)>(library, "cuCtxPopCurrent_v2");
                pointerGetAttribute = loadCudaFunction<decltype(pointerGetAttribute)>(
                    library, "cuPointerGetAttribute");
                memcpy2D = loadCudaFunction<decltype(memcpy2D)>(library, "cuMemcpy2D_v2");
                moduleLoadData =
                        loadCudaFunction<decltype(moduleLoadData)>(library, "cuModuleLoadData");
                moduleGetFunction =
                        loadCudaFunction<decltype(moduleGetFunction)>(library, "cuModuleGetFunction");
                moduleUnload =
                        loadCudaFunction<decltype(moduleUnload)>(library, "cuModuleUnload");
                launchKernel =
                        loadCudaFunction<decltype(launchKernel)>(library, "cuLaunchKernel");
            } catch (...) {
                FreeLibrary(library);
                throw;
            }
            library_ = library;
        }

        ~CudaDriverApi() {
            if (library_ != nullptr) {
                FreeLibrary(library_);
            }
        }

        decltype(&cuInit) init = nullptr;
        decltype(&cuGetErrorString) getErrorString = nullptr;
        decltype(&cuCtxPushCurrent) ctxPushCurrent = nullptr;
        decltype(&cuCtxPopCurrent) ctxPopCurrent = nullptr;
        decltype(&cuPointerGetAttribute) pointerGetAttribute = nullptr;
        decltype(&cuMemcpy2D) memcpy2D = nullptr;
        decltype(&cuModuleLoadData) moduleLoadData = nullptr;
        decltype(&cuModuleGetFunction) moduleGetFunction = nullptr;
        decltype(&cuModuleUnload) moduleUnload = nullptr;
        decltype(&cuLaunchKernel) launchKernel = nullptr;

    private:
        HMODULE library_ = nullptr;
    };

    CudaDriverApi &cudaDriver() {
        static CudaDriverApi api;
        return api;
    }

    std::string cudaError(CUresult result) {
        const char *message = nullptr;
        if (cudaDriver().getErrorString(result, &message) == CUDA_SUCCESS && message != nullptr) {
            return message;
        }
        return "CUDA driver error " + std::to_string(static_cast<int>(result));
    }

    void checkCuda(CUresult result, const char *operation) {
        if (result != CUDA_SUCCESS) {
            throw std::runtime_error(std::string(operation) + ": " + cudaError(result));
        }
    }

    class CudaContextScope {
    public:
        explicit CudaContextScope(CUcontext context) {
            checkCuda(cudaDriver().ctxPushCurrent(context), "Push CUDA context");
        }

        ~CudaContextScope() {
            CUcontext poppedContext = nullptr;
            const CUresult result = cudaDriver().ctxPopCurrent(&poppedContext);
            if (result != CUDA_SUCCESS) {
                std::cerr << "nvConvert: failed to pop CUDA context: " << cudaError(result) << '\n';
            }
        }

        CudaContextScope(const CudaContextScope &) = delete;

        CudaContextScope &operator=(const CudaContextScope &) = delete;
    };

    struct CudaDevice {
        AVBufferRef *reference;
        CUcontext context;
    };

    CudaDevice getCudaDevice(AVBufferRef *deviceReference) {
        if (deviceReference == nullptr || deviceReference->data == nullptr) {
            throw std::runtime_error("CUDA frame has no device reference");
        }
        auto *device = reinterpret_cast<AVHWDeviceContext *>(deviceReference->data);
        if (device->type != AV_HWDEVICE_TYPE_CUDA || device->hwctx == nullptr) {
            throw std::runtime_error("CUDA frame references a non-CUDA device");
        }
        auto *cudaDevice = static_cast<AVCUDADeviceContext *>(device->hwctx);
        if (cudaDevice->cuda_ctx == nullptr) {
            throw std::runtime_error("CUDA device context is not initialized");
        }
        return {deviceReference, cudaDevice->cuda_ctx};
    }

    unsigned int matrixFromColorspace(unsigned int colorspace) {
        const unsigned int matrix = colorspace & 0x03U;
        return matrix <= NVCV_2020 ? matrix : NVCV_709;
    }

    int fullRangeFromColorspace(unsigned int colorspace) {
        return (colorspace & NVCV_FULL_RANGE) != 0 ? 1 : 0;
    }

    void checkDimensions(int width, int height) {
        if (width <= 0 || height <= 0 || width % 2 != 0 || height % 2 != 0) {
            throw std::runtime_error("CUDA YUV420 conversion requires positive even dimensions");
        }
    }
} // namespace

CudaImageConverter::~CudaImageConverter() {
    unloadModule();
}

void CudaImageConverter::copyRgb10A2ToGpu(
    const AVFrame &input,
    NvCVImage &destination) {
    if (input.format != AV_PIX_FMT_X2BGR10LE || input.data[0] == nullptr ||
        input.linesize[0] <= 0 || input.width <= 0 || input.height <= 0 ||
        destination.pixels == nullptr || destination.pitch <= 0 ||
        destination.width != static_cast<unsigned int>(input.width) ||
        destination.height != static_cast<unsigned int>(input.height) ||
        destination.gpuMem != NVCV_GPU || destination.pixelFormat != NVCV_RGB10A2 ||
        destination.componentType != NVCV_P32 || input.linesize[0] < input.width * 4 ||
        destination.pitch < input.width * 4) {
        throw std::runtime_error("CUDA RGB10A2 upload has incompatible image buffers");
    }

    checkCuda(cudaDriver().init(0), "Initialize CUDA driver");
    const CUdeviceptr destinationPointer =
            reinterpret_cast<CUdeviceptr>(destination.pixels);
    CUcontext context = nullptr;
    checkCuda(
        cudaDriver().pointerGetAttribute(
            &context, CU_POINTER_ATTRIBUTE_CONTEXT, destinationPointer),
        "Get CUDA context for RGB10A2 input image");
    if (context == nullptr) {
        throw std::runtime_error("Could not determine CUDA context for RGB10A2 input image");
    }

    CudaContextScope contextScope(context);
    CUDA_MEMCPY2D copy{};
    copy.srcMemoryType = CU_MEMORYTYPE_HOST;
    copy.srcHost = input.data[0];
    copy.srcPitch = static_cast<std::size_t>(input.linesize[0]);
    copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    copy.dstDevice = destinationPointer;
    copy.dstPitch = static_cast<std::size_t>(destination.pitch);
    copy.WidthInBytes = static_cast<std::size_t>(input.width) * 4U;
    copy.Height = static_cast<std::size_t>(input.height);
    checkCuda(cudaDriver().memcpy2D(&copy), "Copy CPU RGB10A2 image to CUDA memory");
}

void CudaImageConverter::ensureModule(AVBufferRef *deviceReference) {
    checkCuda(cudaDriver().init(0), "Initialize CUDA driver");
    const CudaDevice device = getCudaDevice(deviceReference);
    if (module_ != nullptr && context_ == device.context) {
        return;
    }

    unloadModule();
    deviceReference_ = av_buffer_ref(device.reference);
    if (deviceReference_ == nullptr) {
        throw std::runtime_error("Could not retain CUDA device context for conversion kernels");
    }
    context_ = device.context;

    try {
        CudaContextScope contextScope(context_);
        std::string ptx;
        for (const char *chunk: nvconvert::cudaImageConversionPtxChunks) {
            ptx += chunk;
        }
        checkCuda(
            cudaDriver().moduleLoadData(&module_, ptx.c_str()),
            "Load CUDA image conversion kernels");
        checkCuda(
            cudaDriver().moduleGetFunction(
                &yuv420ToRgb10A2_, module_, "nvconvert_yuv420_to_rgb10a2"),
            "Load CUDA YUV-to-RGB10A2 kernel");
        checkCuda(
            cudaDriver().moduleGetFunction(
                &yuv420ToRgba8_, module_, "nvconvert_yuv420_to_rgba8"),
            "Load CUDA YUV-to-RGBA8 kernel");
        checkCuda(
            cudaDriver().moduleGetFunction(
                &rgb10A2ToYuv420_, module_, "nvconvert_rgb10a2_to_yuv420"),
            "Load CUDA RGB10A2-to-YUV420 kernel");
    } catch (...) {
        unloadModule();
        throw;
    }
}

void CudaImageConverter::unloadModule() noexcept {
    if (module_ != nullptr && context_ != nullptr) {
        const CUresult pushResult = cudaDriver().ctxPushCurrent(context_);
        if (pushResult == CUDA_SUCCESS) {
            const CUresult unloadResult = cudaDriver().moduleUnload(module_);
            if (unloadResult != CUDA_SUCCESS) {
                std::cerr << "nvConvert: failed to unload CUDA conversion kernels: "
                        << cudaError(unloadResult) << '\n';
            }
            CUcontext poppedContext = nullptr;
            const CUresult popResult = cudaDriver().ctxPopCurrent(&poppedContext);
            if (popResult != CUDA_SUCCESS) {
                std::cerr << "nvConvert: failed to pop CUDA context: "
                        << cudaError(popResult) << '\n';
            }
        } else {
            std::cerr << "nvConvert: failed to activate CUDA context while unloading kernels: "
                    << cudaError(pushResult) << '\n';
        }
    }
    module_ = nullptr;
    yuv420ToRgb10A2_ = nullptr;
    yuv420ToRgba8_ = nullptr;
    rgb10A2ToYuv420_ = nullptr;
    context_ = nullptr;
    av_buffer_unref(&deviceReference_);
}

void CudaImageConverter::convertYuv420ToRgb10A2(
    const AVFrame &input,
    const AVHWFramesContext &inputFrames,
    NvCVImage &destination,
    unsigned int colorspace) {
    checkDimensions(input.width, input.height);
    if (input.format != AV_PIX_FMT_CUDA || input.hw_frames_ctx == nullptr ||
        input.data[0] == nullptr || input.data[1] == nullptr ||
        input.linesize[0] <= 0 || input.linesize[1] <= 0 ||
        destination.pixels == nullptr || destination.pitch <= 0 ||
        destination.width != static_cast<unsigned int>(input.width) ||
        destination.height != static_cast<unsigned int>(input.height) ||
        destination.gpuMem != NVCV_GPU ||
        destination.pixelFormat != NVCV_RGB10A2 ||
        destination.componentType != NVCV_P32) {
        throw std::runtime_error("CUDA YUV-to-RGB10A2 conversion has incompatible image buffers");
    }

    int inputFormat;
    if (inputFrames.sw_format == AV_PIX_FMT_NV12) {
        inputFormat = 0;
    } else if (inputFrames.sw_format == AV_PIX_FMT_P010LE) {
        inputFormat = 1;
    } else {
        throw std::runtime_error("CUDA YUV conversion supports only NV12 and P010 input");
    }
    const int sourceBytesPerSample = inputFormat == 0 ? 1 : 2;
    if (input.linesize[0] < input.width * sourceBytesPerSample ||
        input.linesize[1] < input.width * sourceBytesPerSample ||
        destination.pitch < input.width * 4) {
        throw std::runtime_error("CUDA YUV-to-RGB10A2 frame pitches are too small");
    }

    ensureModule(inputFrames.device_ref);
    CudaContextScope contextScope(context_);
    CUdeviceptr yPlane = reinterpret_cast<CUdeviceptr>(input.data[0]);
    CUdeviceptr uvPlane = reinterpret_cast<CUdeviceptr>(input.data[1]);
    CUdeviceptr rgbPlane = reinterpret_cast<CUdeviceptr>(destination.pixels);
    int yPitch = input.linesize[0];
    int uvPitch = input.linesize[1];
    int rgbPitch = destination.pitch;
    int width = input.width;
    int height = input.height;
    int matrix = static_cast<int>(matrixFromColorspace(colorspace));
    int fullRange = fullRangeFromColorspace(colorspace);
    void *arguments[] = {
        &yPlane, &uvPlane, &yPitch, &uvPitch, &rgbPlane, &rgbPitch,
        &width, &height, &inputFormat, &matrix, &fullRange
    };
    checkCuda(
        cudaDriver().launchKernel(
            yuv420ToRgb10A2_,
            (static_cast<unsigned int>(width) + 15U) / 16U,
            (static_cast<unsigned int>(height) + 15U) / 16U,
            1,
            16,
            16,
            1,
            0,
            nullptr,
            arguments,
            nullptr),
        "Launch CUDA YUV-to-RGB10A2 conversion");
}

void CudaImageConverter::convertYuv420ToRgba8(
    const AVFrame &input,
    const AVHWFramesContext &inputFrames,
    NvCVImage &destination,
    unsigned int colorspace) {
    checkDimensions(input.width, input.height);
    if (input.format != AV_PIX_FMT_CUDA || input.hw_frames_ctx == nullptr ||
        inputFrames.sw_format != AV_PIX_FMT_NV12 ||
        input.data[0] == nullptr || input.data[1] == nullptr ||
        input.linesize[0] < input.width || input.linesize[1] < input.width ||
        destination.pixels == nullptr || destination.pitch < input.width * 4 ||
        destination.width != static_cast<unsigned int>(input.width) ||
        destination.height != static_cast<unsigned int>(input.height) ||
        destination.gpuMem != NVCV_GPU || destination.pixelFormat != NVCV_RGBA ||
        destination.componentType != NVCV_U8) {
        throw std::runtime_error("CUDA NV12-to-RGBA8 conversion has incompatible image buffers");
    }

    ensureModule(inputFrames.device_ref);
    CudaContextScope contextScope(context_);
    CUdeviceptr yPlane = reinterpret_cast<CUdeviceptr>(input.data[0]);
    CUdeviceptr uvPlane = reinterpret_cast<CUdeviceptr>(input.data[1]);
    CUdeviceptr rgbaPlane = reinterpret_cast<CUdeviceptr>(destination.pixels);
    int yPitch = input.linesize[0];
    int uvPitch = input.linesize[1];
    int rgbaPitch = destination.pitch;
    int width = input.width;
    int height = input.height;
    int matrix = static_cast<int>(matrixFromColorspace(colorspace));
    int fullRange = fullRangeFromColorspace(colorspace);
    void *arguments[] = {
        &yPlane, &uvPlane, &yPitch, &uvPitch, &rgbaPlane, &rgbaPitch,
        &width, &height, &matrix, &fullRange
    };
    checkCuda(
        cudaDriver().launchKernel(
            yuv420ToRgba8_,
            (static_cast<unsigned int>(width) + 15U) / 16U,
            (static_cast<unsigned int>(height) + 15U) / 16U,
            1,
            16,
            16,
            1,
            0,
            nullptr,
            arguments,
            nullptr),
        "Launch CUDA NV12-to-RGBA8 conversion");
}

void CudaImageConverter::convertRgb10A2ToP010(
    const NvCVImage &input,
    AVFrame &destination,
    unsigned int colorspace) {
    convertRgb10A2ToYuv420(input, destination, colorspace, AV_PIX_FMT_P010LE);
}

void CudaImageConverter::convertRgb10A2ToNv12(
    const NvCVImage &input,
    AVFrame &destination,
    unsigned int colorspace) {
    convertRgb10A2ToYuv420(input, destination, colorspace, AV_PIX_FMT_NV12);
}

void CudaImageConverter::convertRgb10A2ToYuv420(
    const NvCVImage &input,
    AVFrame &destination,
    unsigned int colorspace,
    AVPixelFormat outputFormat) {
    checkDimensions(destination.width, destination.height);
    if (input.pixels == nullptr || input.pitch <= 0 ||
        input.width != static_cast<unsigned int>(destination.width) ||
        input.height != static_cast<unsigned int>(destination.height) ||
        input.gpuMem != NVCV_GPU || input.pixelFormat != NVCV_RGB10A2 ||
        input.componentType != NVCV_P32 || destination.format != AV_PIX_FMT_CUDA ||
        destination.hw_frames_ctx == nullptr || destination.hw_frames_ctx->data == nullptr ||
        destination.data[0] == nullptr || destination.data[1] == nullptr ||
        destination.linesize[0] <= 0 ||
        destination.linesize[1] <= 0 ||
        input.pitch < destination.width * 4) {
        throw std::runtime_error(
            "CUDA RGB10A2-to-YUV420 conversion has incompatible image buffers");
    }
    const auto *frames = reinterpret_cast<const AVHWFramesContext *>(
        destination.hw_frames_ctx->data);
    const int bytesPerSample = outputFormat == AV_PIX_FMT_P010LE ? 2 : 1;
    if (frames->sw_format != outputFormat ||
        destination.linesize[0] < destination.width * bytesPerSample ||
        destination.linesize[1] < destination.width * bytesPerSample) {
        throw std::runtime_error(
            "CUDA RGB10A2-to-YUV420 conversion has an incompatible output format");
    }

    ensureModule(frames->device_ref);
    CudaContextScope contextScope(context_);
    CUdeviceptr rgbPlane = reinterpret_cast<CUdeviceptr>(input.pixels);
    CUdeviceptr yPlane = reinterpret_cast<CUdeviceptr>(destination.data[0]);
    CUdeviceptr uvPlane = reinterpret_cast<CUdeviceptr>(destination.data[1]);
    int rgbPitch = input.pitch;
    int yPitch = destination.linesize[0];
    int uvPitch = destination.linesize[1];
    int width = destination.width;
    int height = destination.height;
    int format = outputFormat == AV_PIX_FMT_P010LE ? 1 : 0;
    int matrix = static_cast<int>(matrixFromColorspace(colorspace));
    int fullRange = fullRangeFromColorspace(colorspace);
    void *arguments[] = {
        &rgbPlane, &rgbPitch, &yPlane, &yPitch, &uvPlane, &uvPitch,
        &width, &height, &format, &matrix, &fullRange
    };
    checkCuda(
        cudaDriver().launchKernel(
            rgb10A2ToYuv420_,
            (static_cast<unsigned int>(width / 2) + 15U) / 16U,
            (static_cast<unsigned int>(height / 2) + 15U) / 16U,
            1,
            16,
            16,
            1,
            0,
            nullptr,
            arguments,
            nullptr),
        "Launch CUDA RGB10A2-to-YUV420 conversion");
}
