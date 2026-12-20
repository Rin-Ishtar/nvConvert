#include <cuda_runtime.h>

#include <stdint.h>

namespace {
__device__ void getKrKb(int matrix, float &kr, float &kb) {
        if (matrix == 0) {
            kr = 0.299F;
            kb = 0.114F;
        } else if (matrix == 2) {
            kr = 0.2627F;
            kb = 0.0593F;
        } else {
            kr = 0.2126F;
            kb = 0.0722F;
        }
    }

__device__ float clampUnit(float value) {
        return fminf(1.0F, fmaxf(0.0F, value));
    }

__device__ void yuvToRgb(
        float y,
        float cb,
        float cr,
        int matrix,
        float &r,
        float &g,
        float &b) {
        float kr;
        float kb;
        getKrKb(matrix, kr, kb);
        r = y + 2.0F * (1.0F - kr) * cr;
        b = y + 2.0F * (1.0F - kb) * cb;
        g = (y - kr * r - kb * b) / (1.0F - kr - kb);
        r = clampUnit(r);
        g = clampUnit(g);
        b = clampUnit(b);
    }

__device__ uint32_t packRgb10A2(float r, float g, float b) {
        const uint32_t red = static_cast<uint32_t>(__float2int_rn(clampUnit(r) * 1023.0F));
        const uint32_t green = static_cast<uint32_t>(__float2int_rn(clampUnit(g) * 1023.0F));
        const uint32_t blue = static_cast<uint32_t>(__float2int_rn(clampUnit(b) * 1023.0F));
        return red | (green << 10) | (blue << 20) | (3U << 30);
    }

__device__ void rgbToYuv(
        float r,
        float g,
        float b,
        int matrix,
        float &y,
        float &cb,
        float &cr) {
        float kr;
        float kb;
        getKrKb(matrix, kr, kb);
        y = kr * r + (1.0F - kr - kb) * g + kb * b;
        cb = (b - y) / (2.0F * (1.0F - kb));
        cr = (r - y) / (2.0F * (1.0F - kr));
    }

__device__ uint16_t encodeP010Luma(float y, int fullRange) {
        const float code = fullRange ? y * 1023.0F : 64.0F + y * 876.0F;
        const int value = __float2int_rn(fminf(1023.0F, fmaxf(0.0F, code)));
        return static_cast<uint16_t>(value << 6);
    }

__device__ uint16_t encodeP010Chroma(float chroma, int fullRange) {
        const float code = fullRange
                               ? 512.0F + chroma * 1023.0F
                               : 512.0F + chroma * 896.0F;
        const int value = __float2int_rn(fminf(1023.0F, fmaxf(0.0F, code)));
        return static_cast<uint16_t>(value << 6);
    }

__device__ uint8_t encodeNv12Luma(float y, int fullRange) {
        const float code = fullRange ? y * 255.0F : 16.0F + y * 219.0F;
        return static_cast<uint8_t>(__float2int_rn(fminf(255.0F, fmaxf(0.0F, code))));
    }

__device__ uint8_t encodeNv12Chroma(float chroma, int fullRange) {
        const float code = fullRange
                               ? 128.0F + chroma * 255.0F
                               : 128.0F + chroma * 224.0F;
        return static_cast<uint8_t>(__float2int_rn(fminf(255.0F, fmaxf(0.0F, code))));
    }

__device__ void yuv420ToRgbPixel(
        const uint8_t *yPlane,
        const uint8_t *uvPlane,
        int yPitch,
        int uvPitch,
        int format,
        int matrix,
        int fullRange,
        int x,
        int y,
        float &r,
        float &g,
        float &b) {
        float yCode;
        float uCode;
        float vCode;
        const uint8_t *yRow = yPlane + y * yPitch;
        const uint8_t *uvRow = uvPlane + (y / 2) * uvPitch;
        if (format == 0) {
            yCode = yRow[x];
            uCode = uvRow[(x / 2) * 2];
            vCode = uvRow[(x / 2) * 2 + 1];
            yCode = fullRange ? yCode / 255.0F : (yCode - 16.0F) / 219.0F;
            uCode = fullRange
                        ? (uCode - 128.0F) / 255.0F
                        : (uCode - 128.0F) / 224.0F;
            vCode = fullRange
                        ? (vCode - 128.0F) / 255.0F
                        : (vCode - 128.0F) / 224.0F;
        } else {
            const uint16_t *yWords = reinterpret_cast<const uint16_t *>(yRow);
            const uint16_t *uvWords = reinterpret_cast<const uint16_t *>(uvRow);
            yCode = yWords[x] >> 6;
            uCode = uvWords[(x / 2) * 2] >> 6;
            vCode = uvWords[(x / 2) * 2 + 1] >> 6;
            yCode = fullRange ? yCode / 1023.0F : (yCode - 64.0F) / 876.0F;
            uCode = fullRange
                        ? (uCode - 512.0F) / 1023.0F
                        : (uCode - 512.0F) / 896.0F;
            vCode = fullRange
                        ? (vCode - 512.0F) / 1023.0F
                        : (vCode - 512.0F) / 896.0F;
        }

        yuvToRgb(yCode, uCode, vCode, matrix, r, g, b);
    }

__device__ void yuv420ToRgb10A2Pixel(
        const uint8_t *yPlane,
        const uint8_t *uvPlane,
        int yPitch,
        int uvPitch,
        uint8_t *rgbPlane,
        int rgbPitch,
        int format,
        int matrix,
        int fullRange,
        int x,
        int y) {
        float r;
        float g;
        float b;
        yuv420ToRgbPixel(
            yPlane, uvPlane, yPitch, uvPitch, format, matrix, fullRange, x, y, r, g, b);
        uint32_t *outputRow = reinterpret_cast<uint32_t *>(rgbPlane + y * rgbPitch);
        outputRow[x] = packRgb10A2(r, g, b);
    }

__device__ void yuv420ToRgba8Pixel(
        const uint8_t *yPlane,
        const uint8_t *uvPlane,
        int yPitch,
        int uvPitch,
        uint8_t *rgbaPlane,
        int rgbaPitch,
        int matrix,
        int fullRange,
        int x,
        int y) {
        float r;
        float g;
        float b;
        yuv420ToRgbPixel(
            yPlane, uvPlane, yPitch, uvPitch, 0, matrix, fullRange, x, y, r, g, b);
        uint8_t *output = rgbaPlane + y * rgbaPitch + x * 4;
        output[0] = static_cast<uint8_t>(__float2int_rn(r * 255.0F));
        output[1] = static_cast<uint8_t>(__float2int_rn(g * 255.0F));
        output[2] = static_cast<uint8_t>(__float2int_rn(b * 255.0F));
        output[3] = 255U;
    }

__device__ void rgb10A2ToYuv420Block(
        const uint8_t *rgbPlane,
        int rgbPitch,
        uint8_t *yPlane,
        int yPitch,
        uint8_t *uvPlane,
        int uvPitch,
        int outputFormat,
        int matrix,
        int fullRange,
        int chromaX,
        int chromaY) {
        const int x = chromaX * 2;
        const int y = chromaY * 2;

        float cbSum = 0.0F;
        float crSum = 0.0F;
#pragma unroll
        for (int dy = 0; dy < 2; ++dy) {
            const uint32_t *rgbRow =
                    reinterpret_cast<const uint32_t *>(rgbPlane + (y + dy) * rgbPitch);
#pragma unroll
            for (int dx = 0; dx < 2; ++dx) {
                const uint32_t pixel = rgbRow[x + dx];
                const float r = (pixel & 1023U) / 1023.0F;
                const float g = ((pixel >> 10) & 1023U) / 1023.0F;
                const float b = ((pixel >> 20) & 1023U) / 1023.0F;
                float luma;
                float cb;
                float cr;
                rgbToYuv(r, g, b, matrix, luma, cb, cr);
                cbSum += cb;
                crSum += cr;
                if (outputFormat == 1) {
                    uint16_t *outputRow =
                            reinterpret_cast<uint16_t *>(yPlane + (y + dy) * yPitch);
                    outputRow[x + dx] = encodeP010Luma(luma, fullRange);
                } else {
                    yPlane[(y + dy) * yPitch + x + dx] =
                            encodeNv12Luma(luma, fullRange);
                }
            }
        }

        if (outputFormat == 1) {
            uint16_t *outputRow = reinterpret_cast<uint16_t *>(uvPlane + chromaY * uvPitch);
            outputRow[chromaX * 2] = encodeP010Chroma(cbSum * 0.25F, fullRange);
            outputRow[chromaX * 2 + 1] = encodeP010Chroma(crSum * 0.25F, fullRange);
        } else {
            uint8_t *outputRow = uvPlane + chromaY * uvPitch;
            outputRow[chromaX * 2] = encodeNv12Chroma(cbSum * 0.25F, fullRange);
            outputRow[chromaX * 2 + 1] = encodeNv12Chroma(crSum * 0.25F, fullRange);
        }
    }
} // namespace

extern "C" __global__ void nvconvert_yuv420_to_rgb10a2(
    const uint8_t *yPlane,
    const uint8_t *uvPlane,
    int yPitch,
    int uvPitch,
    uint8_t *rgbPlane,
    int rgbPitch,
    int width,
    int height,
    int format,
    int matrix,
    int fullRange) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < width && y < height) {
        yuv420ToRgb10A2Pixel(
            yPlane, uvPlane, yPitch, uvPitch, rgbPlane, rgbPitch,
            format, matrix, fullRange, x, y);
    }
}

extern "C" __global__ void nvconvert_yuv420_to_rgba8(
    const uint8_t *yPlane,
    const uint8_t *uvPlane,
    int yPitch,
    int uvPitch,
    uint8_t *rgbaPlane,
    int rgbaPitch,
    int width,
    int height,
    int matrix,
    int fullRange) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < width && y < height) {
        yuv420ToRgba8Pixel(
            yPlane, uvPlane, yPitch, uvPitch, rgbaPlane, rgbaPitch,
            matrix, fullRange, x, y);
    }
}

extern "C" __global__ void nvconvert_rgb10a2_to_yuv420(
    const uint8_t *rgbPlane,
    int rgbPitch,
    uint8_t *yPlane,
    int yPitch,
    uint8_t *uvPlane,
    int uvPitch,
    int width,
    int height,
    int outputFormat,
    int matrix,
    int fullRange) {
    const int chromaX = blockIdx.x * blockDim.x + threadIdx.x;
    const int chromaY = blockIdx.y * blockDim.y + threadIdx.y;
    if (chromaX < width / 2 && chromaY < height / 2) {
        rgb10A2ToYuv420Block(
            rgbPlane, rgbPitch, yPlane, yPitch, uvPlane, uvPitch, outputFormat,
            matrix, fullRange, chromaX, chromaY);
    }
}
