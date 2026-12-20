#include "EffectProcessor.h"

#ifdef NVCONVERT_ENABLE_NVIDIA_EFFECTS
#include "NvidiaVideoEffects.h"
#endif

#include <cmath>
#include <limits>
#include <stdexcept>

namespace {
    int roundUpToEven(double value) {
        if (!std::isfinite(value) || value <= 0.0 ||
            value > static_cast<double>(std::numeric_limits<int>::max() - 1)) {
            throw std::runtime_error("VSR output dimensions are out of range");
        }
        int rounded = static_cast<int>(std::floor(value + 0.5));
        return rounded + (rounded & 1);
    }
} // namespace

VideoDimensions calculateVsrOutputDimensions(
    int inputWidth, int inputHeight, float scale, int targetShortSide) {
    if (inputWidth <= 0 || inputHeight <= 0) {
        throw std::runtime_error("VSR input dimensions must be positive");
    }

    VideoDimensions output{};
    if (targetShortSide != 0) {
        if (targetShortSide < 0 || (targetShortSide & 1) != 0) {
            throw std::runtime_error("VSR target resolution is invalid");
        }
        if (inputWidth >= inputHeight) {
            output.height = targetShortSide;
            output.width = roundUpToEven(
                static_cast<double>(inputWidth) * output.height / inputHeight);
        } else {
            output.width = targetShortSide;
            output.height = roundUpToEven(
                static_cast<double>(inputHeight) * output.width / inputWidth);
        }
    } else {
        if (!std::isfinite(scale) || scale < 1.0F) {
            throw std::runtime_error("VSR scale must be finite and at least 1");
        }
        output.width = roundUpToEven(static_cast<double>(inputWidth) * scale);
        output.height = roundUpToEven(static_cast<double>(inputHeight) * scale);
    }

    if (output.width < inputWidth || output.height < inputHeight) {
        throw std::runtime_error(
            "VSR output dimensions must be greater than or equal to input dimensions");
    }
    return output;
}

std::unique_ptr<FrameEffect> createEffect(const EffectOptions &options) {
    if (options.name != "vsr" && options.name != "vfg" && options.name != "truehdr") {
        throw std::runtime_error("Unknown effect: " + options.name);
    }

#ifdef NVCONVERT_ENABLE_NVIDIA_EFFECTS
    return createNvidiaVideoEffect(options);
#else
    throw std::runtime_error(
        "NVIDIA effects are unavailable in this build; configure with -DNVCONVERT_ENABLE_NVIDIA_EFFECTS=ON.");
#endif
}
