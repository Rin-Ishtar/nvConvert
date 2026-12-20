#pragma once

#include <optional>
#include <string>

class FrameEffect;

struct VideoEncodingOptions {
    std::string codecName;
    std::optional<double> cq;
    std::optional<double> crf;
    std::optional<int> qmin;
    std::optional<int> qmax;
    std::string preset;
    std::string tune;
    std::string x264Params;
    std::string x265Params;
    std::string videoFilter;
    bool machineProgress = false;
    bool copyMetadata = true;
    bool addProcessingMarker = true;
};

bool transcodeVideo(
    const std::string &inputPath,
    const std::string &outputPath,
    FrameEffect &effect,
    const VideoEncodingOptions &encodingOptions);

void printCodecBuildSupport();
