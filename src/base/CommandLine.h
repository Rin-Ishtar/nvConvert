#pragma once

#include "../EffectProcessor.h"
#include "../VideoTranscoder.h"

#include <string>
#include <vector>

struct CommandLineArguments {
    std::string input;
    std::string output;
    std::vector<EffectOptions> effects;
    VideoEncodingOptions encoding;
    bool showCodecs = false;
    bool showVersion = false;
};

CommandLineArguments parseCommandLine(int argc, char **argv);
