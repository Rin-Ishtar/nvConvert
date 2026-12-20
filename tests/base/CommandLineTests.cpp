#include "base/CommandLine.h"

#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
    CommandLineArguments parse(std::vector<std::string> arguments) {
        std::vector<char *> rawArguments;
        rawArguments.reserve(arguments.size());
        for (std::string &argument: arguments) {
            rawArguments.push_back(argument.data());
        }
        return parseCommandLine(
            static_cast<int>(rawArguments.size()), rawArguments.data());
    }

    void require(bool condition, const char *message) {
        if (!condition) {
            throw std::runtime_error(message);
        }
    }

    void testSingleEffect() {
        const CommandLineArguments arguments = parse(
            {
                "nvConvert", "input.mp4", "output.mp4", "--vsr", "-scale", "1"
            });
        require(arguments.effects.size() == 1, "Single effect was not stored in the effect list");
        require(arguments.effects[0].name == "vsr", "Single effect name was not parsed");
        require(arguments.effects[0].scale == 1.0F, "Single-effect option was not parsed");
    }

    void testEffectOptionAliases() {
        const CommandLineArguments arguments = parse(
            {
                "nvConvert", "input.mp4", "output.mp4",
                "--vsr", "-s", "1", "-q", "8", "-st", "0.5",
                "--vfg", "-m", "3", "-md", "high", "-ns",
                "--hdr", "-c", "120", "-s", "110", "-mg", "60", "-l", "900", "-do"
            });
        require(arguments.effects.size() == 3, "Effect aliases changed the effect count");
        require(arguments.effects[0].scale == 1.0F, "VSR scale alias failed");
        require(arguments.effects[0].quality == 8, "VSR quality alias failed");
        require(arguments.effects[0].strength == 0.5F, "VSR strength alias failed");
        require(arguments.effects[1].multiplier == 3, "VFG multiplier alias failed");
        require(arguments.effects[1].vfgMode == 2, "VFG mode alias failed");
        require(!arguments.effects[1].automaticShotChangeDetection, "VFG flag alias failed");
        require(arguments.effects[2].contrast == 120, "HDR contrast alias failed");
        require(arguments.effects[2].saturation == 110, "HDR saturation alias failed");
        require(arguments.effects[2].middleGray == 60, "HDR middle-gray alias failed");
        require(arguments.effects[2].luminance == 900, "HDR luminance alias failed");
        require(arguments.effects[2].debandingOff, "HDR flag alias failed");
    }

    void testVsrResolutionOptions() {
        const CommandLineArguments arguments = parse(
            {
                "nvConvert", "input.mp4", "output.mp4", "--vsr", "-scale", "4K"
            });
        require(
            arguments.effects[0].targetShortSide == 2160,
            "4K scale preset was not parsed");

        const CommandLineArguments portrait = parse(
            {
                "nvConvert", "input.mp4", "output.mp4", "--vsr", "-scale", "1080p"
            });
        require(
            portrait.effects[0].targetShortSide == 1080,
            "1080p scale preset was not parsed");

        const CommandLineArguments resolution1440 = parse(
            {
                "nvConvert", "input.mp4", "output.mp4", "--vsr", "-scale", "1440p"
            });
        require(
            resolution1440.effects[0].targetShortSide == 1440,
            "1440p scale preset was not parsed");

        const CommandLineArguments resolution8k = parse(
            {
                "nvConvert", "input.mp4", "output.mp4", "--vsr", "-scale", "8k"
            });
        require(
            resolution8k.effects[0].targetShortSide == 4320,
            "8K scale preset was not parsed");

        bool rejectedDenoisePreset = false;
        try {
            parse(
                {
                    "nvConvert", "input.mp4", "output.mp4",
                    "--vsr", "-scale", "1080p", "-quality", "8"
                });
        } catch (const std::runtime_error &) {
            rejectedDenoisePreset = true;
        }
        require(
            rejectedDenoisePreset,
            "VSR denoise mode accepted a resolution preset");
    }

    void testVsrOutputDimensions() {
        const VideoDimensions landscape =
                calculateVsrOutputDimensions(1280, 720, 2.0F, 1080);
        require(
            landscape.width == 1920 && landscape.height == 1080,
            "Landscape 1080p dimensions are incorrect");

        const VideoDimensions portrait =
                calculateVsrOutputDimensions(720, 1280, 2.0F, 1080);
        require(
            portrait.width == 1080 && portrait.height == 1920,
            "Portrait 1080p dimensions are incorrect");

        const VideoDimensions portrait4k =
                calculateVsrOutputDimensions(1080, 1920, 2.0F, 2160);
        require(
            portrait4k.width == 2160 && portrait4k.height == 3840,
            "Portrait 4K dimensions are incorrect");

        bool rejectedDownscale = false;
        try {
            calculateVsrOutputDimensions(3840, 2160, 2.0F, 1080);
        } catch (const std::runtime_error &) {
            rejectedDownscale = true;
        }
        require(rejectedDownscale, "A target smaller than input dimensions was accepted");
    }

    void testLegacySyntaxIsRejected() {
        bool rejected = false;
        try {
            parse({"nvConvert", "input.mp4", "output.mp4", "--effect", "vsr"});
        } catch (const std::runtime_error &) {
            rejected = true;
        }
        require(rejected, "Legacy --effect syntax was accepted");
    }

    void testOrderedEffectChain() {
        const CommandLineArguments arguments = parse(
            {
                "nvConvert", "input.mp4", "output.mp4",
                "--vsr", "-scale", "2",
                "--vfg", "-multi", "3",
                "--hdr", "-lum", "800",
                "--codec", "libx265", "--crf", "21",
                "--x265-params", "aq-mode=2:deblock=1,1"
            });
        require(arguments.effects.size() == 3, "Effect chain length is incorrect");
        require(arguments.effects[0].name == "vsr", "CLI effect order was not preserved");
        require(arguments.effects[1].name == "vfg", "CLI effect order was not preserved");
        require(arguments.effects[2].name == "truehdr", "CLI effect order was not preserved");
        std::vector<EffectOptions> orderedEffects = arguments.effects;
        sortEffectsByPriority(orderedEffects);
        require(orderedEffects[0].name == "truehdr", "HDR was not prioritized");
        require(orderedEffects[0].luminance == 800, "HDR option was not preserved");
        require(orderedEffects[1].name == "vsr", "VSR did not follow HDR");
        require(orderedEffects[1].scale == 2.0F, "VSR scale was not preserved");
        require(orderedEffects[2].name == "vfg", "VFG did not follow VSR");
        require(orderedEffects[2].multiplier == 3, "VFG option was not preserved");
        require(arguments.encoding.codecName == "libx265", "Global codec option was not parsed");
        require(arguments.encoding.crf == 21.0, "Global CRF option was not parsed");
        require(
            arguments.encoding.x265Params == "aq-mode=2:deblock=1,1",
            "x265 parameters were not preserved");
    }

    void testEmptyCodecParametersAreRejected() {
        for (const char *option: {"--x264-params", "--x265-params"}) {
            bool rejected = false;
            try {
                parse({"nvConvert", "input.mp4", "output.mp4", "--vsr", option, ""});
            } catch (const std::runtime_error &) {
                rejected = true;
            }
            require(rejected, "Empty codec-specific parameters were accepted");
        }
    }

    void testCodecsListingOption() {
        const CommandLineArguments codecs = parse({"nvConvert", "--codecs"});
        require(codecs.showCodecs, "--codecs was not parsed");

        const CommandLineArguments prioritized =
                parse({"nvConvert", "--codecs", "--codec"});
        require(
            prioritized.showCodecs && prioritized.encoding.codecName.empty(),
            "Codec listing did not ignore other arguments");
    }

    void testVersionOption() {
        const CommandLineArguments version = parse({"nvConvert", "--version"});
        require(version.showVersion, "--version was not parsed");
    }

    void testMetadataOption() {
        const CommandLineArguments defaults =
                parse({"nvConvert", "input.mp4", "output.mp4", "--vsr"});
        require(defaults.encoding.copyMetadata, "Metadata copying is not enabled by default");

        const CommandLineArguments disabled =
                parse({"nvConvert", "input.mp4", "output.mp4", "--vsr", "--no-metadata"});
        require(!disabled.encoding.copyMetadata, "--no-metadata was not applied");
        require(
            disabled.encoding.addProcessingMarker,
            "--no-metadata unexpectedly disabled the processing marker");

        const CommandLineArguments noMarker =
                parse({"nvConvert", "input.mp4", "output.mp4", "--vsr", "--no-marker"});
        require(
            noMarker.encoding.copyMetadata,
            "--no-marker unexpectedly disabled metadata copying");
        require(
            !noMarker.encoding.addProcessingMarker,
            "--no-marker was not applied");
    }

    void testX264ParametersArePreserved() {
        const CommandLineArguments arguments = parse(
            {
                "nvConvert", "input.mp4", "output.mp4", "--vsr",
                "--codec", "libx264", "--x264-params", "aq-mode=2:deblock=1,1"
            });
        require(
            arguments.encoding.x264Params == "aq-mode=2:deblock=1,1",
            "x264 parameters were not preserved");
    }

    void testEffectPriorityWithoutHdr() {
        const CommandLineArguments arguments = parse(
            {
                "nvConvert", "input.mp4", "output.mp4",
                "--vfg", "-multi", "3",
                "--vsr", "-scale", "1"
            });
        require(arguments.effects.size() == 2, "Effect chain length is incorrect");
        std::vector<EffectOptions> orderedEffects = arguments.effects;
        sortEffectsByPriority(orderedEffects);
        require(orderedEffects[0].name == "vsr", "VSR should run before VFG without HDR");
        require(orderedEffects[1].name == "vfg", "VFG should run after VSR without HDR");
    }

    void testUnsupportedSubOptionWarnsAndContinues() {
        std::ostringstream warning;
        std::streambuf *previous = std::cerr.rdbuf(warning.rdbuf());
        CommandLineArguments arguments;
        try {
            arguments = parse(
                {
                    "nvConvert", "input.mp4", "output.mp4", "--vsr", "-multi", "4"
                });
        } catch (...) {
            std::cerr.rdbuf(previous);
            throw;
        }
        std::cerr.rdbuf(previous);

        require(arguments.effects[0].name == "vsr", "Unsupported sub-option stopped parsing");
        require(arguments.effects[0].multiplier == 2, "Unsupported sub-option changed VSR options");
        require(
            warning.str().find("ignoring unsupported effect option -multi") != std::string::npos,
            "Unsupported sub-option did not emit a warning");
    }

    void testDashPrefixedPaths() {
        const CommandLineArguments arguments = parse(
            {
                "nvConvert", "--vsr", "-scale", "2", "--", "-input.mp4", "-output.mp4"
            });
        require(arguments.input == "-input.mp4", "Dash-prefixed input path was not preserved");
        require(arguments.output == "-output.mp4", "Dash-prefixed output path was not preserved");
    }

    void testPathsWithSpacesAndUnicode() {
        const std::string input = std::string("input ") + "\xE8\xA7\x86\xE9\xA2\x91" + " clip.mp4";
        const std::string output =
                std::string("output ") + "\xE8\xA7\x86\xE9\xA2\x91" + " clip.mp4";
        const CommandLineArguments arguments = parse(
            {
                "nvConvert", input, output, "--vsr", "--vf", "eq=contrast=1.1"
            });
        require(arguments.input == input, "Unicode input path with spaces was not preserved");
        require(arguments.output == output, "Unicode output path with spaces was not preserved");
        require(
            arguments.encoding.videoFilter == "eq=contrast=1.1",
            "Video filter graph was not parsed");
    }

    void testEmptyVideoFilterIsRejected() {
        bool rejected = false;
        try {
            parse({"nvConvert", "input.mp4", "output.mp4", "--vsr", "--vf", ""});
        } catch (const std::runtime_error &) {
            rejected = true;
        }
        require(rejected, "Empty video filter graph was accepted");
    }
} // namespace

int main() {
    try {
        testSingleEffect();
        testEffectOptionAliases();
        testVsrResolutionOptions();
        testVsrOutputDimensions();
        testLegacySyntaxIsRejected();
        testOrderedEffectChain();
        testEmptyCodecParametersAreRejected();
        testCodecsListingOption();
        testVersionOption();
        testMetadataOption();
        testX264ParametersArePreserved();
        testEffectPriorityWithoutHdr();
        testUnsupportedSubOptionWarnsAndContinues();
        testDashPrefixedPaths();
        testPathsWithSpacesAndUnicode();
        testEmptyVideoFilterIsRejected();
    } catch (const std::exception &error) {
        std::cerr << "CommandLineTests: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
