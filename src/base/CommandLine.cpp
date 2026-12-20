#include "CommandLine.h"

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace {
    void printUsage() {
        std::cout
                << "Usage: nvConvert <input> <output> (--vsr|--vfg|--hdr) [options]\n"
                << "  Unsupported effect sub-options are ignored with a warning\n"
                << "\n"
                << "Arguments:\n"
                << "  <input>                     Input video file\n"
                << "  <output>                    Output video file\n"
                << "\n"
                << "Effect selection:\n"
                << "  --vsr | --vfg | --hdr       Effects run in HDR, VSR, VFG priority order\n"
                << "\n"
                << "VSR (Video Super Resolution):\n"
                << "  -scale, -s <1|1.5|2|3|4|1080p|1440p|4k|8k>  Output scale/resolution\n"
                << "  -quality, -q <0-4|8-19|21|23>  Quality mode (default: 2)\n"
                << "  -strength, -st <0.0-1.0>    Effect strength (default: 1)\n"
                << "\n"
                << "VFG (Video Frame Generation):\n"
                << "  -multi, -m <2-8>            Frame-rate multiplier (default: 2)\n"
                << "  -mode, -md <name>           Processing mode (default: medium)\n"
                << "  -no-shot, -ns               Disable automatic shot detection\n"
                << "\n"
                << "HDR (TrueHDR):\n"
                << "  -contrast, -c <0-200>       Contrast (default: 100)\n"
                << "  -saturation, -s <0-200>     Saturation (default: 100)\n"
                << "  -middle-gray, -mg <10-100>  Middle-gray value (default: 50)\n"
                << "  -lum, -l <400-2000>         Target peak luminance (default: 650)\n"
                << "  --debanding-off, -do        Skip debanding\n"
                << "\n"
                << "Encoding:\n"
                << "  --codec <encoder>           Override encoder; auto prefers NVENC, software encoders use CPU\n"
                << "  --cq <value>                Encoder constant-quality parameter\n"
                << "  --crf <value>               CRF for libx264/libx265 (0-51)\n"
                << "  --qmin <value>              Encoder minimum quantizer\n"
                << "  --qmax <value>              Encoder maximum quantizer\n"
                << "  --preset <name>             Encoder preset (passed to FFmpeg)\n"
                << "  --tune <name>               Encoder tune (passed to FFmpeg)\n"
                << "  --x264-params <options>     FFmpeg libx264 parameters\n"
                << "  --x265-params <options>     FFmpeg libx265 parameters\n"
                << "  --vf <filtergraph>          CPU FFmpeg filter graph; must preserve frame dimensions\n"
                << "  --no-metadata               Do not copy input metadata\n"
                << "  --no-marker                 Do not add the nvConvert processing marker\n"
                << "\n"
                << "Other:\n"
                << "  --progress                  Emit FFmpeg-style key=value progress to stdout\n"
                << "  --version                   Show program version\n"
                << "  --codecs                    Show compiled FFmpeg encoders used by nvConvert\n"
                << "  --help, -h                  Show this help\n";
    }

    unsigned int parseUnsigned(const std::string &value, const std::string &option) {
        if (value.empty() || value.front() == '-') {
            throw std::runtime_error("Invalid value for " + option + ": " + value);
        }
        errno = 0;
        char *end = nullptr;
        const unsigned long parsed = std::strtoul(value.c_str(), &end, 10);
        if (errno == ERANGE || end == value.c_str() || *end != '\0' ||
            parsed > std::numeric_limits<unsigned int>::max()) {
            throw std::runtime_error("Invalid value for " + option + ": " + value);
        }
        return static_cast<unsigned int>(parsed);
    }

    int parseInteger(const std::string &value, const std::string &option) {
        if (value.empty()) {
            throw std::runtime_error("Invalid value for " + option + ": " + value);
        }
        errno = 0;
        char *end = nullptr;
        const long parsed = std::strtol(value.c_str(), &end, 10);
        if (errno == ERANGE || end == value.c_str() || *end != '\0' ||
            parsed < std::numeric_limits<int>::min() ||
            parsed > std::numeric_limits<int>::max()) {
            throw std::runtime_error("Invalid value for " + option + ": " + value);
        }
        return static_cast<int>(parsed);
    }

    bool isGlobalOption(const std::string &option) {
        return option == "--progress" || option == "--codec" || option == "--cq" ||
               option == "--crf" || option == "--qmin" || option == "--qmax" ||
               option == "--preset" || option == "--tune" ||
               option == "--x264-params" || option == "--x265-params" || option == "--vf" ||
               option == "--no-metadata" || option == "--no-marker";
    }

    bool isGlobalFlag(const std::string &option) {
        return option == "--progress" || option == "--no-metadata" ||
               option == "--no-marker";
    }

    bool supportsEffectOption(const std::string &effect, const std::string &option) {
        if (effect == "vsr") {
            return option == "-scale" || option == "-s" ||
                   option == "-quality" || option == "-q" ||
                   option == "-strength" || option == "-st";
        }
        if (effect == "vfg") {
            return option == "-multi" || option == "-m" ||
                   option == "-mode" || option == "-md" ||
                   option == "-no-shot" || option == "-ns";
        }
        return effect == "truehdr" &&
               (option == "-contrast" || option == "-c" ||
                option == "-saturation" || option == "-s" ||
                option == "-middle-gray" || option == "-mg" ||
                option == "-lum" || option == "-l" ||
                option == "--debanding-off" || option == "-do");
    }

    bool isEffectFlag(const std::string &option) {
        return option == "-no-shot" || option == "-ns" ||
               option == "--debanding-off" || option == "-do";
    }

    void parseGlobalOption(
        VideoEncodingOptions &encoding,
        const std::string &option,
        const std::string &value) {
        if (option == "--codec") {
            if (value.empty()) {
                throw std::runtime_error("--codec must not be empty");
            }
            encoding.codecName = value;
        } else if (option == "--cq") {
            char *end = nullptr;
            const double cq = std::strtod(value.c_str(), &end);
            if (end == value.c_str() || *end != '\0' || !std::isfinite(cq) || cq < 0.0) {
                throw std::runtime_error("--cq must be a finite non-negative number");
            }
            encoding.cq = cq;
        } else if (option == "--crf") {
            char *end = nullptr;
            const double crf = std::strtod(value.c_str(), &end);
            if (end == value.c_str() || *end != '\0' || !std::isfinite(crf) ||
                crf < 0.0 || crf > 51.0) {
                throw std::runtime_error("--crf must be between 0 and 51");
            }
            encoding.crf = crf;
        } else if (option == "--qmin" || option == "--qmax") {
            const int parsed = parseInteger(value, option);
            if (option == "--qmin") {
                encoding.qmin = parsed;
            } else {
                encoding.qmax = parsed;
            }
        } else if (option == "--preset") {
            encoding.preset = value;
        } else if (option == "--tune") {
            encoding.tune = value;
        } else if (option == "--x264-params") {
            if (value.empty()) {
                throw std::runtime_error("--x264-params must not be empty");
            }
            encoding.x264Params = value;
        } else if (option == "--x265-params") {
            if (value.empty()) {
                throw std::runtime_error("--x265-params must not be empty");
            }
            encoding.x265Params = value;
        } else if (option == "--vf") {
            if (value.empty()) {
                throw std::runtime_error("--vf must not be empty");
            }
            encoding.videoFilter = value;
        }
    }

    void parseEffectOption(EffectOptions &effect, const std::string &option, const std::string &value) {
        if (option == "-scale" || (effect.name == "vsr" && option == "-s")) {
            if (value == "1080p") {
                effect.targetShortSide = 1080;
            } else if (value == "1440p") {
                effect.targetShortSide = 1440;
            } else if (value == "4k" || value == "4K") {
                effect.targetShortSide = 2160;
            } else if (value == "8k" || value == "8K") {
                effect.targetShortSide = 4320;
            } else {
                char *end = nullptr;
                effect.scale = std::strtof(value.c_str(), &end);
                if (end == value.c_str() || *end != '\0' || !std::isfinite(effect.scale)) {
                    throw std::runtime_error("Invalid value for -scale: " + value);
                }
                effect.targetShortSide = 0;
            }
        } else if (option == "-strength" || option == "-st") {
            char *end = nullptr;
            effect.strength = std::strtof(value.c_str(), &end);
            if (end == value.c_str() || *end != '\0' ||
                !std::isfinite(effect.strength) ||
                effect.strength < 0.0F || effect.strength > 1.0F) {
                throw std::runtime_error("-strength must be between 0.0 and 1.0");
            }
        } else if (option == "-quality" || option == "-q") {
            effect.quality = parseUnsigned(value, option);
            const bool validQuality = effect.quality <= 4 ||
                                      (effect.quality >= 8 && effect.quality <= 19) ||
                                      effect.quality == 21 || effect.quality == 23;
            if (!validQuality) {
                throw std::runtime_error("-quality must be one of 0-4, 8-19, 21 or 23");
            }
        } else if (option == "-multi" || option == "-m") {
            effect.multiplier = parseUnsigned(value, option);
            if (effect.multiplier < 2 || effect.multiplier > 8) {
                throw std::runtime_error("-multi must be between 2 and 8");
            }
        } else if (option == "-mode" || option == "-md") {
            if (value == "low") {
                effect.vfgMode = 0;
            } else if (value == "medium") {
                effect.vfgMode = 1;
            } else if (value == "high") {
                effect.vfgMode = 2;
            } else {
                throw std::runtime_error("-mode must be low, medium or high");
            }
        } else if (option == "-no-shot" || option == "-ns") {
            effect.automaticShotChangeDetection = false;
        } else if (option == "-contrast" || option == "-c") {
            effect.contrast = parseUnsigned(value, option);
            if (effect.contrast > 200) {
                throw std::runtime_error("-contrast must be between 0 and 200");
            }
        } else if (option == "-saturation" || (effect.name == "truehdr" && option == "-s")) {
            effect.saturation = parseUnsigned(value, option);
            if (effect.saturation > 200) {
                throw std::runtime_error("-saturation must be between 0 and 200");
            }
        } else if (option == "-middle-gray" || option == "-mg") {
            effect.middleGray = parseUnsigned(value, option);
            if (effect.middleGray < 10 || effect.middleGray > 100) {
                throw std::runtime_error("-middle-gray must be between 10 and 100");
            }
        } else if (option == "-lum" || option == "-l") {
            effect.luminance = parseUnsigned(value, option);
            if (effect.luminance < 400 || effect.luminance > 2000) {
                throw std::runtime_error("-lum must be between 400 and 2000");
            }
        } else if (option == "--debanding-off" || option == "-do") {
            effect.debandingOff = true;
        }
    }

    CommandLineArguments parseArguments(int argc, char **argv) {
        CommandLineArguments result;
        for (int i = 1; i < argc; ++i) {
            const std::string option = argv[i];
            if (option == "--") {
                break;
            }
            result.showVersion = result.showVersion || option == "--version";
            result.showCodecs = result.showCodecs || option == "--codecs";
        }
        if (result.showVersion || result.showCodecs) {
            return result;
        }

        std::vector<EffectOptions> effects;
        std::vector<std::string> paths;
        std::optional<std::size_t> currentEffect;
        bool positionalOnly = false;

        for (int i = 1; i < argc; ++i) {
            const std::string option = argv[i];
            if (option == "--") {
                positionalOnly = true;
                continue;
            }
            if (positionalOnly || option.empty() || option.front() != '-') {
                paths.push_back(option);
                continue;
            }
            if (option == "--help" || option == "-h") {
                printUsage();
                std::exit(EXIT_SUCCESS);
            }
            if (option == "--vsr" || option == "--vfg" || option == "--hdr") {
                EffectOptions effect;
                effect.name = option == "--hdr" ? "truehdr" : option.substr(2);
                effects.push_back(effect);
                currentEffect = effects.size() - 1;
                continue;
            }
            if (isGlobalOption(option)) {
                if (isGlobalFlag(option)) {
                    if (option == "--progress") {
                        result.encoding.machineProgress = true;
                    } else if (option == "--no-metadata") {
                        result.encoding.copyMetadata = false;
                    } else {
                        result.encoding.addProcessingMarker = false;
                    }
                    continue;
                }
                if (i + 1 >= argc) {
                    throw std::runtime_error("Missing value for " + option);
                }
                parseGlobalOption(result.encoding, option, argv[++i]);
                continue;
            }
            if (!currentEffect) {
                throw std::runtime_error("Unknown option: " + option);
            }
            EffectOptions &effect = effects[*currentEffect];
            if (!supportsEffectOption(effect.name, option)) {
                std::cerr << "nvConvert: warning: ignoring unsupported effect option "
                        << option << " for --"
                        << (effect.name == "truehdr" ? "hdr" : effect.name) << '\n';
                if (i + 1 < argc && argv[i + 1][0] != '-') {
                    ++i;
                }
                continue;
            }
            if (isEffectFlag(option)) {
                parseEffectOption(effect, option, {});
                continue;
            }
            if (i + 1 >= argc) {
                throw std::runtime_error("Missing value for " + option);
            }
            parseEffectOption(effect, option, argv[++i]);
        }

        if (paths.size() != 2 || paths[0].empty() || paths[1].empty()) {
            throw std::runtime_error("Expected exactly two positional paths: <input> <output>");
        }
        if (effects.empty()) {
            throw std::runtime_error("At least one effect must be specified");
        }
        if (result.encoding.qmin && result.encoding.qmax &&
            *result.encoding.qmin > *result.encoding.qmax) {
            throw std::runtime_error("--qmin must not be greater than --qmax");
        }
        if (result.encoding.cq && result.encoding.crf) {
            throw std::runtime_error("--cq and --crf cannot be used together");
        }

        std::error_code inputError;
        std::error_code outputError;
        const auto canonicalInput =
                std::filesystem::weakly_canonical(std::filesystem::u8path(paths[0]), inputError);
        const auto canonicalOutput =
                std::filesystem::weakly_canonical(std::filesystem::u8path(paths[1]), outputError);
        if (!inputError && !outputError && canonicalInput == canonicalOutput) {
            throw std::runtime_error("Input and output paths must be different");
        }
        for (EffectOptions &effect: effects) {
            if (effect.targetShortSide == 0) {
                if (effect.scale != 1.0F &&
                    effect.scale != 1.5F && effect.scale != 2.0F &&
                    effect.scale != 3.0F && effect.scale != 4.0F) {
                    throw std::runtime_error(
                        "-scale must be one of 1, 1.5, 2, 3, 4, "
                        "1080p, 1440p, 4k or 8k");
                }
            }
            if (effect.name == "vsr" && effect.quality >= 8 &&
                effect.quality <= 15 &&
                (effect.targetShortSide != 0 || effect.scale != 1.0F)) {
                throw std::runtime_error(
                    "VSR denoise and deblur quality modes 8-15 require -scale 1");
            }
        }

        result.input = paths[0];
        result.output = paths[1];
        result.effects = std::move(effects);
        return result;
    }
} // namespace

CommandLineArguments parseCommandLine(int argc, char **argv) {
    return parseArguments(argc, argv);
}
