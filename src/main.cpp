#include "base/CommandLine.h"

#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

namespace {
    std::string wideToUtf8(const wchar_t *value) {
        const int required = WideCharToMultiByte(
            CP_UTF8, WC_ERR_INVALID_CHARS, value, -1, nullptr, 0, nullptr, nullptr);
        if (required == 0) {
            throw std::runtime_error("Could not convert a Windows command-line argument to UTF-8");
        }

        std::string result(static_cast<std::size_t>(required), '\0');
        const int written = WideCharToMultiByte(
            CP_UTF8, WC_ERR_INVALID_CHARS, value, -1, result.data(), required, nullptr, nullptr);
        if (written == 0) {
            throw std::runtime_error("Could not convert a Windows command-line argument to UTF-8");
        }
        result.resize(static_cast<std::size_t>(written - 1));
        return result;
    }
} // namespace
#endif

namespace {
    int run(int argc, char **argv) {
        if (sizeof(void *) != 8) {
            std::cerr << "nvConvert requires a 64-bit build.\n";
            return EXIT_FAILURE;
        }

        try {
            const CommandLineArguments args = parseCommandLine(argc, argv);
            if (args.showVersion) {
                std::cout << "nvConvert " << NVCONVERT_VERSION << '\n';
                return EXIT_SUCCESS;
            }
            if (args.showCodecs) {
                printCodecBuildSupport();
                return EXIT_SUCCESS;
            }
#ifdef _WIN32
            const char *vfxPath = std::getenv("NV_VIDEO_EFFECTS_PATH");
            if (vfxPath == nullptr || *vfxPath == '\0') {
                _putenv_s("NV_VIDEO_EFFECTS_PATH", "USE_APP_PATH");
            }
#endif
            std::unique_ptr<FrameEffect> effect = createEffectPipeline(args.effects);
            const bool interrupted =
                    transcodeVideo(args.input, args.output, *effect, args.encoding);
            return interrupted ? 130 : EXIT_SUCCESS;
        } catch (const std::exception &error) {
            std::cerr << "nvConvert: " << error.what() << '\n';
            return EXIT_FAILURE;
        }
    }
} // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t **argv) {
    try {
        std::vector<std::string> utf8Arguments;
        utf8Arguments.reserve(static_cast<std::size_t>(argc));
        for (int i = 0; i < argc; ++i) {
            utf8Arguments.push_back(wideToUtf8(argv[i]));
        }

        std::vector<char *> arguments;
        arguments.reserve(utf8Arguments.size());
        for (std::string &argument: utf8Arguments) {
            arguments.push_back(argument.data());
        }
        return run(argc, arguments.data());
    } catch (const std::exception &error) {
        std::cerr << "nvConvert: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
#else
int main(int argc, char **argv) {
    return run(argc, argv);
}
#endif
