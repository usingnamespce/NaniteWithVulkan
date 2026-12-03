#include "App.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <string>

namespace {
void PrintUsage() {
    std::cout
        << "Usage: NaniteWithVulkan [options]\n"
        << "  --mesh <path>     Path to single-file .nanitemesh asset (.nanitemesh suffix optional)\n"
        << "                    (default: resource/bun.nanitemesh; e.g. resource/dragon.nanitemesh)\n"
        << "  --grid <N>        Initial instance grid dimension N x N (default: 5)\n"
        << "  --flip-x          Force 180-deg X-axis flip (default: auto-detect)\n"
        << "  --no-flip-x       Disable X-axis flip (default: auto-detect)\n"
        << "  --ccw             Force CCW front-face winding (default: auto-detect)\n"
        << "  --cw              Force CW front-face winding (default: auto-detect)\n"
        << "  --frames <N>      Render N frames and exit (0 = unlimited)\n"
        << "  --help            Show this message\n";
}
} // namespace

int main(int argc, char** argv) {
    AppOptions options{};

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            PrintUsage();
            return 0;
        } else if (arg == "--mesh" && i + 1 < argc) {
            options.meshOptions.meshPath = argv[++i];
        } else if (arg == "--grid" && i + 1 < argc) {
            options.meshOptions.initialGridDim = std::max(1, std::atoi(argv[++i]));
        } else if (arg == "--flip-x") {
            options.meshOptions.flipXOverride = 1;
        } else if (arg == "--no-flip-x") {
            options.meshOptions.flipXOverride = 0;
        } else if (arg == "--ccw") {
            options.meshOptions.ccwOverride = 1;
        } else if (arg == "--cw") {
            options.meshOptions.ccwOverride = 0;
        } else if (arg == "--frames" && i + 1 < argc) {
            options.maxFrames = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else {
            std::cerr << "Unknown or incomplete option: " << arg << "\n";
            PrintUsage();
            return 2;
        }
    }

    try {
        App app(options);
        app.Run(options.maxFrames);
    } catch (const std::exception& e) {
        std::cerr << "[Fatal Error] " << e.what() << "\n";
        return 1;
    }
    return 0;
}
