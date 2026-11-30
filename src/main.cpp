#include "App.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>

int main(int argc, char** argv) {
    uint32_t maxFrames = 0;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--frames") == 0) {
            maxFrames = static_cast<uint32_t>(std::strtoul(argv[i + 1], nullptr, 10));
        }
    }

    try {
        App app;
        app.Run(maxFrames);
    } catch (const std::exception& e) {
        std::cerr << "[Fatal Error] " << e.what() << "\n";
        return 1;
    }
    return 0;
}
