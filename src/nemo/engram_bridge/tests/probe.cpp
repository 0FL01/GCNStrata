#include "../../engram_bridge.hpp"
#include <cassert>
#include <cstring>
#include <iostream>

int main(int argc, char** argv) {
    assert(argc == 2);
    using namespace nemo::engram;
    try {
        Bridge bridge(argv[1]);
        Suffix live{}, replay{};
        std::string hex;
        while (std::getline(std::cin, hex)) {
            if (hex == "reset") {
                live = replay = {};
                continue;
            }
            std::string bytes;
            for (size_t i = 0; i < hex.size(); i += 2)
                bytes.push_back(char(std::stoi(hex.substr(i, 2), nullptr, 16)));
            uint32_t rows[24];
            bridge.feed(live, bytes, rows);
            bridge.advance(replay, bytes);
            assert(std::memcmp(&live, &replay, sizeof(live)) == 0);
            std::cout.write(reinterpret_cast<const char*>(&live), sizeof(live));
            std::cout.write(reinterpret_cast<const char*>(rows), sizeof(rows));
        }
    } catch (const std::runtime_error& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
