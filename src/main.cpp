#include <one/flash.hpp>
#include <iostream>
#include <nlohmann/json.hpp>
#include <string_view>

using nlohmann::json;

int main(int argc, char **argv) try {
    if (argc == 2 && std::string_view(argv[1]) == "describe") {
        std::cout << one::flash::describe() << '\n';
        return 0;
    }
    if (argc >= 2 && std::string_view(argv[1]) == "check" &&
        (argc == 2 || (argc == 4 && std::string_view(argv[2]) == "--device"))) {
        const std::string device = argc == 4 ? argv[3] : "Vulkan0";
        const auto description = one::flash::check_device(device);
        std::cout << json{{"device", device}, {"description", description}, {"available", true}} << '\n';
        return 0;
    }
    std::cerr << "Usage: one-ace-flash describe | check [--device Vulkan0]\n";
    return 2;
} catch (const one::flash::DeviceUnavailable &e) {
    std::cout << json{{"available", false}, {"error", {{"code", "device_unavailable"}, {"message", e.what()}}}} << '\n';
    return 3;
}
