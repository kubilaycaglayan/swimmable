#pragma once
#include <array>
#include <cstdint>
#include <optional>
namespace swimmable {
struct Crop { std::array<int,4> box; std::array<double,5> metrics; };
std::optional<Crop> select_crop(const uint8_t* water, const uint8_t* black, int width, int height);
}
