#pragma once
#include "image.h"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace swimmable {

struct DecodedJpegWithResize {
    Image image;
    std::vector<uint8_t> resized448;
};

int parse_exif_orientation_memory(const uint8_t* data, size_t size);
Image decode_jpeg_memory_exif(const uint8_t* bytes, size_t size);
DecodedJpegWithResize decode_jpeg_memory_exif_and_resize448(const uint8_t* bytes, size_t size);
std::vector<uint8_t> encode_jpeg_memory_lean(const Image& image);

}  // namespace swimmable
