#pragma once
#include <cstdint>
#include <string>
#include <vector>
namespace swimmable {
struct Image { int width=0,height=0; std::vector<uint8_t> pixels; };
void write_mask_png(const uint8_t* pixels, int size, const std::string& path);
void encode_jpeg_region(const Image& image, int x, int y, int width, int height, const std::string& path, bool subsample=true);
void encode_jpeg(const Image& image, const std::string& path, bool subsample=false);
std::vector<uint8_t> encode_jpeg_memory(const Image& image);
Image decode_jpeg_memory(const std::vector<uint8_t>& bytes);
Image decode_image(const std::string& path);
Image decode_heif(const std::string& path);
Image decode_png(const std::string& path);
Image decode_jpeg(const std::string& path);
}
