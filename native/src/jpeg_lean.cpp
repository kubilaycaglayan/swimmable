#include "jpeg_lean.h"
#include <algorithm>
#include <csetjmp>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <jpeglib.h>
#include <stdexcept>

namespace swimmable {
namespace {

struct LeanJpegError {
    jpeg_error_mgr base;
    std::jmp_buf jump;
    char message[JMSG_LENGTH_MAX];
};

void lean_jpeg_fail(j_common_ptr context) {
    auto* error = reinterpret_cast<LeanJpegError*>(context->err);
    (*context->err->format_message)(context, error->message);
    std::longjmp(error->jump, 1);
}

uint16_t read_u16(const uint8_t* p, bool le) {
    return le ? uint16_t(p[0] | (uint16_t(p[1]) << 8))
              : uint16_t((uint16_t(p[0]) << 8) | p[1]);
}

uint32_t read_u32(const uint8_t* p, bool le) {
    return le ? (uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24))
              : ((uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]));
}

}  // namespace

int parse_exif_orientation_memory(const uint8_t* data, size_t size) {
    if (!data || size < 12 || data[0] != 0xFF || data[1] != 0xD8) return 1;
    size_t pos = 2;
    while (pos + 4 <= size) {
        if (data[pos] != 0xFF) break;
        while (pos < size && data[pos] == 0xFF) ++pos;
        if (pos >= size) break;
        const uint8_t marker = data[pos++];
        if (marker == 0xD9 || marker == 0xDA) break;  // EOI or SOS
        if (marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7)) continue;
        if (pos + 2 > size) break;
        const uint16_t seg_len = uint16_t((uint16_t(data[pos]) << 8) | data[pos + 1]);
        if (seg_len < 2 || pos + seg_len > size) break;
        const uint8_t* seg = data + pos + 2;
        const size_t payload_len = size_t(seg_len) - 2;
        if (marker == 0xE1 && payload_len >= 14 && std::memcmp(seg, "Exif\0\0", 6) == 0) {
            const uint8_t* tiff = seg + 6;
            const size_t tiff_len = payload_len - 6;
            bool le = false;
            if (tiff[0] == 'I' && tiff[1] == 'I') le = true;
            else if (tiff[0] == 'M' && tiff[1] == 'M') le = false;
            else return 1;
            if (read_u16(tiff + 2, le) != 42) return 1;
            const uint32_t ifd0_offset = read_u32(tiff + 4, le);
            if (ifd0_offset + 2 > tiff_len) return 1;
            const uint16_t entry_count = read_u16(tiff + ifd0_offset, le);
            size_t entry_pos = size_t(ifd0_offset) + 2;
            for (uint16_t i = 0; i < entry_count && entry_pos + 12 <= tiff_len; ++i, entry_pos += 12) {
                const uint16_t tag = read_u16(tiff + entry_pos, le);
                if (tag == 0x0112) {
                    const uint16_t val = read_u16(tiff + entry_pos + 8, le);
                    return (val >= 1 && val <= 8) ? int(val) : 1;
                }
            }
            return 1;
        }
        pos += seg_len;
    }
    return 1;
}

Image decode_jpeg_memory_exif(const uint8_t* bytes, size_t size) {
    if (!bytes || size == 0) throw std::invalid_argument("empty_jpeg");
    const int orient = parse_exif_orientation_memory(bytes, size);

    jpeg_decompress_struct decoder{};
    LeanJpegError error{};
    decoder.err = jpeg_std_error(&error.base);
    error.base.error_exit = lean_jpeg_fail;
    if (setjmp(error.jump)) {
        jpeg_destroy_decompress(&decoder);
        throw std::runtime_error(error.message);
    }

    jpeg_create_decompress(&decoder);
    jpeg_mem_src(&decoder, bytes, static_cast<unsigned long>(size));
    jpeg_read_header(&decoder, TRUE);
    if (decoder.image_width == 0 || decoder.image_height == 0 ||
        uint64_t(decoder.image_width) * decoder.image_height > 50000000ULL) {
        jpeg_destroy_decompress(&decoder);
        throw std::runtime_error("image_dimensions_invalid");
    }

    const bool cmyk = decoder.jpeg_color_space == JCS_CMYK || decoder.jpeg_color_space == JCS_YCCK;
    decoder.out_color_space = cmyk ? JCS_CMYK : JCS_RGB;
    jpeg_start_decompress(&decoder);

    const int w = int(decoder.output_width);
    const int h = int(decoder.output_height);
    const int comps = decoder.output_components;
    const size_t src_row_bytes = size_t(w) * size_t(comps);

    Image result;
    result.width = orient >= 5 ? h : w;
    result.height = orient >= 5 ? w : h;
    result.pixels.resize(size_t(w) * size_t(h) * 3);
    const size_t dst_row_bytes = size_t(result.width) * 3;

    constexpr int tile_rows = 32;
    if (orient >= 5) {
        std::vector<uint8_t> tile(size_t(std::min(h, tile_rows)) * src_row_bytes);
        JSAMPROW ptrs[tile_rows];
        const bool flip_y = (orient == 7 || orient == 8);
        const bool reverse_x = (orient == 6 || orient == 7);
        const ptrdiff_t src_step = reverse_x ? -ptrdiff_t(src_row_bytes) : ptrdiff_t(src_row_bytes);
        while (decoder.output_scanline < decoder.output_height) {
            const int first = int(decoder.output_scanline);
            const int count = std::min(tile_rows, h - first);
            for (int y = 0; y < count; ++y) ptrs[y] = tile.data() + size_t(y) * src_row_bytes;
            int read = 0;
            while (read < count) read += int(jpeg_read_scanlines(&decoder, ptrs + read, JDIMENSION(count - read)));
            const int ox_start = reverse_x ? h - first - count : first;
            const int start_row = reverse_x ? count - 1 : 0;
            if (!cmyk) {
                for (int x = 0; x < w; ++x) {
                    const int oy = flip_y ? w - 1 - x : x;
                    const uint8_t* src = tile.data() + size_t(start_row) * src_row_bytes + size_t(x) * 3;
                    uint8_t* dst = result.pixels.data() + size_t(oy) * dst_row_bytes + size_t(ox_start) * 3;
                    for (int i = 0; i < count; ++i) {
                        dst[0] = src[0];
                        dst[1] = src[1];
                        dst[2] = src[2];
                        dst += 3;
                        src += src_step;
                    }
                }
            } else {
                for (int x = 0; x < w; ++x) {
                    const int oy = flip_y ? w - 1 - x : x;
                    const uint8_t* src = tile.data() + size_t(start_row) * src_row_bytes + size_t(x) * 4;
                    uint8_t* dst = result.pixels.data() + size_t(oy) * dst_row_bytes + size_t(ox_start) * 3;
                    for (int i = 0; i < count; ++i) {
                        for (int c = 0; c < 3; ++c) {
                            int value = src[c] * src[3] + 128;
                            dst[c] = uint8_t((value + (value >> 8)) >> 8);
                        }
                        dst += 3;
                        src += src_step;
                    }
                }
            }
        }
    } else if (!cmyk && orient == 1) {
        JSAMPROW ptrs[tile_rows];
        while (decoder.output_scanline < decoder.output_height) {
            const int first = int(decoder.output_scanline);
            const int count = std::min(tile_rows, h - first);
            for (int y = 0; y < count; ++y) ptrs[y] = result.pixels.data() + size_t(first + y) * dst_row_bytes;
            int read = 0;
            while (read < count) read += int(jpeg_read_scanlines(&decoder, ptrs + read, JDIMENSION(count - read)));
        }
    } else if (!cmyk && orient == 4) {
        JSAMPROW ptrs[tile_rows];
        while (decoder.output_scanline < decoder.output_height) {
            const int first = int(decoder.output_scanline);
            const int count = std::min(tile_rows, h - first);
            for (int y = 0; y < count; ++y) ptrs[y] = result.pixels.data() + size_t(h - 1 - (first + y)) * dst_row_bytes;
            int read = 0;
            while (read < count) read += int(jpeg_read_scanlines(&decoder, ptrs + read, JDIMENSION(count - read)));
        }
    } else {
        std::vector<uint8_t> row(src_row_bytes);
        while (decoder.output_scanline < decoder.output_height) {
            const int y = int(decoder.output_scanline);
            JSAMPROW scan = row.data();
            jpeg_read_scanlines(&decoder, &scan, 1);
            const int oy = (orient == 3 || orient == 4) ? h - 1 - y : y;
            const bool flip_x = (orient == 2 || orient == 3);
            uint8_t* dst_row = result.pixels.data() + size_t(oy) * dst_row_bytes;
            if (!cmyk) {
                for (int x = 0; x < w; ++x) {
                    const int ox = flip_x ? w - 1 - x : x;
                    std::copy_n(row.data() + size_t(x) * 3, 3, dst_row + size_t(ox) * 3);
                }
            } else {
                for (int x = 0; x < w; ++x) {
                    const int ox = flip_x ? w - 1 - x : x;
                    uint8_t* dst = dst_row + size_t(ox) * 3;
                    for (int c = 0; c < 3; ++c) {
                        int value = row[size_t(x) * 4 + c] * row[size_t(x) * 4 + 3] + 128;
                        dst[c] = uint8_t((value + (value >> 8)) >> 8);
                    }
                }
            }
        }
    }

    jpeg_finish_decompress(&decoder);
    jpeg_destroy_decompress(&decoder);
    return result;
}

std::vector<uint8_t> encode_jpeg_memory_lean(const Image& image) {
    if (image.width <= 0 || image.height <= 0 ||
        image.pixels.size() != size_t(image.width) * size_t(image.height) * 3) {
        throw std::invalid_argument("invalid_rgb_image");
    }
    jpeg_compress_struct encoder{};
    LeanJpegError error{};
    unsigned char* data = nullptr;
    unsigned long size = 0;
    encoder.err = jpeg_std_error(&error.base);
    error.base.error_exit = lean_jpeg_fail;
    if (setjmp(error.jump)) {
        jpeg_destroy_compress(&encoder);
        std::free(data);
        throw std::runtime_error(error.message);
    }
    jpeg_create_compress(&encoder);
    jpeg_mem_dest(&encoder, &data, &size);
    encoder.image_width = JDIMENSION(image.width);
    encoder.image_height = JDIMENSION(image.height);
    encoder.input_components = 3;
    encoder.in_color_space = JCS_RGB;
    jpeg_set_defaults(&encoder);
    jpeg_set_quality(&encoder, 95, TRUE);
    for (int c = 0; c < 3; ++c) {
        encoder.comp_info[c].h_samp_factor = 1;
        encoder.comp_info[c].v_samp_factor = 1;
    }
    jpeg_start_compress(&encoder, TRUE);
    while (encoder.next_scanline < encoder.image_height) {
        JSAMPROW row = const_cast<uint8_t*>(image.pixels.data() + size_t(encoder.next_scanline) * size_t(image.width) * 3);
        jpeg_write_scanlines(&encoder, &row, 1);
    }
    jpeg_finish_compress(&encoder);
    jpeg_destroy_compress(&encoder);
    std::vector<uint8_t> result(data, data + size);
    std::free(data);
    return result;
}

}  // namespace swimmable
