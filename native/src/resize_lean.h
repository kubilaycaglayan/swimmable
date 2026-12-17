#pragma once
#include "crop_selector.h"
#include "image.h"
#include <mat.h>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace swimmable {

// Standalone OpenCV-compatible uint8 resize primitives (no OpenCV dependency).
void resize_nearest_exact_u8(const uint8_t* src, int src_w, int src_h, size_t src_stride,
                             uint8_t* dst, int dst_w, int dst_h, size_t dst_stride, int channels);
void resize_linear_exact_u8(const uint8_t* src, int src_w, int src_h, size_t src_stride,
                            uint8_t* dst, int dst_w, int dst_h, size_t dst_stride, int channels);
void resize_area_u8(const uint8_t* src, int src_w, int src_h, size_t src_stride,
                    uint8_t* dst, int dst_w, int dst_h, size_t dst_stride, int channels);
void resize_lanczos4_u8(const uint8_t* src, int src_w, int src_h, size_t src_stride,
                        uint8_t* dst, int dst_w, int dst_h, size_t dst_stride, int channels);

struct PreparedCropLean {
    Image canvas;
    Crop selected;
    std::array<int, 4> source_box;
    std::array<int, 4> fit;
};

ncnn::Mat segmentation_tensor_lean(const Image& image);
ncnn::Mat segmentation_tensor_from_rgb448(const uint8_t* rgb448);
ncnn::Mat regression_tensor_lean(const Image& image);
std::vector<uint8_t> selector_mask_lean(const uint8_t* mask448);
std::optional<PreparedCropLean> prepare_crop_lean(const Image& image, const uint8_t* mask224);

}  // namespace swimmable
