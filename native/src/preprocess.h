#pragma once
#include "image.h"
#include "crop_selector.h"
#include <mat.h>
#include <vector>
namespace swimmable {
ncnn::Mat segmentation_tensor(const Image& image);
ncnn::Mat regression_tensor(const Image& image);
std::vector<uint8_t> selector_mask(const uint8_t* mask448);
struct PreparedCrop { Image canvas; Crop selected; std::array<int,4> source_box; std::array<int,4> fit; };
std::optional<PreparedCrop> prepare_crop(const Image& image,const uint8_t* mask224);
}
