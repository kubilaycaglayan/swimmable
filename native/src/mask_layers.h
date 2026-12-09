#pragma once
#include <layer.h>
#include <cmath>

// ONNX ArgMax(axis=1, keepdims=0, select_last_index=0), batch one.
// ncnn represents class indices as FP32; the boundary converts them to uint8.
class ClassArgMax : public ncnn::Layer {
public:
    ClassArgMax() { one_blob_only = true; }
    int forward(const ncnn::Mat& input, ncnn::Mat& output, const ncnn::Option& opt) const override {
        if (input.dims != 3 || input.c != 2 || input.elempack != 1) return -1;
        output.create(input.w, input.h, 4u, opt.blob_allocator);
        if (output.empty()) return -100;
        const float* a = input.channel(0);
        const float* b = input.channel(1);
        float* result = output;
        for (int i = 0; i < input.w * input.h; ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return -1;
            result[i] = b[i] > a[i] ? 1.f : 0.f;
        }
        return 0;
    }
};
DEFINE_LAYER_CREATOR(ClassArgMax)

// Cast is exact for the only possible class indices, 0 and 1.
class MaskCast : public ncnn::Layer {
public:
    MaskCast() { one_blob_only = true; support_inplace = true; }
    int forward_inplace(ncnn::Mat&, const ncnn::Option&) const override { return 0; }
};
DEFINE_LAYER_CREATOR(MaskCast)
