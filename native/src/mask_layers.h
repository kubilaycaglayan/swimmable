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

// In-place bilinear upsample + accumulate: acc += bilinear_resize(small, acc.w, acc.h).
// Supports both elempack=1 and elempack=4 so ncnn never unpacks/repacks the 12.25 MiB accumulator.
class InterpAdd : public ncnn::Layer {
public:
    InterpAdd() { one_blob_only = false; support_inplace = false; support_packing = true; }
    int forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs, const ncnn::Option& opt) const override {
        if (bottom_blobs.size() != 2) return -1;
        ncnn::Mat acc = bottom_blobs[0];
        const ncnn::Mat& small = bottom_blobs[1];
        if (acc.dims != 3 || small.dims != 3 || acc.c != small.c || acc.elempack != small.elempack)
            return -1;
        const int ep = acc.elempack;
        if (ep != 1 && ep != 4) return -1;

        const int dw = acc.w, dh = acc.h, channels = acc.c;
        const int sw = small.w, sh = small.h;
        const float scale_x = float(sw) / float(dw);
        const float scale_y = float(sh) / float(dh);

        std::vector<int> x0(dw), x1(dw), y0(dh), y1(dh);
        std::vector<float> ax(dw), ay(dh);
        for (int dx = 0; dx < dw; ++dx) {
            float fx = (dx + 0.5f) * scale_x - 0.5f;
            int sx = int(std::floor(fx));
            fx -= sx;
            if (sx < 0) { sx = 0; fx = 0.f; }
            if (sx >= sw - 1) { sx = std::max(0, sw - 2); fx = (sw > 1) ? 1.f : 0.f; }
            x0[dx] = sx * ep;
            x1[dx] = std::min(sx + 1, sw - 1) * ep;
            ax[dx] = fx;
        }
        for (int dy = 0; dy < dh; ++dy) {
            float fy = (dy + 0.5f) * scale_y - 0.5f;
            int sy = int(std::floor(fy));
            fy -= sy;
            if (sy < 0) { sy = 0; fy = 0.f; }
            if (sy >= sh - 1) { sy = std::max(0, sh - 2); fy = (sh > 1) ? 1.f : 0.f; }
            y0[dy] = sy;
            y1[dy] = std::min(sy + 1, sh - 1);
            ay[dy] = fy;
        }

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < channels; ++q) {
            const ncnn::Mat sm = small.channel(q);
            ncnn::Mat dm = acc.channel(q);
            for (int dy = 0; dy < dh; ++dy) {
                const float* srow0 = sm.row(y0[dy]);
                const float* srow1 = sm.row(y1[dy]);
                float* drow = dm.row(dy);
                const float fy1 = ay[dy];
                const float fy0 = 1.f - fy1;
                if (ep == 4) {
                    for (int dx = 0; dx < dw; ++dx) {
                        const float fx1 = ax[dx];
                        const float fx0 = 1.f - fx1;
                        const float w00 = fy0 * fx0, w01 = fy0 * fx1, w10 = fy1 * fx0, w11 = fy1 * fx1;
                        const float* p00 = srow0 + x0[dx];
                        const float* p01 = srow0 + x1[dx];
                        const float* p10 = srow1 + x0[dx];
                        const float* p11 = srow1 + x1[dx];
                        float* out = drow + dx * 4;
                        out[0] += p00[0] * w00 + p01[0] * w01 + p10[0] * w10 + p11[0] * w11;
                        out[1] += p00[1] * w00 + p01[1] * w01 + p10[1] * w10 + p11[1] * w11;
                        out[2] += p00[2] * w00 + p01[2] * w01 + p10[2] * w10 + p11[2] * w11;
                        out[3] += p00[3] * w00 + p01[3] * w01 + p10[3] * w10 + p11[3] * w11;
                    }
                } else {
                    for (int dx = 0; dx < dw; ++dx) {
                        const float fx1 = ax[dx];
                        const float fx0 = 1.f - fx1;
                        const int i0 = x0[dx], i1 = x1[dx];
                        const float v0 = srow0[i0] * fx0 + srow0[i1] * fx1;
                        const float v1 = srow1[i0] * fx0 + srow1[i1] * fx1;
                        drow[dx] += v0 * fy0 + v1 * fy1;
                    }
                }
            }
        }

        top_blobs[0] = acc;
        return 0;
    }
};
DEFINE_LAYER_CREATOR(InterpAdd)

// Fused ReLU + 1x1 Convolution (256->2) with zero im2col workspace, supporting elempack=1 and elempack=4.
class ReLUConv1x1Head : public ncnn::Layer {
public:
    ReLUConv1x1Head() { one_blob_only = true; support_packing = true; }
    int load_param(const ncnn::ParamDict& pd) override {
        num_output_ = pd.get(0, 2);
        bias_term_ = pd.get(5, 1);
        weight_data_size_ = pd.get(6, 512);
        return 0;
    }
    int load_model(const ncnn::ModelBin& mb) override {
        weight_data_ = mb.load(weight_data_size_, 0);
        if (weight_data_.empty()) return -100;
        if (bias_term_) {
            bias_data_ = mb.load(num_output_, 1);
            if (bias_data_.empty()) return -100;
        }
        return 0;
    }
    int forward(const ncnn::Mat& bottom_blob, ncnn::Mat& top_blob, const ncnn::Option& opt) const override {
        const int ep = bottom_blob.elempack;
        if (bottom_blob.dims != 3 || (ep != 1 && ep != 4)) return -1;
        const int w = bottom_blob.w, h = bottom_blob.h;
        const int in_c = bottom_blob.c * ep;
        if (in_c * num_output_ != weight_data_size_) return -1;

        top_blob.create(w, h, num_output_, 4u, 1, opt.blob_allocator);
        if (top_blob.empty()) return -100;

        const float* wptr_all = weight_data_;
        const float* bptr = bias_term_ ? (const float*)bias_data_ : nullptr;
        const int hw = w * h;

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int p = 0; p < num_output_; ++p) {
            const float* wp = wptr_all + p * in_c;
            float* out = top_blob.channel(p);
            const float bias = bptr ? bptr[p] : 0.f;
            for (int i = 0; i < hw; ++i) out[i] = bias;

            if (ep == 4) {
                for (int q = 0; q < bottom_blob.c; ++q) {
                    const float w0 = wp[q * 4 + 0];
                    const float w1 = wp[q * 4 + 1];
                    const float w2 = wp[q * 4 + 2];
                    const float w3 = wp[q * 4 + 3];
                    const float* sp = bottom_blob.channel(q);
                    for (int i = 0; i < hw; ++i) {
                        const float v0 = sp[0] > 0.f ? sp[0] : 0.f;
                        const float v1 = sp[1] > 0.f ? sp[1] : 0.f;
                        const float v2 = sp[2] > 0.f ? sp[2] : 0.f;
                        const float v3 = sp[3] > 0.f ? sp[3] : 0.f;
                        out[i] += v0 * w0 + v1 * w1 + v2 * w2 + v3 * w3;
                        sp += 4;
                    }
                }
            } else {
                for (int q = 0; q < in_c; ++q) {
                    const float wq = wp[q];
                    const float* sp = bottom_blob.channel(q);
                    for (int i = 0; i < hw; ++i) {
                        const float v = sp[i] > 0.f ? sp[i] : 0.f;
                        out[i] += v * wq;
                    }
                }
            }
        }
        return 0;
    }
private:
    int num_output_ = 2;
    int bias_term_ = 1;
    int weight_data_size_ = 512;
    ncnn::Mat weight_data_;
    ncnn::Mat bias_data_;
};
DEFINE_LAYER_CREATOR(ReLUConv1x1Head)
