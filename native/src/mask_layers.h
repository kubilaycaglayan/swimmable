#pragma once
#include <layer.h>
#include <atomic>
#include <cmath>
#include <cstring>
#ifdef __wasm_simd128__
#include <wasm_simd128.h>
namespace swimmable_simd {
static inline v128_t fmadd_f32x4(v128_t a, v128_t b, v128_t c) {
#ifdef __wasm_relaxed_simd__
    return wasm_f32x4_relaxed_madd(a, b, c);
#else
    return wasm_f32x4_add(wasm_f32x4_mul(a, b), c);
#endif
}
static inline v128_t fmax_f32x4(v128_t a, v128_t b) {
#ifdef __wasm_relaxed_simd__
    return wasm_f32x4_relaxed_max(a, b);
#else
    return wasm_f32x4_max(a, b);
#endif
}
static inline v128_t trunc_i32x4(v128_t a) {
#ifdef __wasm_relaxed_simd__
    return wasm_i32x4_relaxed_trunc_f32x4(a);
#else
    return wasm_i32x4_trunc_sat_f32x4(a);
#endif
}
}  // namespace swimmable_simd
#elif defined(__AVX2__)
#include <immintrin.h>
namespace swimmable_simd {
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    sum = _mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 1));
    return _mm_cvtss_f32(sum);
}
static inline __m256 fmadd256_ps(__m256 a, __m256 b, __m256 c) {
#ifdef __FMA__
    return _mm256_fmadd_ps(a, b, c);
#else
    return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
}
static inline __m128 fmadd128_ps(__m128 a, __m128 b, __m128 c) {
#ifdef __FMA__
    return _mm_fmadd_ps(a, b, c);
#else
    return _mm_add_ps(_mm_mul_ps(a, b), c);
#endif
}
static inline __m256 fnmadd256_ps(__m256 a, __m256 b, __m256 c) {
#ifdef __FMA__
    return _mm256_fnmadd_ps(a, b, c);
#else
    return _mm256_sub_ps(c, _mm256_mul_ps(a, b));
#endif
}
}  // namespace swimmable_simd
#endif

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

// Fused per-pixel tiled SegFormer decode head:
// Takes [feat63 (112x112x32), f2 (56x56x256), f1 (28x28x256), f0 (14x14x256)] and computes
// conv_f3(32->256) + bilinear_interp(f2,f1,f0) + ReLU + conv_44(256->2) using a 1 KB L1 stack buffer.
// Eliminates the entire 12.25 MiB (112x112x256) accumulator tensor with exact parity.
class FusedTiledDecodeHead : public ncnn::Layer {
public:
    FusedTiledDecodeHead() { one_blob_only = false; support_packing = true; }
    int load_param(const ncnn::ParamDict& pd) override {
        mid_c_ = pd.get(0, 256);
        in_c_ = pd.get(1, 32);
        out_c_ = pd.get(2, 2);
        return 0;
    }
    int load_model(const ncnn::ModelBin& mb) override {
        w_f3_ = mb.load(mid_c_ * in_c_, 0);
        b_f3_ = mb.load(mid_c_, 1);
        w_44_ = mb.load(out_c_ * mid_c_, 0);
        b_44_ = mb.load(out_c_, 1);
        if (w_f3_.empty() || b_f3_.empty() || w_44_.empty() || b_44_.empty()) return -100;
        // Pre-transpose w_f3 from [mid_c, in_c] to [in_c, mid_c] for contiguous SIMD accumulation
        w_f3_t_.resize(size_t(in_c_) * size_t(mid_c_));
        const float* wf = w_f3_;
        for (int m = 0; m < mid_c_; ++m) {
            for (int c = 0; c < in_c_; ++c) {
                w_f3_t_[size_t(c) * size_t(mid_c_) + size_t(m)] = wf[size_t(m) * size_t(in_c_) + size_t(c)];
            }
        }
        w_f3_.release();
        return 0;
    }
    int forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs, const ncnn::Option& opt) const override {
        if (bottom_blobs.size() != 4) return -1;
        const ncnn::Mat& f63 = bottom_blobs[0];
        const ncnn::Mat& f2 = bottom_blobs[1];
        const ncnn::Mat& f1 = bottom_blobs[2];
        const ncnn::Mat& f0 = bottom_blobs[3];
        if (f63.dims != 3 || f2.dims != 3 || f1.dims != 3 || f0.dims != 3) return -1;

        const int dw = f63.w, dh = f63.h;
        const int ep63 = f63.elempack;
        const int ep2 = f2.elempack, ep1 = f1.elempack, ep0 = f0.elempack;
        auto valid_ep = [](int ep) { return ep == 1 || ep == 4 || ep == 8; };
        if (!valid_ep(ep63) || !valid_ep(ep2) || !valid_ep(ep1) || !valid_ep(ep0))
            return -1;

        ncnn::Mat& top_blob = top_blobs[0];
        top_blob.create(dw, dh, out_c_, 4u, 1, opt.blob_allocator);
        if (top_blob.empty()) return -100;

        struct BilinTab {
            std::vector<int> x0, x1, y0, y1;
            std::vector<float> ax, ay;
        };
        auto build_tab = [&](int sw, int sh, int ep) {
            BilinTab t;
            t.x0.resize(dw); t.x1.resize(dw); t.ax.resize(dw);
            t.y0.resize(dh); t.y1.resize(dh); t.ay.resize(dh);
            const float sx_scale = float(sw) / float(dw);
            const float sy_scale = float(sh) / float(dh);
            for (int dx = 0; dx < dw; ++dx) {
                float fx = (dx + 0.5f) * sx_scale - 0.5f;
                int sx = int(std::floor(fx));
                fx -= sx;
                if (sx < 0) { sx = 0; fx = 0.f; }
                if (sx >= sw - 1) { sx = std::max(0, sw - 2); fx = (sw > 1) ? 1.f : 0.f; }
                t.x0[dx] = sx * ep;
                t.x1[dx] = std::min(sx + 1, sw - 1) * ep;
                t.ax[dx] = fx;
            }
            for (int dy = 0; dy < dh; ++dy) {
                float fy = (dy + 0.5f) * sy_scale - 0.5f;
                int sy = int(std::floor(fy));
                fy -= sy;
                if (sy < 0) { sy = 0; fy = 0.f; }
                if (sy >= sh - 1) { sy = std::max(0, sh - 2); fy = (sh > 1) ? 1.f : 0.f; }
                t.y0[dy] = sy;
                t.y1[dy] = std::min(sy + 1, sh - 1);
                t.ay[dy] = fy;
            }
            return t;
        };

        const BilinTab tab2 = build_tab(f2.w, f2.h, ep2);
        const BilinTab tab1 = build_tab(f1.w, f1.h, ep1);
        const BilinTab tab0 = build_tab(f0.w, f0.h, ep0);

        const float* bf3 = b_f3_;
        const float* wf3t = w_f3_t_.data();
        const float* w44_0 = (const float*)w_44_;
        const float* w44_1 = (const float*)w_44_ + mid_c_;
        const float b44_0 = ((const float*)b_44_)[0];
        const float b44_1 = ((const float*)b_44_)[1];
        float* out_ch0 = top_blob.channel(0);
        float* out_ch1 = top_blob.channel(1);

        const bool preinterp_f0 = (mid_c_ == 256 && f0.w <= 16 && f0.c * ep0 == mid_c_);
        const bool preinterp_f1 = (mid_c_ == 256 && f1.w <= 32 && f1.c * ep1 == mid_c_);

        std::atomic<int> next_dy{0};
        #pragma omp parallel num_threads(opt.num_threads)
        {
            alignas(32) float v0_row[16 * 256];
            alignas(32) float v1_row[32 * 256];
            while (true) {
                const int dy_start = next_dy.fetch_add(4, std::memory_order_relaxed);
                if (dy_start >= dh) break;
                const int dy_end = std::min(dy_start + 4, dh);
                for (int dy = dy_start; dy < dy_end; ++dy) {
            // Hoist row pointers once per dy (eliminates ~800k channel() calls per frame)
            const float* f63_r[32];
            for (int q = 0; q < f63.c; ++q) f63_r[q] = f63.channel(q).row(dy);
            const float* f2_r0[256]; const float* f2_r1[256];
            for (int q = 0; q < f2.c; ++q) { f2_r0[q] = f2.channel(q).row(tab2.y0[dy]); f2_r1[q] = f2.channel(q).row(tab2.y1[dy]); }
            const float* f1_r0[256]; const float* f1_r1[256];
            for (int q = 0; q < f1.c; ++q) { f1_r0[q] = f1.channel(q).row(tab1.y0[dy]); f1_r1[q] = f1.channel(q).row(tab1.y1[dy]); }
            const float* f0_r0[256]; const float* f0_r1[256];
            for (int q = 0; q < f0.c; ++q) { f0_r0[q] = f0.channel(q).row(tab0.y0[dy]); f0_r1[q] = f0.channel(q).row(tab0.y1[dy]); }

            const float fy2_1 = tab2.ay[dy], fy2_0 = 1.f - fy2_1;
            const float fy1_1 = tab1.ay[dy], fy1_0 = 1.f - fy1_1;
            const float fy0_1 = tab0.ay[dy], fy0_0 = 1.f - fy0_1;

            // Pre-interpolate f0 (14x256 = 14 KB) and f1 (28x256 = 28 KB) vertically once per dy
            // into contiguous HWC [sx, mid_c] buffers so the inner dx=0..111 loop does 2 contiguous FMAs per branch.
            auto preinterp_branch = [](float* dst_hwc, const float* const* r0s, const float* const* r1s,
                                       int sw, int chs, int ep, float fy0, float fy1) {
                if (ep == 8) {
#ifdef __AVX2__
                    const __m256 vfy0 = _mm256_set1_ps(fy0);
                    const __m256 vfy1 = _mm256_set1_ps(fy1);
                    for (int q = 0; q < chs; ++q) {
                        const float* r0 = r0s[q];
                        const float* r1 = r1s[q];
                        const int ch_off = q * 8;
                        for (int sx = 0; sx < sw; ++sx) {
                            __m256 v = _mm256_mul_ps(_mm256_loadu_ps(r0 + sx * 8), vfy0);
                            v = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(r1 + sx * 8), vfy1, v);
                            _mm256_storeu_ps(dst_hwc + sx * 256 + ch_off, v);
                        }
                    }
#else
                    for (int q = 0; q < chs; ++q) {
                        const float* r0 = r0s[q];
                        const float* r1 = r1s[q];
                        const int ch_off = q * 8;
                        for (int sx = 0; sx < sw; ++sx) {
                            float* d = dst_hwc + sx * 256 + ch_off;
                            for (int l = 0; l < 8; ++l) d[l] = r0[sx * 8 + l] * fy0 + r1[sx * 8 + l] * fy1;
                        }
                    }
#endif
                } else if (ep == 4) {
#ifdef __wasm_simd128__
                    const v128_t vfy0 = wasm_f32x4_splat(fy0);
                    const v128_t vfy1 = wasm_f32x4_splat(fy1);
                    for (int q = 0; q < chs; ++q) {
                        const float* r0 = r0s[q];
                        const float* r1 = r1s[q];
                        const int ch_off = q * 4;
                        for (int sx = 0; sx < sw; ++sx) {
                            v128_t v = wasm_f32x4_mul(wasm_v128_load(r0 + sx * 4), vfy0);
                            v = swimmable_simd::fmadd_f32x4(wasm_v128_load(r1 + sx * 4), vfy1, v);
                            wasm_v128_store(dst_hwc + sx * 256 + ch_off, v);
                        }
                    }
#elif defined(__AVX2__)
                    const __m128 vfy0 = _mm_set1_ps(fy0);
                    const __m128 vfy1 = _mm_set1_ps(fy1);
                    for (int q = 0; q < chs; ++q) {
                        const float* r0 = r0s[q];
                        const float* r1 = r1s[q];
                        const int ch_off = q * 4;
                        for (int sx = 0; sx < sw; ++sx) {
                            __m128 v = _mm_mul_ps(_mm_loadu_ps(r0 + sx * 4), vfy0);
                            v = swimmable_simd::fmadd128_ps(_mm_loadu_ps(r1 + sx * 4), vfy1, v);
                            _mm_store_ps(dst_hwc + sx * 256 + ch_off, v);
                        }
                    }
#else
                    for (int q = 0; q < chs; ++q) {
                        const float* r0 = r0s[q];
                        const float* r1 = r1s[q];
                        const int ch_off = q * 4;
                        for (int sx = 0; sx < sw; ++sx) {
                            float* d = dst_hwc + sx * 256 + ch_off;
                            for (int l = 0; l < 4; ++l) d[l] = r0[sx * 4 + l] * fy0 + r1[sx * 4 + l] * fy1;
                        }
                    }
#endif
                } else {
                    for (int q = 0; q < chs; ++q) {
                        const float* r0 = r0s[q];
                        const float* r1 = r1s[q];
                        for (int sx = 0; sx < sw; ++sx) {
                            dst_hwc[sx * 256 + q] = r0[sx] * fy0 + r1[sx] * fy1;
                        }
                    }
                }
            };

            if (preinterp_f0) preinterp_branch(v0_row, f0_r0, f0_r1, f0.w, f0.c, ep0, fy0_0, fy0_1);
            if (preinterp_f1) preinterp_branch(v1_row, f1_r0, f1_r1, f1.w, f1.c, ep1, fy1_0, fy1_1);

            auto add_preinterp_row = [](float* acc, const float* vrow, int sx0, int sx1, float fx1) {
                const float fx0 = 1.f - fx1;
                const float* p0 = vrow + sx0 * 256;
                const float* p1 = vrow + sx1 * 256;
#ifdef __wasm_simd128__
                const v128_t vfx0 = wasm_f32x4_splat(fx0);
                const v128_t vfx1 = wasm_f32x4_splat(fx1);
                for (int m = 0; m < 256; m += 8) {
                    v128_t a0 = wasm_v128_load(acc + m);
                    v128_t a1 = wasm_v128_load(acc + m + 4);
                    a0 = swimmable_simd::fmadd_f32x4(wasm_v128_load(p0 + m), vfx0, a0);
                    a1 = swimmable_simd::fmadd_f32x4(wasm_v128_load(p0 + m + 4), vfx0, a1);
                    a0 = swimmable_simd::fmadd_f32x4(wasm_v128_load(p1 + m), vfx1, a0);
                    a1 = swimmable_simd::fmadd_f32x4(wasm_v128_load(p1 + m + 4), vfx1, a1);
                    wasm_v128_store(acc + m, a0);
                    wasm_v128_store(acc + m + 4, a1);
                }
#elif defined(__AVX2__)
                const __m256 vfx0 = _mm256_set1_ps(fx0);
                const __m256 vfx1 = _mm256_set1_ps(fx1);
                for (int m = 0; m < 256; m += 16) {
                    __m256 a0 = _mm256_load_ps(acc + m);
                    __m256 a1 = _mm256_load_ps(acc + m + 8);
                    a0 = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(p0 + m), vfx0, a0);
                    a1 = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(p0 + m + 8), vfx0, a1);
                    a0 = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(p1 + m), vfx1, a0);
                    a1 = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(p1 + m + 8), vfx1, a1);
                    _mm256_store_ps(acc + m, a0);
                    _mm256_store_ps(acc + m + 8, a1);
                }
#else
                for (int m = 0; m < 256; ++m) acc[m] += p0[m] * fx0 + p1[m] * fx1;
#endif
            };

            auto add_branch_row = [](float* acc, const float* const* r0s, const float* const* r1s,
                                     int chs, int ep, float fy0, float fy1, int x0, int x1, float fx1) {
                const float fx0 = 1.f - fx1;
                const float w00 = fy0 * fx0, w01 = fy0 * fx1, w10 = fy1 * fx0, w11 = fy1 * fx1;
                if (ep == 8) {
#ifdef __AVX2__
                    const __m256 vw00 = _mm256_set1_ps(w00);
                    const __m256 vw01 = _mm256_set1_ps(w01);
                    const __m256 vw10 = _mm256_set1_ps(w10);
                    const __m256 vw11 = _mm256_set1_ps(w11);
                    for (int q = 0; q < chs; ++q) {
                        float* dst = acc + q * 8;
                        __m256 v = _mm256_loadu_ps(dst);
                        v = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(r0s[q] + x0), vw00, v);
                        v = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(r0s[q] + x1), vw01, v);
                        v = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(r1s[q] + x0), vw10, v);
                        v = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(r1s[q] + x1), vw11, v);
                        _mm256_storeu_ps(dst, v);
                    }
#else
                    for (int q = 0; q < chs; ++q) {
                        const float* p00 = r0s[q] + x0;
                        const float* p01 = r0s[q] + x1;
                        const float* p10 = r1s[q] + x0;
                        const float* p11 = r1s[q] + x1;
                        float* dst = acc + q * 8;
                        for (int lane = 0; lane < 8; ++lane) {
                            dst[lane] += p00[lane] * w00 + p01[lane] * w01 + p10[lane] * w10 + p11[lane] * w11;
                        }
                    }
#endif
                } else if (ep == 4) {
#ifdef __wasm_simd128__
                    const v128_t vw00 = wasm_f32x4_splat(w00);
                    const v128_t vw01 = wasm_f32x4_splat(w01);
                    const v128_t vw10 = wasm_f32x4_splat(w10);
                    const v128_t vw11 = wasm_f32x4_splat(w11);
                    for (int q = 0; q < chs; ++q) {
                        float* dst = acc + q * 4;
                        v128_t v = wasm_v128_load(dst);
                        v = swimmable_simd::fmadd_f32x4(wasm_v128_load(r0s[q] + x0), vw00, v);
                        v = swimmable_simd::fmadd_f32x4(wasm_v128_load(r0s[q] + x1), vw01, v);
                        v = swimmable_simd::fmadd_f32x4(wasm_v128_load(r1s[q] + x0), vw10, v);
                        v = swimmable_simd::fmadd_f32x4(wasm_v128_load(r1s[q] + x1), vw11, v);
                        wasm_v128_store(dst, v);
                    }
#elif defined(__AVX2__)
                    const __m128 vw00 = _mm_set1_ps(w00);
                    const __m128 vw01 = _mm_set1_ps(w01);
                    const __m128 vw10 = _mm_set1_ps(w10);
                    const __m128 vw11 = _mm_set1_ps(w11);
                    for (int q = 0; q < chs; ++q) {
                        float* dst = acc + q * 4;
                        __m128 v = _mm_loadu_ps(dst);
                        v = swimmable_simd::fmadd128_ps(_mm_loadu_ps(r0s[q] + x0), vw00, v);
                        v = swimmable_simd::fmadd128_ps(_mm_loadu_ps(r0s[q] + x1), vw01, v);
                        v = swimmable_simd::fmadd128_ps(_mm_loadu_ps(r1s[q] + x0), vw10, v);
                        v = swimmable_simd::fmadd128_ps(_mm_loadu_ps(r1s[q] + x1), vw11, v);
                        _mm_storeu_ps(dst, v);
                    }
#else
                    for (int q = 0; q < chs; ++q) {
                        const float* p00 = r0s[q] + x0;
                        const float* p01 = r0s[q] + x1;
                        const float* p10 = r1s[q] + x0;
                        const float* p11 = r1s[q] + x1;
                        float* dst = acc + q * 4;
                        dst[0] += p00[0] * w00 + p01[0] * w01 + p10[0] * w10 + p11[0] * w11;
                        dst[1] += p00[1] * w00 + p01[1] * w01 + p10[1] * w10 + p11[1] * w11;
                        dst[2] += p00[2] * w00 + p01[2] * w01 + p10[2] * w10 + p11[2] * w11;
                        dst[3] += p00[3] * w00 + p01[3] * w01 + p10[3] * w10 + p11[3] * w11;
                    }
#endif
                } else {
                    for (int q = 0; q < chs; ++q) {
                        acc[q] += r0s[q][x0] * w00 + r0s[q][x1] * w01 + r1s[q][x0] * w10 + r1s[q][x1] * w11;
                    }
                }
            };

            alignas(32) float acc[256];
            for (int dx = 0; dx < dw; ++dx) {
                std::memcpy(acc, bf3, size_t(mid_c_) * sizeof(float));

                if (ep63 == 8) {
                    for (int q = 0; q < f63.c; ++q) {
                        const float* px = f63_r[q] + dx * 8;
                        for (int h = 0; h < 2; ++h) {
                            const int base = q * 8 + h * 4;
                            const float v0 = px[h * 4 + 0], v1 = px[h * 4 + 1], v2 = px[h * 4 + 2], v3 = px[h * 4 + 3];
                            const float* w0 = wf3t + size_t(base + 0) * size_t(mid_c_);
                            const float* w1 = wf3t + size_t(base + 1) * size_t(mid_c_);
                            const float* w2 = wf3t + size_t(base + 2) * size_t(mid_c_);
                            const float* w3 = wf3t + size_t(base + 3) * size_t(mid_c_);
#ifdef __AVX2__
                            const __m256 vv0 = _mm256_set1_ps(v0);
                            const __m256 vv1 = _mm256_set1_ps(v1);
                            const __m256 vv2 = _mm256_set1_ps(v2);
                            const __m256 vv3 = _mm256_set1_ps(v3);
                            for (int m = 0; m < mid_c_; m += 8) {
                                __m256 a = _mm256_load_ps(acc + m);
                                a = swimmable_simd::fmadd256_ps(vv0, _mm256_loadu_ps(w0 + m), a);
                                a = swimmable_simd::fmadd256_ps(vv1, _mm256_loadu_ps(w1 + m), a);
                                a = swimmable_simd::fmadd256_ps(vv2, _mm256_loadu_ps(w2 + m), a);
                                a = swimmable_simd::fmadd256_ps(vv3, _mm256_loadu_ps(w3 + m), a);
                                _mm256_store_ps(acc + m, a);
                            }
#else
                            for (int m = 0; m < mid_c_; ++m) {
                                acc[m] += v0 * w0[m] + v1 * w1[m] + v2 * w2[m] + v3 * w3[m];
                            }
#endif
                        }
                    }
                } else if (ep63 == 4) {
                    for (int q = 0; q < f63.c; ++q) {
                        const float* px = f63_r[q] + dx * 4;
                        const float v0 = px[0], v1 = px[1], v2 = px[2], v3 = px[3];
                        const float* w0 = wf3t + size_t(q * 4 + 0) * size_t(mid_c_);
                        const float* w1 = wf3t + size_t(q * 4 + 1) * size_t(mid_c_);
                        const float* w2 = wf3t + size_t(q * 4 + 2) * size_t(mid_c_);
                        const float* w3 = wf3t + size_t(q * 4 + 3) * size_t(mid_c_);
#ifdef __wasm_simd128__
                        const v128_t vv0 = wasm_f32x4_splat(v0);
                        const v128_t vv1 = wasm_f32x4_splat(v1);
                        const v128_t vv2 = wasm_f32x4_splat(v2);
                        const v128_t vv3 = wasm_f32x4_splat(v3);
                        for (int m = 0; m < mid_c_; m += 4) {
                            v128_t a = wasm_v128_load(acc + m);
                            a = swimmable_simd::fmadd_f32x4(vv0, wasm_v128_load(w0 + m), a);
                            a = swimmable_simd::fmadd_f32x4(vv1, wasm_v128_load(w1 + m), a);
                            a = swimmable_simd::fmadd_f32x4(vv2, wasm_v128_load(w2 + m), a);
                            a = swimmable_simd::fmadd_f32x4(vv3, wasm_v128_load(w3 + m), a);
                            wasm_v128_store(acc + m, a);
                        }
#elif defined(__AVX2__)
                        const __m256 vv0 = _mm256_set1_ps(v0);
                        const __m256 vv1 = _mm256_set1_ps(v1);
                        const __m256 vv2 = _mm256_set1_ps(v2);
                        const __m256 vv3 = _mm256_set1_ps(v3);
                        for (int m = 0; m < mid_c_; m += 8) {
                            __m256 a = _mm256_load_ps(acc + m);
                            a = swimmable_simd::fmadd256_ps(vv0, _mm256_loadu_ps(w0 + m), a);
                            a = swimmable_simd::fmadd256_ps(vv1, _mm256_loadu_ps(w1 + m), a);
                            a = swimmable_simd::fmadd256_ps(vv2, _mm256_loadu_ps(w2 + m), a);
                            a = swimmable_simd::fmadd256_ps(vv3, _mm256_loadu_ps(w3 + m), a);
                            _mm256_store_ps(acc + m, a);
                        }
#else
                        for (int m = 0; m < mid_c_; ++m) {
                            acc[m] += v0 * w0[m] + v1 * w1[m] + v2 * w2[m] + v3 * w3[m];
                        }
#endif
                    }
                } else {
                    for (int q = 0; q < f63.c; ++q) {
                        const float v = f63_r[q][dx];
                        const float* wq = wf3t + size_t(q) * size_t(mid_c_);
#ifdef __wasm_simd128__
                        const v128_t vv = wasm_f32x4_splat(v);
                        for (int m = 0; m < mid_c_; m += 4) {
                            v128_t a = wasm_v128_load(acc + m);
                            a = swimmable_simd::fmadd_f32x4(vv, wasm_v128_load(wq + m), a);
                            wasm_v128_store(acc + m, a);
                        }
#elif defined(__AVX2__)
                        const __m256 vv = _mm256_set1_ps(v);
                        for (int m = 0; m < mid_c_; m += 8) {
                            __m256 a = _mm256_load_ps(acc + m);
                            a = swimmable_simd::fmadd256_ps(vv, _mm256_loadu_ps(wq + m), a);
                            _mm256_store_ps(acc + m, a);
                        }
#else
                        for (int m = 0; m < mid_c_; ++m) acc[m] += v * wq[m];
#endif
                    }
                }

                add_branch_row(acc, f2_r0, f2_r1, f2.c, ep2, fy2_0, fy2_1, tab2.x0[dx], tab2.x1[dx], tab2.ax[dx]);
                if (preinterp_f1) {
                    add_preinterp_row(acc, v1_row, tab1.x0[dx] / ep1, tab1.x1[dx] / ep1, tab1.ax[dx]);
                } else {
                    add_branch_row(acc, f1_r0, f1_r1, f1.c, ep1, fy1_0, fy1_1, tab1.x0[dx], tab1.x1[dx], tab1.ax[dx]);
                }
                if (preinterp_f0) {
                    add_preinterp_row(acc, v0_row, tab0.x0[dx] / ep0, tab0.x1[dx] / ep0, tab0.ax[dx]);
                } else {
                    add_branch_row(acc, f0_r0, f0_r1, f0.c, ep0, fy0_0, fy0_1, tab0.x0[dx], tab0.x1[dx], tab0.ax[dx]);
                }

                float s0 = b44_0, s1 = b44_1;
#ifdef __wasm_simd128__
                const v128_t vzero = wasm_f32x4_splat(0.f);
                v128_t vs0 = vzero, vs1 = vzero;
                for (int m = 0; m < mid_c_; m += 4) {
                    const v128_t a = swimmable_simd::fmax_f32x4(wasm_v128_load(acc + m), vzero);
                    vs0 = swimmable_simd::fmadd_f32x4(a, wasm_v128_load(w44_0 + m), vs0);
                    vs1 = swimmable_simd::fmadd_f32x4(a, wasm_v128_load(w44_1 + m), vs1);
                }
                s0 += wasm_f32x4_extract_lane(vs0, 0) + wasm_f32x4_extract_lane(vs0, 1) +
                      wasm_f32x4_extract_lane(vs0, 2) + wasm_f32x4_extract_lane(vs0, 3);
                s1 += wasm_f32x4_extract_lane(vs1, 0) + wasm_f32x4_extract_lane(vs1, 1) +
                      wasm_f32x4_extract_lane(vs1, 2) + wasm_f32x4_extract_lane(vs1, 3);
#elif defined(__AVX2__)
                const __m256 vzero = _mm256_setzero_ps();
                __m256 vs0 = vzero, vs1 = vzero;
                for (int m = 0; m < mid_c_; m += 8) {
                    const __m256 a = _mm256_max_ps(_mm256_load_ps(acc + m), vzero);
                    vs0 = swimmable_simd::fmadd256_ps(a, _mm256_loadu_ps(w44_0 + m), vs0);
                    vs1 = swimmable_simd::fmadd256_ps(a, _mm256_loadu_ps(w44_1 + m), vs1);
                }
                s0 += swimmable_simd::hsum256_ps(vs0);
                s1 += swimmable_simd::hsum256_ps(vs1);
#else
                for (int m = 0; m < mid_c_; ++m) {
                    const float a = acc[m] > 0.f ? acc[m] : 0.f;
                    s0 += a * w44_0[m];
                    s1 += a * w44_1[m];
                }
#endif
                const int idx = dy * dw + dx;
                out_ch0[idx] = s0;
                out_ch1[idx] = s1;
            }
                }
            }
        }
        return 0;
    }
private:
    int mid_c_ = 256;
    int in_c_ = 32;
    int out_c_ = 2;
    ncnn::Mat w_f3_, b_f3_, w_44_, b_44_;
    std::vector<float> w_f3_t_;
};
DEFINE_LAYER_CREATOR(FusedTiledDecodeHead)

// In-place HWC 3x3 pad-1 depthwise conv + GELU directly on [C, H*W] Gemm output.
// Eliminates Permute -> Reshape -> ConvDW -> Reshape -> Permute -> GELU (saves 6.125 MiB peak + 4x transpose copies).
class ConvDW3x3GELU_HWC : public ncnn::Layer {
public:
    ConvDW3x3GELU_HWC() { one_blob_only = true; support_inplace = true; support_packing = false; }
    int load_param(const ncnn::ParamDict& pd) override {
        channels_ = pd.get(0, 128);
        side_ = pd.get(1, 112);
        return 0;
    }
    int load_model(const ncnn::ModelBin& mb) override {
        ncnn::Mat w = mb.load(channels_ * 9, 0);
        bias_ = mb.load(channels_, 1);
        if (w.empty() || bias_.empty()) return -100;
        // Transpose w[C, 9] -> w_t[9, C] for contiguous SIMD accumulation over channels
        w_t_.resize(size_t(9) * size_t(channels_));
        const float* wp = w;
        for (int c = 0; c < channels_; ++c) {
            for (int k = 0; k < 9; ++k) {
                w_t_[size_t(k) * size_t(channels_) + size_t(c)] = wp[size_t(c) * 9 + size_t(k)];
            }
        }
        return 0;
    }
    int forward_inplace(ncnn::Mat& blob, const ncnn::Option& opt) const override {
        const int C = channels_;
        const int S = side_;
        if (blob.dims != 2 || blob.w != C || blob.h != S * S || blob.elempack != 1) return -1;

        const int nT = std::max(1, std::min(opt.num_threads, S));
        const int row_stride = S * C;
        const float* wt = w_t_.data();
        const float* bp = bias_;

        // Pre-save top/bottom halo rows for each thread band so threads can write strictly in-place.
        std::vector<int> y_start(nT), y_end(nT);
        for (int t = 0; t < nT; ++t) {
            y_start[t] = (t * S) / nT;
            y_end[t] = ((t + 1) * S) / nT;
        }
        std::vector<std::vector<float>> top_halos(nT), bot_halos(nT);
        for (int t = 0; t < nT; ++t) {
            if (y_start[t] > 0) {
                const int hy = y_start[t] - 1;
                top_halos[t].resize(row_stride);
                std::memcpy(top_halos[t].data(), blob.row(hy * S), size_t(row_stride) * sizeof(float));
            }
            if (y_end[t] < S) {
                const int hy = y_end[t];
                bot_halos[t].resize(row_stride);
                std::memcpy(bot_halos[t].data(), blob.row(hy * S), size_t(row_stride) * sizeof(float));
            }
        }

#ifdef __wasm_simd128__
        auto gelu_f32x4 = [](v128_t x) -> v128_t {
            // Exact FP32 GELU(x) = 0.5 * x * erfc(-x / sqrt(2)) via Abramowitz-Stegun 7.1.26 (max err 1.5e-7)
            // Estrin's scheme for parallel FMA evaluation + relaxed SIMD FMA/max/trunc when enabled.
            const v128_t c_zero = wasm_f32x4_splat(0.0f);
            const v128_t c_half = wasm_f32x4_splat(0.5f);
            const v128_t c_1 = wasm_f32x4_splat(1.0f);
            const v128_t z = wasm_f32x4_mul(wasm_f32x4_abs(x), wasm_f32x4_splat(0.7071067811865475f));
            const v128_t t = wasm_f32x4_div(c_1, swimmable_simd::fmadd_f32x4(wasm_f32x4_splat(0.3275911f), z, c_1));
            const v128_t t2 = wasm_f32x4_mul(t, t);
            const v128_t p01 = swimmable_simd::fmadd_f32x4(wasm_f32x4_splat(-0.284496736f), t, wasm_f32x4_splat(0.254829592f));
            const v128_t p23 = swimmable_simd::fmadd_f32x4(wasm_f32x4_splat(-1.453152027f), t, wasm_f32x4_splat(1.421413741f));
            const v128_t p234 = swimmable_simd::fmadd_f32x4(wasm_f32x4_splat(1.061405429f), t2, p23);
            const v128_t poly = wasm_f32x4_mul(t, swimmable_simd::fmadd_f32x4(p234, t2, p01));
            // u = -z*z, clamped to [-88, 0]
            const v128_t u = swimmable_simd::fmax_f32x4(wasm_f32x4_neg(wasm_f32x4_mul(z, z)), wasm_f32x4_splat(-88.0f));
            const v128_t inv_ln2 = wasm_f32x4_splat(1.4426950408889634f);
            const v128_t ln2_hi = wasm_f32x4_splat(-0.693359375f);
            const v128_t ln2_lo = wasm_f32x4_splat(2.12194440e-4f);
            const v128_t nf = wasm_f32x4_nearest(wasm_f32x4_mul(u, inv_ln2));
            const v128_t r = swimmable_simd::fmadd_f32x4(nf, ln2_lo, swimmable_simd::fmadd_f32x4(nf, ln2_hi, u));
            const v128_t r2 = wasm_f32x4_mul(r, r);
            const v128_t r4 = wasm_f32x4_mul(r2, r2);
            const v128_t q01 = swimmable_simd::fmadd_f32x4(wasm_f32x4_splat(1.6666665459e-1f), r, wasm_f32x4_splat(5.0000001201e-1f));
            const v128_t q23 = swimmable_simd::fmadd_f32x4(wasm_f32x4_splat(8.3334519073e-3f), r, wasm_f32x4_splat(4.1665795894e-2f));
            const v128_t q45 = swimmable_simd::fmadd_f32x4(wasm_f32x4_splat(1.9875691500e-4f), r, wasm_f32x4_splat(1.3981999507e-3f));
            const v128_t q03 = swimmable_simd::fmadd_f32x4(q23, r2, q01);
            const v128_t ep = swimmable_simd::fmadd_f32x4(swimmable_simd::fmadd_f32x4(q45, r4, q03), r2, wasm_f32x4_add(r, c_1));
            const v128_t ni = swimmable_simd::trunc_i32x4(nf);
            const v128_t pow2n = wasm_i32x4_shl(wasm_i32x4_add(ni, wasm_i32x4_splat(127)), 23);
            const v128_t erfc_abs = wasm_f32x4_mul(poly, wasm_f32x4_mul(ep, pow2n));
            const v128_t half_x_erfc = wasm_f32x4_mul(wasm_f32x4_mul(c_half, x), erfc_abs);
            const v128_t pos_mask = wasm_f32x4_ge(x, c_zero);
            return wasm_v128_bitselect(wasm_f32x4_sub(x, half_x_erfc), half_x_erfc, pos_mask);
        };
#elif defined(__AVX2__)
        auto gelu_f32x8 = [](__m256 x) -> __m256 {
            const __m256 c_zero = _mm256_setzero_ps();
            const __m256 c_half = _mm256_set1_ps(0.5f);
            const __m256 c_1 = _mm256_set1_ps(1.0f);
            const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
            const __m256 z = _mm256_mul_ps(_mm256_and_ps(x, abs_mask), _mm256_set1_ps(0.7071067811865475f));
            // 23-bit exact reciprocal via rcp + 1 Newton-Raphson step (~3x higher throughput than vdivps)
            const __m256 d = swimmable_simd::fmadd256_ps(_mm256_set1_ps(0.3275911f), z, c_1);
            const __m256 rcp = _mm256_rcp_ps(d);
            const __m256 t = _mm256_mul_ps(rcp, swimmable_simd::fnmadd256_ps(d, rcp, _mm256_set1_ps(2.0f)));
            const __m256 t2 = _mm256_mul_ps(t, t);
            const __m256 p01 = swimmable_simd::fmadd256_ps(_mm256_set1_ps(-0.284496736f), t, _mm256_set1_ps(0.254829592f));
            const __m256 p23 = swimmable_simd::fmadd256_ps(_mm256_set1_ps(-1.453152027f), t, _mm256_set1_ps(1.421413741f));
            const __m256 p234 = swimmable_simd::fmadd256_ps(_mm256_set1_ps(1.061405429f), t2, p23);
            const __m256 poly = _mm256_mul_ps(t, swimmable_simd::fmadd256_ps(p234, t2, p01));
            const __m256 neg_z2 = _mm256_sub_ps(c_zero, _mm256_mul_ps(z, z));
            const __m256 u = _mm256_max_ps(neg_z2, _mm256_set1_ps(-88.0f));
            const __m256 inv_ln2 = _mm256_set1_ps(1.4426950408889634f);
            const __m256 ln2_hi = _mm256_set1_ps(-0.693359375f);
            const __m256 ln2_lo = _mm256_set1_ps(2.12194440e-4f);
            const __m256 nf = _mm256_round_ps(_mm256_mul_ps(u, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            const __m256 r = swimmable_simd::fmadd256_ps(nf, ln2_lo, swimmable_simd::fmadd256_ps(nf, ln2_hi, u));
            const __m256 r2 = _mm256_mul_ps(r, r);
            const __m256 r4 = _mm256_mul_ps(r2, r2);
            const __m256 q01 = swimmable_simd::fmadd256_ps(_mm256_set1_ps(1.6666665459e-1f), r, _mm256_set1_ps(5.0000001201e-1f));
            const __m256 q23 = swimmable_simd::fmadd256_ps(_mm256_set1_ps(8.3334519073e-3f), r, _mm256_set1_ps(4.1665795894e-2f));
            const __m256 q45 = swimmable_simd::fmadd256_ps(_mm256_set1_ps(1.9875691500e-4f), r, _mm256_set1_ps(1.3981999507e-3f));
            const __m256 q03 = swimmable_simd::fmadd256_ps(q23, r2, q01);
            const __m256 ep = swimmable_simd::fmadd256_ps(swimmable_simd::fmadd256_ps(q45, r4, q03), r2, _mm256_add_ps(r, c_1));
            const __m256i ni = _mm256_cvtps_epi32(nf);
            const __m256 pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ni, _mm256_set1_epi32(127)), 23));
            const __m256 erfc_abs = _mm256_mul_ps(poly, _mm256_mul_ps(ep, pow2n));
            const __m256 half_x_erfc = _mm256_mul_ps(_mm256_mul_ps(c_half, x), erfc_abs);
            const __m256 pos_mask = _mm256_cmp_ps(x, c_zero, _CMP_GE_OQ);
            return _mm256_blendv_ps(half_x_erfc, _mm256_sub_ps(x, half_x_erfc), pos_mask);
        };
#endif

        #pragma omp parallel for num_threads(nT)
        for (int t = 0; t < nT; ++t) {
            const int ys = y_start[t], ye = y_end[t];
            std::vector<float> prev_row(row_stride);
            std::vector<float> curr_row(row_stride);
            std::vector<float> next_row(row_stride);

            if (ys > 0) std::memcpy(prev_row.data(), top_halos[t].data(), size_t(row_stride) * sizeof(float));
            std::memcpy(curr_row.data(), blob.row(ys * S), size_t(row_stride) * sizeof(float));

            for (int y = ys; y < ye; ++y) {
                const bool has_top = (y > 0);
                const bool has_bot = (y + 1 < S);
                if (has_bot) {
                    if (y + 1 == ye) std::memcpy(next_row.data(), bot_halos[t].data(), size_t(row_stride) * sizeof(float));
                    else std::memcpy(next_row.data(), blob.row((y + 1) * S), size_t(row_stride) * sizeof(float));
                }

                const float* r_top = has_top ? prev_row.data() : nullptr;
                const float* r_mid = curr_row.data();
                const float* r_bot = has_bot ? next_row.data() : nullptr;

                auto eval_border_px = [&](int x) {
                    float* out = blob.row(y * S + x);
                    const float* srcs[9];
                    const float* wks[9];
                    int ntaps = 0;
                    const float* rlist[3] = {r_top, r_mid, r_bot};
                    for (int ky = 0; ky < 3; ++ky) {
                        const float* r = rlist[ky];
                        if (!r) continue;
                        for (int kx = 0; kx < 3; ++kx) {
                            const int ix = x + kx - 1;
                            if (ix < 0 || ix >= S) continue;
                            srcs[ntaps] = r + size_t(ix) * C;
                            wks[ntaps] = wt + size_t(ky * 3 + kx) * C;
                            ++ntaps;
                        }
                    }

                    int c = 0;
#ifdef __wasm_simd128__
                    for (; c + 3 < C; c += 4) {
                        v128_t acc = wasm_v128_load(bp + c);
                        for (int k = 0; k < ntaps; ++k) {
                            acc = swimmable_simd::fmadd_f32x4(wasm_v128_load(srcs[k] + c), wasm_v128_load(wks[k] + c), acc);
                        }
                        wasm_v128_store(out + c, gelu_f32x4(acc));
                    }
#elif defined(__AVX2__)
                    for (; c + 7 < C; c += 8) {
                        __m256 acc = _mm256_loadu_ps(bp + c);
                        for (int k = 0; k < ntaps; ++k) {
                            acc = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(srcs[k] + c), _mm256_loadu_ps(wks[k] + c), acc);
                        }
                        _mm256_storeu_ps(out + c, gelu_f32x8(acc));
                    }
#endif
                    for (; c < C; ++c) {
                        float v = bp[c];
                        for (int k = 0; k < ntaps; ++k) v += srcs[k][c] * wks[k][c];
                        out[c] = 0.5f * v * std::erfc(-0.70710678f * v);
                    }
                };

                if (has_top && has_bot && S >= 3) {
                    eval_border_px(0);
                    const float* w0 = wt + size_t(0) * C;
                    const float* w1 = wt + size_t(1) * C;
                    const float* w2 = wt + size_t(2) * C;
                    const float* w3 = wt + size_t(3) * C;
                    const float* w4 = wt + size_t(4) * C;
                    const float* w5 = wt + size_t(5) * C;
                    const float* w6 = wt + size_t(6) * C;
                    const float* w7 = wt + size_t(7) * C;
                    const float* w8 = wt + size_t(8) * C;
                    for (int x = 1; x < S - 1; ++x) {
                        float* out = blob.row(y * S + x);
                        const size_t off_l = size_t(x - 1) * C;
                        const size_t off_m = size_t(x) * C;
                        const size_t off_r = size_t(x + 1) * C;
                        const float* s0 = r_top + off_l; const float* s1 = r_top + off_m; const float* s2 = r_top + off_r;
                        const float* s3 = r_mid + off_l; const float* s4 = r_mid + off_m; const float* s5 = r_mid + off_r;
                        const float* s6 = r_bot + off_l; const float* s7 = r_bot + off_m; const float* s8 = r_bot + off_r;
                        int c = 0;
#ifdef __wasm_simd128__
                        for (; c + 7 < C; c += 8) {
                            v128_t a0 = wasm_v128_load(bp + c);
                            v128_t a1 = wasm_v128_load(bp + c + 4);
                            a0 = swimmable_simd::fmadd_f32x4(wasm_v128_load(s0 + c), wasm_v128_load(w0 + c), a0);
                            a1 = swimmable_simd::fmadd_f32x4(wasm_v128_load(s0 + c + 4), wasm_v128_load(w0 + c + 4), a1);
                            a0 = swimmable_simd::fmadd_f32x4(wasm_v128_load(s1 + c), wasm_v128_load(w1 + c), a0);
                            a1 = swimmable_simd::fmadd_f32x4(wasm_v128_load(s1 + c + 4), wasm_v128_load(w1 + c + 4), a1);
                            a0 = swimmable_simd::fmadd_f32x4(wasm_v128_load(s2 + c), wasm_v128_load(w2 + c), a0);
                            a1 = swimmable_simd::fmadd_f32x4(wasm_v128_load(s2 + c + 4), wasm_v128_load(w2 + c + 4), a1);
                            a0 = swimmable_simd::fmadd_f32x4(wasm_v128_load(s3 + c), wasm_v128_load(w3 + c), a0);
                            a1 = swimmable_simd::fmadd_f32x4(wasm_v128_load(s3 + c + 4), wasm_v128_load(w3 + c + 4), a1);
                            a0 = swimmable_simd::fmadd_f32x4(wasm_v128_load(s4 + c), wasm_v128_load(w4 + c), a0);
                            a1 = swimmable_simd::fmadd_f32x4(wasm_v128_load(s4 + c + 4), wasm_v128_load(w4 + c + 4), a1);
                            a0 = swimmable_simd::fmadd_f32x4(wasm_v128_load(s5 + c), wasm_v128_load(w5 + c), a0);
                            a1 = swimmable_simd::fmadd_f32x4(wasm_v128_load(s5 + c + 4), wasm_v128_load(w5 + c + 4), a1);
                            a0 = swimmable_simd::fmadd_f32x4(wasm_v128_load(s6 + c), wasm_v128_load(w6 + c), a0);
                            a1 = swimmable_simd::fmadd_f32x4(wasm_v128_load(s6 + c + 4), wasm_v128_load(w6 + c + 4), a1);
                            a0 = swimmable_simd::fmadd_f32x4(wasm_v128_load(s7 + c), wasm_v128_load(w7 + c), a0);
                            a1 = swimmable_simd::fmadd_f32x4(wasm_v128_load(s7 + c + 4), wasm_v128_load(w7 + c + 4), a1);
                            a0 = swimmable_simd::fmadd_f32x4(wasm_v128_load(s8 + c), wasm_v128_load(w8 + c), a0);
                            a1 = swimmable_simd::fmadd_f32x4(wasm_v128_load(s8 + c + 4), wasm_v128_load(w8 + c + 4), a1);
                            wasm_v128_store(out + c, gelu_f32x4(a0));
                            wasm_v128_store(out + c + 4, gelu_f32x4(a1));
                        }
                        for (; c + 3 < C; c += 4) {
                            v128_t a0 = wasm_v128_load(bp + c);
                            a0 = swimmable_simd::fmadd_f32x4(wasm_v128_load(s0 + c), wasm_v128_load(w0 + c), a0);
                            a0 = swimmable_simd::fmadd_f32x4(wasm_v128_load(s1 + c), wasm_v128_load(w1 + c), a0);
                            a0 = swimmable_simd::fmadd_f32x4(wasm_v128_load(s2 + c), wasm_v128_load(w2 + c), a0);
                            a0 = swimmable_simd::fmadd_f32x4(wasm_v128_load(s3 + c), wasm_v128_load(w3 + c), a0);
                            a0 = swimmable_simd::fmadd_f32x4(wasm_v128_load(s4 + c), wasm_v128_load(w4 + c), a0);
                            a0 = swimmable_simd::fmadd_f32x4(wasm_v128_load(s5 + c), wasm_v128_load(w5 + c), a0);
                            a0 = swimmable_simd::fmadd_f32x4(wasm_v128_load(s6 + c), wasm_v128_load(w6 + c), a0);
                            a0 = swimmable_simd::fmadd_f32x4(wasm_v128_load(s7 + c), wasm_v128_load(w7 + c), a0);
                            a0 = swimmable_simd::fmadd_f32x4(wasm_v128_load(s8 + c), wasm_v128_load(w8 + c), a0);
                            wasm_v128_store(out + c, gelu_f32x4(a0));
                        }
#elif defined(__AVX2__)
                        for (; c + 15 < C; c += 16) {
                            __m256 a0 = _mm256_loadu_ps(bp + c);
                            __m256 a1 = _mm256_loadu_ps(bp + c + 8);
                            a0 = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(s0 + c), _mm256_loadu_ps(w0 + c), a0);
                            a1 = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(s0 + c + 8), _mm256_loadu_ps(w0 + c + 8), a1);
                            a0 = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(s1 + c), _mm256_loadu_ps(w1 + c), a0);
                            a1 = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(s1 + c + 8), _mm256_loadu_ps(w1 + c + 8), a1);
                            a0 = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(s2 + c), _mm256_loadu_ps(w2 + c), a0);
                            a1 = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(s2 + c + 8), _mm256_loadu_ps(w2 + c + 8), a1);
                            a0 = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(s3 + c), _mm256_loadu_ps(w3 + c), a0);
                            a1 = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(s3 + c + 8), _mm256_loadu_ps(w3 + c + 8), a1);
                            a0 = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(s4 + c), _mm256_loadu_ps(w4 + c), a0);
                            a1 = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(s4 + c + 8), _mm256_loadu_ps(w4 + c + 8), a1);
                            a0 = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(s5 + c), _mm256_loadu_ps(w5 + c), a0);
                            a1 = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(s5 + c + 8), _mm256_loadu_ps(w5 + c + 8), a1);
                            a0 = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(s6 + c), _mm256_loadu_ps(w6 + c), a0);
                            a1 = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(s6 + c + 8), _mm256_loadu_ps(w6 + c + 8), a1);
                            a0 = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(s7 + c), _mm256_loadu_ps(w7 + c), a0);
                            a1 = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(s7 + c + 8), _mm256_loadu_ps(w7 + c + 8), a1);
                            a0 = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(s8 + c), _mm256_loadu_ps(w8 + c), a0);
                            a1 = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(s8 + c + 8), _mm256_loadu_ps(w8 + c + 8), a1);
                            _mm256_storeu_ps(out + c, gelu_f32x8(a0));
                            _mm256_storeu_ps(out + c + 8, gelu_f32x8(a1));
                        }
                        for (; c + 7 < C; c += 8) {
                            __m256 a0 = _mm256_loadu_ps(bp + c);
                            a0 = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(s0 + c), _mm256_loadu_ps(w0 + c), a0);
                            a0 = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(s1 + c), _mm256_loadu_ps(w1 + c), a0);
                            a0 = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(s2 + c), _mm256_loadu_ps(w2 + c), a0);
                            a0 = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(s3 + c), _mm256_loadu_ps(w3 + c), a0);
                            a0 = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(s4 + c), _mm256_loadu_ps(w4 + c), a0);
                            a0 = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(s5 + c), _mm256_loadu_ps(w5 + c), a0);
                            a0 = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(s6 + c), _mm256_loadu_ps(w6 + c), a0);
                            a0 = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(s7 + c), _mm256_loadu_ps(w7 + c), a0);
                            a0 = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(s8 + c), _mm256_loadu_ps(w8 + c), a0);
                            _mm256_storeu_ps(out + c, gelu_f32x8(a0));
                        }
#endif
                        for (; c < C; ++c) {
                            float v = bp[c] + s0[c]*w0[c] + s1[c]*w1[c] + s2[c]*w2[c] +
                                      s3[c]*w3[c] + s4[c]*w4[c] + s5[c]*w5[c] +
                                      s6[c]*w6[c] + s7[c]*w7[c] + s8[c]*w8[c];
                            out[c] = 0.5f * v * std::erfc(-0.70710678f * v);
                        }
                    }
                    eval_border_px(S - 1);
                } else {
                    for (int x = 0; x < S; ++x) eval_border_px(x);
                }
                prev_row.swap(curr_row);
                if (has_bot) curr_row.swap(next_row);
            }
        }
        return 0;
    }
private:
    int channels_ = 128;
    int side_ = 112;
    ncnn::Mat bias_;
    std::vector<float> w_t_;
};
DEFINE_LAYER_CREATOR(ConvDW3x3GELU_HWC)

// Fused HWC Spatial-Reduction non-overlapping kxk stride-k Conv + LayerNorm:
// Replaces Permute -> Reshape -> Conv(k, s=k) -> Reshape -> Permute -> LayerNorm directly on [C, S*S] HWC input.
// Eliminates 12 Permutes, 12 Reshapes, and 6 im2col workspaces across SegFormer Stages 1-3 with 0.000000 drift.
class SRConvLN_HWC : public ncnn::Layer {
public:
    SRConvLN_HWC() { one_blob_only = true; support_packing = false; }
    int load_param(const ncnn::ParamDict& pd) override {
        channels_ = pd.get(0, 32);
        side_ = pd.get(1, 112);
        k_ = pd.get(2, 8);
        eps_ = pd.get(3, 1e-5f);
        return 0;
    }
    int load_model(const ncnn::ModelBin& mb) override {
        const int K = k_ * k_ * channels_;
        ncnn::Mat w = mb.load(channels_ * K, 0);
        bias_ = mb.load(channels_, 1);
        gamma_ = mb.load(channels_, 1);
        beta_ = mb.load(channels_, 1);
        if (w.empty() || bias_.empty() || gamma_.empty() || beta_.empty()) return -100;
        // Transpose W[oc, ic, ky, kx] -> W_hwc[oc, ky, kx, ic] for contiguous SIMD128 dot product with HWC patch
        w_hwc_.resize(size_t(channels_) * size_t(K));
        const float* wp = w;
        const int kk = k_ * k_;
        for (int oc = 0; oc < channels_; ++oc) {
            float* dst = w_hwc_.data() + size_t(oc) * size_t(K);
            for (int ic = 0; ic < channels_; ++ic) {
                const float* src = wp + (size_t(oc) * size_t(channels_) + size_t(ic)) * size_t(kk);
                for (int p = 0; p < kk; ++p) {
                    dst[size_t(p) * size_t(channels_) + size_t(ic)] = src[p];
                }
            }
        }
        return 0;
    }
    int forward(const ncnn::Mat& bottom_blob, ncnn::Mat& top_blob, const ncnn::Option& opt) const override {
        const int C = channels_;
        const int S = side_;
        const int k = k_;
        if (bottom_blob.dims != 2 || bottom_blob.w != C || bottom_blob.h != S * S || bottom_blob.elempack != 1)
            return -1;
        const int out_s = S / k;
        const int num_tok = out_s * out_s;
        const int K = k * k * C;
        top_blob.create(C, num_tok, 4u, opt.blob_allocator);
        if (top_blob.empty()) return -100;

        const float* whwc = w_hwc_.data();
        const float* bp = bias_;
        const float* gp = gamma_;
        const float* btp = beta_;
        const float eps = eps_;

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int tok = 0; tok < num_tok; ++tok) {
            const int oy = tok / out_s;
            const int ox = tok % out_s;
            alignas(32) float patch[2048];
            for (int ky = 0; ky < k; ++ky) {
                const float* srow = bottom_blob.row((oy * k + ky) * S + ox * k);
                std::memcpy(patch + size_t(ky) * size_t(k * C), srow, size_t(k * C) * sizeof(float));
            }

            alignas(32) float outv[160];
            int oc = 0;
#ifdef __wasm_simd128__
            for (; oc + 3 < C; oc += 4) {
                const float* w0 = whwc + size_t(oc + 0) * size_t(K);
                const float* w1 = whwc + size_t(oc + 1) * size_t(K);
                const float* w2 = whwc + size_t(oc + 2) * size_t(K);
                const float* w3 = whwc + size_t(oc + 3) * size_t(K);
                v128_t a0 = wasm_f32x4_splat(0.f);
                v128_t a1 = wasm_f32x4_splat(0.f);
                v128_t a2 = wasm_f32x4_splat(0.f);
                v128_t a3 = wasm_f32x4_splat(0.f);
                for (int i = 0; i < K; i += 4) {
                    const v128_t vp = wasm_v128_load(patch + i);
                    a0 = swimmable_simd::fmadd_f32x4(vp, wasm_v128_load(w0 + i), a0);
                    a1 = swimmable_simd::fmadd_f32x4(vp, wasm_v128_load(w1 + i), a1);
                    a2 = swimmable_simd::fmadd_f32x4(vp, wasm_v128_load(w2 + i), a2);
                    a3 = swimmable_simd::fmadd_f32x4(vp, wasm_v128_load(w3 + i), a3);
                }
                auto hsum = [](v128_t v) -> float {
                    return wasm_f32x4_extract_lane(v, 0) + wasm_f32x4_extract_lane(v, 1) +
                           wasm_f32x4_extract_lane(v, 2) + wasm_f32x4_extract_lane(v, 3);
                };
                outv[oc + 0] = bp[oc + 0] + hsum(a0);
                outv[oc + 1] = bp[oc + 1] + hsum(a1);
                outv[oc + 2] = bp[oc + 2] + hsum(a2);
                outv[oc + 3] = bp[oc + 3] + hsum(a3);
            }
#elif defined(__AVX2__)
            for (; oc + 3 < C; oc += 4) {
                const float* w0 = whwc + size_t(oc + 0) * size_t(K);
                const float* w1 = whwc + size_t(oc + 1) * size_t(K);
                const float* w2 = whwc + size_t(oc + 2) * size_t(K);
                const float* w3 = whwc + size_t(oc + 3) * size_t(K);
                __m256 a0 = _mm256_setzero_ps();
                __m256 a1 = _mm256_setzero_ps();
                __m256 a2 = _mm256_setzero_ps();
                __m256 a3 = _mm256_setzero_ps();
                int i = 0;
                for (; i + 7 < K; i += 8) {
                    const __m256 vp = _mm256_load_ps(patch + i);
                    a0 = swimmable_simd::fmadd256_ps(vp, _mm256_loadu_ps(w0 + i), a0);
                    a1 = swimmable_simd::fmadd256_ps(vp, _mm256_loadu_ps(w1 + i), a1);
                    a2 = swimmable_simd::fmadd256_ps(vp, _mm256_loadu_ps(w2 + i), a2);
                    a3 = swimmable_simd::fmadd256_ps(vp, _mm256_loadu_ps(w3 + i), a3);
                }
                float s0 = bp[oc + 0] + swimmable_simd::hsum256_ps(a0);
                float s1 = bp[oc + 1] + swimmable_simd::hsum256_ps(a1);
                float s2 = bp[oc + 2] + swimmable_simd::hsum256_ps(a2);
                float s3 = bp[oc + 3] + swimmable_simd::hsum256_ps(a3);
                for (; i < K; ++i) {
                    const float p = patch[i];
                    s0 += p * w0[i]; s1 += p * w1[i]; s2 += p * w2[i]; s3 += p * w3[i];
                }
                outv[oc + 0] = s0;
                outv[oc + 1] = s1;
                outv[oc + 2] = s2;
                outv[oc + 3] = s3;
            }
#endif
            for (; oc < C; ++oc) {
                const float* w = whwc + size_t(oc) * size_t(K);
                float sum = bp[oc];
                for (int i = 0; i < K; ++i) sum += patch[i] * w[i];
                outv[oc] = sum;
            }

            // LayerNorm over C
            float mean = 0.f;
            for (int c = 0; c < C; ++c) mean += outv[c];
            mean /= float(C);
            float var = 0.f;
            for (int c = 0; c < C; ++c) {
                const float d = outv[c] - mean;
                var += d * d;
            }
            var /= float(C);
            const float inv_std = 1.f / std::sqrt(var + eps);
            float* dst = top_blob.row(tok);
            int c = 0;
#ifdef __wasm_simd128__
            const v128_t vmean = wasm_f32x4_splat(mean);
            const v128_t vinv = wasm_f32x4_splat(inv_std);
            for (; c + 3 < C; c += 4) {
                v128_t v = wasm_f32x4_mul(wasm_f32x4_sub(wasm_v128_load(outv + c), vmean), vinv);
                v = swimmable_simd::fmadd_f32x4(v, wasm_v128_load(gp + c), wasm_v128_load(btp + c));
                wasm_v128_store(dst + c, v);
            }
#elif defined(__AVX2__)
            const __m256 vmean = _mm256_set1_ps(mean);
            const __m256 vinv = _mm256_set1_ps(inv_std);
            for (; c + 7 < C; c += 8) {
                __m256 v = _mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(outv + c), vmean), vinv);
                v = swimmable_simd::fmadd256_ps(v, _mm256_loadu_ps(gp + c), _mm256_loadu_ps(btp + c));
                _mm256_storeu_ps(dst + c, v);
            }
#endif
            for (; c < C; ++c) {
                dst[c] = (outv[c] - mean) * inv_std * gp[c] + btp[c];
            }
        }
        return 0;
    }
private:
    int channels_ = 32;
    int side_ = 112;
    int k_ = 8;
    float eps_ = 1e-5f;
    ncnn::Mat bias_, gamma_, beta_;
    std::vector<float> w_hwc_;
};
DEFINE_LAYER_CREATOR(SRConvLN_HWC)

// In-place pack4/pack1-native Squeeze-and-Excitation block (GAP -> FC1 -> Swish -> FC2 -> Sigmoid -> Mul).
// Replaces 6 layers x 16 = 96 layers in EfficientNet regressor with 16 in-place layers and 0 .bin byte changes.
class SEBlockSwish : public ncnn::Layer {
public:
    SEBlockSwish() { one_blob_only = true; support_inplace = true; support_packing = true; }
    int load_param(const ncnn::ParamDict& pd) override {
        channels_ = pd.get(0, 32);
        mid_ = pd.get(1, 8);
        return 0;
    }
    int load_model(const ncnn::ModelBin& mb) override {
        w1_ = mb.load(mid_ * channels_, 0);
        b1_ = mb.load(mid_, 1);
        w2_ = mb.load(channels_ * mid_, 0);
        b2_ = mb.load(channels_, 1);
        if (w1_.empty() || b1_.empty() || w2_.empty() || b2_.empty()) return -100;
        return 0;
    }
    int forward_inplace(ncnn::Mat& blob, const ncnn::Option& opt) const override {
        const int ep = blob.elempack;
        if (blob.dims != 3 || (ep != 1 && ep != 4 && ep != 8)) return -1;
        const int C = blob.c * ep;
        if (C != channels_) return -1;
        const int hw = blob.w * blob.h;
        const float inv_hw = 1.f / float(hw);

        alignas(32) float gap[1280];
        if (ep == 8) {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < blob.c; ++q) {
                const float* p = blob.channel(q);
#ifdef __AVX2__
                __m256 acc = _mm256_setzero_ps();
                for (int i = 0; i < hw; ++i) {
                    acc = _mm256_add_ps(acc, _mm256_loadu_ps(p + i * 8));
                }
                acc = _mm256_mul_ps(acc, _mm256_set1_ps(inv_hw));
                _mm256_store_ps(gap + q * 8, acc);
#else
                float s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                for (int i = 0; i < hw; ++i) {
                    for (int l = 0; l < 8; ++l) s[l] += p[i * 8 + l];
                }
                for (int l = 0; l < 8; ++l) gap[q * 8 + l] = s[l] * inv_hw;
#endif
            }
        } else if (ep == 4) {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < blob.c; ++q) {
                const float* p = blob.channel(q);
#ifdef __wasm_simd128__
                v128_t acc = wasm_f32x4_splat(0.f);
                for (int i = 0; i < hw; ++i) {
                    acc = wasm_f32x4_add(acc, wasm_v128_load(p + i * 4));
                }
                acc = wasm_f32x4_mul(acc, wasm_f32x4_splat(inv_hw));
                wasm_v128_store(gap + q * 4, acc);
#elif defined(__AVX2__)
                __m128 acc = _mm_setzero_ps();
                for (int i = 0; i < hw; ++i) {
                    acc = _mm_add_ps(acc, _mm_loadu_ps(p + i * 4));
                }
                acc = _mm_mul_ps(acc, _mm_set1_ps(inv_hw));
                _mm_storeu_ps(gap + q * 4, acc);
#else
                float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
                for (int i = 0; i < hw; ++i) {
                    s0 += p[i * 4 + 0]; s1 += p[i * 4 + 1]; s2 += p[i * 4 + 2]; s3 += p[i * 4 + 3];
                }
                gap[q * 4 + 0] = s0 * inv_hw; gap[q * 4 + 1] = s1 * inv_hw;
                gap[q * 4 + 2] = s2 * inv_hw; gap[q * 4 + 3] = s3 * inv_hw;
#endif
            }
        } else {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < C; ++q) {
                const float* p = blob.channel(q);
                float s = 0.f;
                for (int i = 0; i < hw; ++i) s += p[i];
                gap[q] = s * inv_hw;
            }
        }

        // FC1 + Swish (C -> mid)
        alignas(32) float hidden[64];
        const float* w1p = w1_;
        const float* b1p = b1_;
        for (int m = 0; m < mid_; ++m) {
            const float* wm = w1p + size_t(m) * size_t(C);
            float sum = b1p[m];
            int c = 0;
#ifdef __wasm_simd128__
            v128_t acc = wasm_f32x4_splat(0.f);
            for (; c + 3 < C; c += 4) {
                acc = swimmable_simd::fmadd_f32x4(wasm_v128_load(gap + c), wasm_v128_load(wm + c), acc);
            }
            sum += wasm_f32x4_extract_lane(acc, 0) + wasm_f32x4_extract_lane(acc, 1) +
                   wasm_f32x4_extract_lane(acc, 2) + wasm_f32x4_extract_lane(acc, 3);
#elif defined(__AVX2__)
            __m256 acc = _mm256_setzero_ps();
            for (; c + 7 < C; c += 8) {
                acc = swimmable_simd::fmadd256_ps(_mm256_load_ps(gap + c), _mm256_loadu_ps(wm + c), acc);
            }
            sum += swimmable_simd::hsum256_ps(acc);
#endif
            for (; c < C; ++c) sum += gap[c] * wm[c];
            hidden[m] = sum / (1.f + std::exp(-sum));
        }

        // FC2 + Sigmoid (mid -> C)
        alignas(32) float scale[1280];
        const float* w2p = w2_;
        const float* b2p = b2_;
        for (int c = 0; c < C; ++c) {
            const float* wc = w2p + size_t(c) * size_t(mid_);
            float sum = b2p[c];
            int m = 0;
#ifdef __wasm_simd128__
            v128_t acc = wasm_f32x4_splat(0.f);
            for (; m + 3 < mid_; m += 4) {
                acc = swimmable_simd::fmadd_f32x4(wasm_v128_load(hidden + m), wasm_v128_load(wc + m), acc);
            }
            sum += wasm_f32x4_extract_lane(acc, 0) + wasm_f32x4_extract_lane(acc, 1) +
                   wasm_f32x4_extract_lane(acc, 2) + wasm_f32x4_extract_lane(acc, 3);
#elif defined(__AVX2__)
            __m256 acc = _mm256_setzero_ps();
            for (; m + 7 < mid_; m += 8) {
                acc = swimmable_simd::fmadd256_ps(_mm256_load_ps(hidden + m), _mm256_loadu_ps(wc + m), acc);
            }
            sum += swimmable_simd::hsum256_ps(acc);
#endif
            for (; m < mid_; ++m) sum += hidden[m] * wc[m];
            scale[c] = 1.f / (1.f + std::exp(-sum));
        }

        // In-place channel-wise multiply
        if (ep == 8) {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < blob.c; ++q) {
                float* p = blob.channel(q);
#ifdef __AVX2__
                const __m256 vs = _mm256_load_ps(scale + q * 8);
                for (int i = 0; i < hw; ++i) {
                    _mm256_storeu_ps(p + i * 8, _mm256_mul_ps(_mm256_loadu_ps(p + i * 8), vs));
                }
#else
                for (int i = 0; i < hw; ++i) {
                    for (int l = 0; l < 8; ++l) p[i * 8 + l] *= scale[q * 8 + l];
                }
#endif
            }
        } else if (ep == 4) {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < blob.c; ++q) {
                float* p = blob.channel(q);
#ifdef __wasm_simd128__
                const v128_t vs = wasm_v128_load(scale + q * 4);
                for (int i = 0; i < hw; ++i) {
                    wasm_v128_store(p + i * 4, wasm_f32x4_mul(wasm_v128_load(p + i * 4), vs));
                }
#elif defined(__AVX2__)
                const __m128 vs = _mm_loadu_ps(scale + q * 4);
                for (int i = 0; i < hw; ++i) {
                    _mm_storeu_ps(p + i * 4, _mm_mul_ps(_mm_loadu_ps(p + i * 4), vs));
                }
#else
                const float s0 = scale[q * 4 + 0], s1 = scale[q * 4 + 1], s2 = scale[q * 4 + 2], s3 = scale[q * 4 + 3];
                for (int i = 0; i < hw; ++i) {
                    p[i * 4 + 0] *= s0; p[i * 4 + 1] *= s1; p[i * 4 + 2] *= s2; p[i * 4 + 3] *= s3;
                }
#endif
            }
        } else {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < C; ++q) {
                float* p = blob.channel(q);
                const float s = scale[q];
                for (int i = 0; i < hw; ++i) p[i] *= s;
            }
        }
        return 0;
    }
private:
    int channels_ = 32;
    int mid_ = 8;
    ncnn::Mat w1_, b1_, w2_, b2_;
};
DEFINE_LAYER_CREATOR(SEBlockSwish)

// P31: Strip-tiled fused SegFormer MixFFN_HWC:
//   Gemm_up (C->H) + ConvDW3x3GELU_HWC (H, SxS) + Gemm_down (H->C) + ResidualAdd
// Eliminates both 6.42 MiB expanded intermediate blobs, ~92 MiB DRAM traffic/frame,
// all ConvDW halo copies, and 24 OpenMP barriers per frame.
class MixFFN_HWC : public ncnn::Layer {
public:
    MixFFN_HWC() { one_blob_only = false; support_inplace = false; support_packing = false; }
    int load_param(const ncnn::ParamDict& pd) override {
        c_in_ = pd.get(0, 32);
        c_hid_ = pd.get(1, 128);
        side_ = pd.get(2, 112);
        return 0;
    }
    int load_model(const ncnn::ModelBin& mb) override {
        ncnn::Mat w_up = mb.load(c_in_, c_hid_, 0);
        b_up_ = mb.load(c_hid_, 1, 0);
        ncnn::Mat w_dw = mb.load(c_hid_ * 9, 0);
        b_dw_ = mb.load(c_hid_, 1);
        ncnn::Mat w_down = mb.load(c_hid_, c_in_, 0);
        b_down_ = mb.load(c_in_, 1, 0);
        if (w_up.empty() || b_up_.empty() || w_dw.empty() || b_dw_.empty() || w_down.empty() || b_down_.empty())
            return -100;
        if ((c_in_ % kNB) != 0 || (c_hid_ % kNB) != 0) return -1;

        auto pack_w = [](const float* src, int rows, int cols, std::vector<WeightT>& dst_vec) {
            dst_vec.resize(size_t(rows) * size_t(cols));
            for (int ob = 0; ob < rows; ob += kNB) {
                WeightT* dst = dst_vec.data() + size_t(ob) * size_t(cols);
                for (int ic = 0; ic < cols; ++ic) {
                    for (int j = 0; j < kNB; ++j) {
                        const float v = src[size_t(ob + j) * size_t(cols) + size_t(ic)];
#if defined(__AVX2__) && defined(__F16C__)
                        dst[size_t(ic) * kNB + j] = uint16_t(_cvtss_sh(v, _MM_FROUND_TO_NEAREST_INT));
#else
                        dst[size_t(ic) * kNB + j] = v;
#endif
                    }
                }
            }
        };

        // Pack w_up[H, C] -> w_up_p_[H/NB, C, NB] (FP16 on AVX2+F16C, BF16 on Wasm SIMD128)
        pack_w(w_up, c_hid_, c_in_, w_up_p_);
        // Transpose w_dw[H, 9] -> w_dw_t_[9, H]
        w_dw_t_.resize(size_t(9) * size_t(c_hid_));
        const float* wd = w_dw;
        for (int h = 0; h < c_hid_; ++h) {
            for (int k = 0; k < 9; ++k) {
                w_dw_t_[size_t(k) * size_t(c_hid_) + size_t(h)] = wd[size_t(h) * 9 + size_t(k)];
            }
        }
        // Pack w_down[C, H] -> w_down_p_[C/NB, H, NB]
        pack_w(w_down, c_in_, c_hid_, w_down_p_);
        return 0;
    }

    int forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs, const ncnn::Option& opt) const override {
        if (bottom_blobs.size() != 2) return -1;
        const ncnn::Mat& in = bottom_blobs[0];
        const ncnn::Mat& res = bottom_blobs[1];
        const int C = c_in_, H = c_hid_, S = side_;
        if (in.dims != 2 || in.w != C || in.h != S * S || in.elempack != 1) return -1;
        if (res.dims != 2 || res.w != C || res.h != S * S || res.elempack != 1) return -1;

        ncnn::Mat& out = top_blobs[0];
        out.create(C, S * S, 4u, opt.blob_allocator);
        if (out.empty()) return -100;

        const float* in_ptr = in;
        const float* res_ptr = res;
        float* out_ptr = out;
        const WeightT* wup = w_up_p_.data();
        const float* bup = b_up_;
        const float* wdw = w_dw_t_.data();
        const float* bdw = b_dw_;
        const WeightT* wdn = w_down_p_.data();
        const float* bdn = b_down_;

        auto gemm_row = [](const float* src, const float* res_opt, float* dst, int np, int K, int N,
                           const WeightT* wp, const float* bp) {
            int p = 0;
#if defined(__AVX2__) && defined(__F16C__)
            for (; p + 3 < np; p += 4) {
                const float* s0 = src + size_t(p + 0) * K;
                const float* s1 = src + size_t(p + 1) * K;
                const float* s2 = src + size_t(p + 2) * K;
                const float* s3 = src + size_t(p + 3) * K;
                float* d0 = dst + size_t(p + 0) * N;
                float* d1 = dst + size_t(p + 1) * N;
                float* d2 = dst + size_t(p + 2) * N;
                float* d3 = dst + size_t(p + 3) * N;
                const float* r0 = res_opt ? res_opt + size_t(p + 0) * N : nullptr;
                const float* r1 = res_opt ? res_opt + size_t(p + 1) * N : nullptr;
                const float* r2 = res_opt ? res_opt + size_t(p + 2) * N : nullptr;
                const float* r3 = res_opt ? res_opt + size_t(p + 3) * N : nullptr;
                for (int ob = 0; ob < N; ob += 16) {
                    __m256 b0 = _mm256_loadu_ps(bp + ob + 0);
                    __m256 b1 = _mm256_loadu_ps(bp + ob + 8);
                    __m256 a00 = r0 ? _mm256_add_ps(b0, _mm256_loadu_ps(r0 + ob + 0)) : b0;
                    __m256 a01 = r0 ? _mm256_add_ps(b1, _mm256_loadu_ps(r0 + ob + 8)) : b1;
                    __m256 a10 = r1 ? _mm256_add_ps(b0, _mm256_loadu_ps(r1 + ob + 0)) : b0;
                    __m256 a11 = r1 ? _mm256_add_ps(b1, _mm256_loadu_ps(r1 + ob + 8)) : b1;
                    __m256 a20 = r2 ? _mm256_add_ps(b0, _mm256_loadu_ps(r2 + ob + 0)) : b0;
                    __m256 a21 = r2 ? _mm256_add_ps(b1, _mm256_loadu_ps(r2 + ob + 8)) : b1;
                    __m256 a30 = r3 ? _mm256_add_ps(b0, _mm256_loadu_ps(r3 + ob + 0)) : b0;
                    __m256 a31 = r3 ? _mm256_add_ps(b1, _mm256_loadu_ps(r3 + ob + 8)) : b1;
                    const uint16_t* w = wp + size_t(ob) * size_t(K);
                    for (int k = 0; k < K; ++k, w += 16) {
                        __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 0)));
                        __m256 w1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 8)));
                        __m256 v0 = _mm256_broadcast_ss(s0 + k);
                        __m256 v1 = _mm256_broadcast_ss(s1 + k);
                        __m256 v2 = _mm256_broadcast_ss(s2 + k);
                        __m256 v3 = _mm256_broadcast_ss(s3 + k);
                        a00 = swimmable_simd::fmadd256_ps(v0, w0, a00);
                        a01 = swimmable_simd::fmadd256_ps(v0, w1, a01);
                        a10 = swimmable_simd::fmadd256_ps(v1, w0, a10);
                        a11 = swimmable_simd::fmadd256_ps(v1, w1, a11);
                        a20 = swimmable_simd::fmadd256_ps(v2, w0, a20);
                        a21 = swimmable_simd::fmadd256_ps(v2, w1, a21);
                        a30 = swimmable_simd::fmadd256_ps(v3, w0, a30);
                        a31 = swimmable_simd::fmadd256_ps(v3, w1, a31);
                    }
                    _mm256_storeu_ps(d0 + ob + 0, a00); _mm256_storeu_ps(d0 + ob + 8, a01);
                    _mm256_storeu_ps(d1 + ob + 0, a10); _mm256_storeu_ps(d1 + ob + 8, a11);
                    _mm256_storeu_ps(d2 + ob + 0, a20); _mm256_storeu_ps(d2 + ob + 8, a21);
                    _mm256_storeu_ps(d3 + ob + 0, a30); _mm256_storeu_ps(d3 + ob + 8, a31);
                }
            }
            for (; p < np; ++p) {
                const float* s0 = src + size_t(p) * K;
                float* d0 = dst + size_t(p) * N;
                const float* r0 = res_opt ? res_opt + size_t(p) * N : nullptr;
                for (int ob = 0; ob < N; ob += 16) {
                    __m256 a0 = _mm256_loadu_ps(bp + ob + 0);
                    __m256 a1 = _mm256_loadu_ps(bp + ob + 8);
                    if (r0) {
                        a0 = _mm256_add_ps(a0, _mm256_loadu_ps(r0 + ob + 0));
                        a1 = _mm256_add_ps(a1, _mm256_loadu_ps(r0 + ob + 8));
                    }
                    const uint16_t* w = wp + size_t(ob) * size_t(K);
                    for (int k = 0; k < K; ++k, w += 16) {
                        __m256 v0 = _mm256_broadcast_ss(s0 + k);
                        a0 = swimmable_simd::fmadd256_ps(v0, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 0))), a0);
                        a1 = swimmable_simd::fmadd256_ps(v0, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 8))), a1);
                    }
                    _mm256_storeu_ps(d0 + ob + 0, a0); _mm256_storeu_ps(d0 + ob + 8, a1);
                }
            }
#elif defined(__wasm_simd128__)
            for (; p + 3 < np; p += 4) {
                const float* s0 = src + size_t(p + 0) * K;
                const float* s1 = src + size_t(p + 1) * K;
                const float* s2 = src + size_t(p + 2) * K;
                const float* s3 = src + size_t(p + 3) * K;
                float* d0 = dst + size_t(p + 0) * N;
                float* d1 = dst + size_t(p + 1) * N;
                float* d2 = dst + size_t(p + 2) * N;
                float* d3 = dst + size_t(p + 3) * N;
                const float* r0 = res_opt ? res_opt + size_t(p + 0) * N : nullptr;
                const float* r1 = res_opt ? res_opt + size_t(p + 1) * N : nullptr;
                const float* r2 = res_opt ? res_opt + size_t(p + 2) * N : nullptr;
                const float* r3 = res_opt ? res_opt + size_t(p + 3) * N : nullptr;
                for (int ob = 0; ob < N; ob += 8) {
                    v128_t b0 = wasm_v128_load(bp + ob + 0);
                    v128_t b1 = wasm_v128_load(bp + ob + 4);
                    v128_t a00 = r0 ? wasm_f32x4_add(b0, wasm_v128_load(r0 + ob + 0)) : b0;
                    v128_t a01 = r0 ? wasm_f32x4_add(b1, wasm_v128_load(r0 + ob + 4)) : b1;
                    v128_t a10 = r1 ? wasm_f32x4_add(b0, wasm_v128_load(r1 + ob + 0)) : b0;
                    v128_t a11 = r1 ? wasm_f32x4_add(b1, wasm_v128_load(r1 + ob + 4)) : b1;
                    v128_t a20 = r2 ? wasm_f32x4_add(b0, wasm_v128_load(r2 + ob + 0)) : b0;
                    v128_t a21 = r2 ? wasm_f32x4_add(b1, wasm_v128_load(r2 + ob + 4)) : b1;
                    v128_t a30 = r3 ? wasm_f32x4_add(b0, wasm_v128_load(r3 + ob + 0)) : b0;
                    v128_t a31 = r3 ? wasm_f32x4_add(b1, wasm_v128_load(r3 + ob + 4)) : b1;
                    const float* w = wp + size_t(ob) * size_t(K);
                    for (int k = 0; k < K; ++k, w += 8) {
                        v128_t w0 = wasm_v128_load(w + 0);
                        v128_t w1 = wasm_v128_load(w + 4);
                        v128_t v0 = wasm_v128_load32_splat(s0 + k);
                        v128_t v1 = wasm_v128_load32_splat(s1 + k);
                        v128_t v2 = wasm_v128_load32_splat(s2 + k);
                        v128_t v3 = wasm_v128_load32_splat(s3 + k);
                        a00 = swimmable_simd::fmadd_f32x4(v0, w0, a00);
                        a01 = swimmable_simd::fmadd_f32x4(v0, w1, a01);
                        a10 = swimmable_simd::fmadd_f32x4(v1, w0, a10);
                        a11 = swimmable_simd::fmadd_f32x4(v1, w1, a11);
                        a20 = swimmable_simd::fmadd_f32x4(v2, w0, a20);
                        a21 = swimmable_simd::fmadd_f32x4(v2, w1, a21);
                        a30 = swimmable_simd::fmadd_f32x4(v3, w0, a30);
                        a31 = swimmable_simd::fmadd_f32x4(v3, w1, a31);
                    }
                    wasm_v128_store(d0 + ob + 0, a00); wasm_v128_store(d0 + ob + 4, a01);
                    wasm_v128_store(d1 + ob + 0, a10); wasm_v128_store(d1 + ob + 4, a11);
                    wasm_v128_store(d2 + ob + 0, a20); wasm_v128_store(d2 + ob + 4, a21);
                    wasm_v128_store(d3 + ob + 0, a30); wasm_v128_store(d3 + ob + 4, a31);
                }
            }
            for (; p < np; ++p) {
                const float* s0 = src + size_t(p) * K;
                float* d0 = dst + size_t(p) * N;
                const float* r0 = res_opt ? res_opt + size_t(p) * N : nullptr;
                for (int ob = 0; ob < N; ob += 8) {
                    v128_t a0 = wasm_v128_load(bp + ob + 0);
                    v128_t a1 = wasm_v128_load(bp + ob + 4);
                    if (r0) {
                        a0 = wasm_f32x4_add(a0, wasm_v128_load(r0 + ob + 0));
                        a1 = wasm_f32x4_add(a1, wasm_v128_load(r0 + ob + 4));
                    }
                    const float* w = wp + size_t(ob) * size_t(K);
                    for (int k = 0; k < K; ++k, w += 8) {
                        v128_t v0 = wasm_v128_load32_splat(s0 + k);
                        a0 = swimmable_simd::fmadd_f32x4(v0, wasm_v128_load(w + 0), a0);
                        a1 = swimmable_simd::fmadd_f32x4(v0, wasm_v128_load(w + 4), a1);
                    }
                    wasm_v128_store(d0 + ob + 0, a0); wasm_v128_store(d0 + ob + 4, a1);
                }
            }
#else
            for (; p < np; ++p) {
                const float* s0 = src + size_t(p) * K;
                float* d0 = dst + size_t(p) * N;
                const float* r0 = res_opt ? res_opt + size_t(p) * N : nullptr;
                for (int ob = 0; ob < N; ob += kNB) {
                    float acc[kNB];
                    for (int j = 0; j < kNB; ++j) acc[j] = bp[ob + j] + (r0 ? r0[ob + j] : 0.f);
                    const WeightT* w = wp + size_t(ob) * size_t(K);
                    for (int k = 0; k < K; ++k, w += kNB) {
                        const float v = s0[k];
                        for (int j = 0; j < kNB; ++j) acc[j] += v * w[j];
                    }
                    for (int j = 0; j < kNB; ++j) d0[ob + j] = acc[j];
                }
            }
#endif
        };

#ifdef __wasm_simd128__
        auto gelu_f32x4 = [](v128_t x) -> v128_t {
            const v128_t c_zero = wasm_f32x4_splat(0.0f);
            const v128_t c_half = wasm_f32x4_splat(0.5f);
            const v128_t c_1 = wasm_f32x4_splat(1.0f);
            const v128_t z = wasm_f32x4_mul(wasm_f32x4_abs(x), wasm_f32x4_splat(0.7071067811865475f));
            const v128_t t = wasm_f32x4_div(c_1, swimmable_simd::fmadd_f32x4(wasm_f32x4_splat(0.3275911f), z, c_1));
            const v128_t t2 = wasm_f32x4_mul(t, t);
            const v128_t p01 = swimmable_simd::fmadd_f32x4(wasm_f32x4_splat(-0.284496736f), t, wasm_f32x4_splat(0.254829592f));
            const v128_t p23 = swimmable_simd::fmadd_f32x4(wasm_f32x4_splat(-1.453152027f), t, wasm_f32x4_splat(1.421413741f));
            const v128_t p234 = swimmable_simd::fmadd_f32x4(wasm_f32x4_splat(1.061405429f), t2, p23);
            const v128_t poly = wasm_f32x4_mul(t, swimmable_simd::fmadd_f32x4(p234, t2, p01));
            const v128_t u = swimmable_simd::fmax_f32x4(wasm_f32x4_neg(wasm_f32x4_mul(z, z)), wasm_f32x4_splat(-88.0f));
            const v128_t nf = wasm_f32x4_nearest(wasm_f32x4_mul(u, wasm_f32x4_splat(1.4426950408889634f)));
            const v128_t r = swimmable_simd::fmadd_f32x4(nf, wasm_f32x4_splat(2.12194440e-4f), swimmable_simd::fmadd_f32x4(nf, wasm_f32x4_splat(-0.693359375f), u));
            const v128_t r2 = wasm_f32x4_mul(r, r);
            const v128_t r4 = wasm_f32x4_mul(r2, r2);
            const v128_t q01 = swimmable_simd::fmadd_f32x4(wasm_f32x4_splat(1.6666665459e-1f), r, wasm_f32x4_splat(5.0000001201e-1f));
            const v128_t q23 = swimmable_simd::fmadd_f32x4(wasm_f32x4_splat(8.3334519073e-3f), r, wasm_f32x4_splat(4.1665795894e-2f));
            const v128_t q45 = swimmable_simd::fmadd_f32x4(wasm_f32x4_splat(1.9875691500e-4f), r, wasm_f32x4_splat(1.3981999507e-3f));
            const v128_t q03 = swimmable_simd::fmadd_f32x4(q23, r2, q01);
            const v128_t ep = swimmable_simd::fmadd_f32x4(swimmable_simd::fmadd_f32x4(q45, r4, q03), r2, wasm_f32x4_add(r, c_1));
            const v128_t pow2n = wasm_i32x4_shl(wasm_i32x4_add(swimmable_simd::trunc_i32x4(nf), wasm_i32x4_splat(127)), 23);
            const v128_t erfc_abs = wasm_f32x4_mul(poly, wasm_f32x4_mul(ep, pow2n));
            const v128_t half_x_erfc = wasm_f32x4_mul(wasm_f32x4_mul(c_half, x), erfc_abs);
            return wasm_v128_bitselect(wasm_f32x4_sub(x, half_x_erfc), half_x_erfc, wasm_f32x4_ge(x, c_zero));
        };
#elif defined(__AVX2__)
        auto gelu_f32x8 = [](__m256 x) -> __m256 {
            const __m256 c_zero = _mm256_setzero_ps();
            const __m256 c_half = _mm256_set1_ps(0.5f);
            const __m256 c_1 = _mm256_set1_ps(1.0f);
            const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
            const __m256 z = _mm256_mul_ps(_mm256_and_ps(x, abs_mask), _mm256_set1_ps(0.7071067811865475f));
            const __m256 d = swimmable_simd::fmadd256_ps(_mm256_set1_ps(0.3275911f), z, c_1);
            const __m256 rcp = _mm256_rcp_ps(d);
            const __m256 t = _mm256_mul_ps(rcp, swimmable_simd::fnmadd256_ps(d, rcp, _mm256_set1_ps(2.0f)));
            const __m256 t2 = _mm256_mul_ps(t, t);
            const __m256 p01 = swimmable_simd::fmadd256_ps(_mm256_set1_ps(-0.284496736f), t, _mm256_set1_ps(0.254829592f));
            const __m256 p23 = swimmable_simd::fmadd256_ps(_mm256_set1_ps(-1.453152027f), t, _mm256_set1_ps(1.421413741f));
            const __m256 p234 = swimmable_simd::fmadd256_ps(_mm256_set1_ps(1.061405429f), t2, p23);
            const __m256 poly = _mm256_mul_ps(t, swimmable_simd::fmadd256_ps(p234, t2, p01));
            const __m256 u = _mm256_max_ps(_mm256_sub_ps(c_zero, _mm256_mul_ps(z, z)), _mm256_set1_ps(-88.0f));
            const __m256 nf = _mm256_round_ps(_mm256_mul_ps(u, _mm256_set1_ps(1.4426950408889634f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            const __m256 r = swimmable_simd::fmadd256_ps(nf, _mm256_set1_ps(2.12194440e-4f), swimmable_simd::fmadd256_ps(nf, _mm256_set1_ps(-0.693359375f), u));
            const __m256 r2 = _mm256_mul_ps(r, r);
            const __m256 r4 = _mm256_mul_ps(r2, r2);
            const __m256 q01 = swimmable_simd::fmadd256_ps(_mm256_set1_ps(1.6666665459e-1f), r, _mm256_set1_ps(5.0000001201e-1f));
            const __m256 q23 = swimmable_simd::fmadd256_ps(_mm256_set1_ps(8.3334519073e-3f), r, _mm256_set1_ps(4.1665795894e-2f));
            const __m256 q45 = swimmable_simd::fmadd256_ps(_mm256_set1_ps(1.9875691500e-4f), r, _mm256_set1_ps(1.3981999507e-3f));
            const __m256 q03 = swimmable_simd::fmadd256_ps(q23, r2, q01);
            const __m256 ep = swimmable_simd::fmadd256_ps(swimmable_simd::fmadd256_ps(q45, r4, q03), r2, _mm256_add_ps(r, c_1));
            const __m256 pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(nf), _mm256_set1_epi32(127)), 23));
            const __m256 erfc_abs = _mm256_mul_ps(poly, _mm256_mul_ps(ep, pow2n));
            const __m256 half_x_erfc = _mm256_mul_ps(_mm256_mul_ps(c_half, x), erfc_abs);
            return _mm256_blendv_ps(half_x_erfc, _mm256_sub_ps(x, half_x_erfc), _mm256_cmp_ps(x, c_zero, _CMP_GE_OQ));
        };
#endif

        auto dw_gelu_pixel = [&](const float* r_top, const float* r_mid, const float* r_bot, int x, float* dst) {
            const bool interior = (r_top != nullptr && r_bot != nullptr && x > 0 && x + 1 < S);
            if (interior) {
                const float* p0 = r_top + size_t(x - 1) * H;
                const float* p1 = r_top + size_t(x + 0) * H;
                const float* p2 = r_top + size_t(x + 1) * H;
                const float* p3 = r_mid + size_t(x - 1) * H;
                const float* p4 = r_mid + size_t(x + 0) * H;
                const float* p5 = r_mid + size_t(x + 1) * H;
                const float* p6 = r_bot + size_t(x - 1) * H;
                const float* p7 = r_bot + size_t(x + 0) * H;
                const float* p8 = r_bot + size_t(x + 1) * H;
                const float* w0 = wdw + size_t(0) * H;
                const float* w1 = wdw + size_t(1) * H;
                const float* w2 = wdw + size_t(2) * H;
                const float* w3 = wdw + size_t(3) * H;
                const float* w4 = wdw + size_t(4) * H;
                const float* w5 = wdw + size_t(5) * H;
                const float* w6 = wdw + size_t(6) * H;
                const float* w7 = wdw + size_t(7) * H;
                const float* w8 = wdw + size_t(8) * H;
#ifdef __AVX2__
                for (int c = 0; c < H; c += 8) {
                    __m256 a = _mm256_loadu_ps(bdw + c);
                    a = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(p0 + c), _mm256_loadu_ps(w0 + c), a);
                    a = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(p1 + c), _mm256_loadu_ps(w1 + c), a);
                    a = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(p2 + c), _mm256_loadu_ps(w2 + c), a);
                    a = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(p3 + c), _mm256_loadu_ps(w3 + c), a);
                    a = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(p4 + c), _mm256_loadu_ps(w4 + c), a);
                    a = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(p5 + c), _mm256_loadu_ps(w5 + c), a);
                    a = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(p6 + c), _mm256_loadu_ps(w6 + c), a);
                    a = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(p7 + c), _mm256_loadu_ps(w7 + c), a);
                    a = swimmable_simd::fmadd256_ps(_mm256_loadu_ps(p8 + c), _mm256_loadu_ps(w8 + c), a);
                    _mm256_storeu_ps(dst + c, gelu_f32x8(a));
                }
#elif defined(__wasm_simd128__)
                for (int c = 0; c < H; c += 4) {
                    v128_t a = wasm_v128_load(bdw + c);
                    a = swimmable_simd::fmadd_f32x4(wasm_v128_load(p0 + c), wasm_v128_load(w0 + c), a);
                    a = swimmable_simd::fmadd_f32x4(wasm_v128_load(p1 + c), wasm_v128_load(w1 + c), a);
                    a = swimmable_simd::fmadd_f32x4(wasm_v128_load(p2 + c), wasm_v128_load(w2 + c), a);
                    a = swimmable_simd::fmadd_f32x4(wasm_v128_load(p3 + c), wasm_v128_load(w3 + c), a);
                    a = swimmable_simd::fmadd_f32x4(wasm_v128_load(p4 + c), wasm_v128_load(w4 + c), a);
                    a = swimmable_simd::fmadd_f32x4(wasm_v128_load(p5 + c), wasm_v128_load(w5 + c), a);
                    a = swimmable_simd::fmadd_f32x4(wasm_v128_load(p6 + c), wasm_v128_load(w6 + c), a);
                    a = swimmable_simd::fmadd_f32x4(wasm_v128_load(p7 + c), wasm_v128_load(w7 + c), a);
                    a = swimmable_simd::fmadd_f32x4(wasm_v128_load(p8 + c), wasm_v128_load(w8 + c), a);
                    wasm_v128_store(dst + c, gelu_f32x4(a));
                }
#else
                for (int c = 0; c < H; ++c) {
                    float a = bdw[c] + p0[c]*w0[c] + p1[c]*w1[c] + p2[c]*w2[c] + p3[c]*w3[c] + p4[c]*w4[c] + p5[c]*w5[c] + p6[c]*w6[c] + p7[c]*w7[c] + p8[c]*w8[c];
                    dst[c] = 0.5f * a * std::erfc(-a * 0.7071067811865475f);
                }
#endif
                return;
            }
            const float* rows[3] = {r_top, r_mid, r_bot};
            for (int c = 0; c < H; ++c) dst[c] = bdw[c];
            for (int ky = 0; ky < 3; ++ky) {
                const float* rp = rows[ky];
                if (!rp) continue;
                for (int kx = 0; kx < 3; ++kx) {
                    const int ix = x + kx - 1;
                    if (ix < 0 || ix >= S) continue;
                    const float* sp = rp + size_t(ix) * H;
                    const float* wp = wdw + size_t(ky * 3 + kx) * H;
#ifdef __AVX2__
                    for (int c = 0; c < H; c += 8) {
                        _mm256_storeu_ps(dst + c, swimmable_simd::fmadd256_ps(_mm256_loadu_ps(sp + c), _mm256_loadu_ps(wp + c), _mm256_loadu_ps(dst + c)));
                    }
#elif defined(__wasm_simd128__)
                    for (int c = 0; c < H; c += 4) {
                        wasm_v128_store(dst + c, swimmable_simd::fmadd_f32x4(wasm_v128_load(sp + c), wasm_v128_load(wp + c), wasm_v128_load(dst + c)));
                    }
#else
                    for (int c = 0; c < H; ++c) dst[c] += sp[c] * wp[c];
#endif
                }
            }
#ifdef __AVX2__
            for (int c = 0; c < H; c += 8) _mm256_storeu_ps(dst + c, gelu_f32x8(_mm256_loadu_ps(dst + c)));
#elif defined(__wasm_simd128__)
            for (int c = 0; c < H; c += 4) wasm_v128_store(dst + c, gelu_f32x4(wasm_v128_load(dst + c)));
#else
            for (int c = 0; c < H; ++c) dst[c] = 0.5f * dst[c] * std::erfc(-dst[c] * 0.7071067811865475f);
#endif
        };

        const int nT = std::max(1, std::min(opt.num_threads, S));
        std::atomic<int> next_strip{0};
        #pragma omp parallel num_threads(nT)
        {
            const size_t row_elems = size_t(S) * size_t(H);
            std::vector<float> ring(3u * row_elems);
            std::vector<float> mid(4u * size_t(H));
            auto row_buf = [&](int y) -> float* { return ring.data() + size_t(y % 3) * row_elems; };
            while (true) {
                const int s_idx = next_strip.fetch_add(1, std::memory_order_relaxed);
                if (s_idx >= nT) break;
                const int y0 = (s_idx * S) / nT;
                const int y1 = ((s_idx + 1) * S) / nT;
                if (y0 >= y1) continue;
                if (y0 > 0) {
                    gemm_row(in_ptr + size_t(y0 - 1) * S * C, nullptr, row_buf(y0 - 1), S, C, H, wup, bup);
                }
                gemm_row(in_ptr + size_t(y0) * S * C, nullptr, row_buf(y0), S, C, H, wup, bup);
                for (int y = y0; y < y1; ++y) {
                    if (y + 1 < S) {
                        gemm_row(in_ptr + size_t(y + 1) * S * C, nullptr, row_buf(y + 1), S, C, H, wup, bup);
                    }
                    const float* r_top = (y > 0) ? row_buf(y - 1) : nullptr;
                    const float* r_mid = row_buf(y);
                    const float* r_bot = (y + 1 < S) ? row_buf(y + 1) : nullptr;
                    for (int x = 0; x < S; x += 4) {
                        const int np = std::min(4, S - x);
                        for (int p = 0; p < np; ++p) {
                            dw_gelu_pixel(r_top, r_mid, r_bot, x + p, mid.data() + size_t(p) * H);
                        }
                        const size_t off = (size_t(y) * size_t(S) + size_t(x)) * size_t(C);
                        gemm_row(mid.data(), res_ptr + off, out_ptr + off, np, H, C, wdn, bdn);
                    }
                }
            }
        }
        return 0;
    }

private:
#if defined(__AVX2__) && defined(__F16C__)
    static constexpr int kNB = 16;
    using WeightT = uint16_t;
#else
    static constexpr int kNB = 8;
    using WeightT = float;
#endif
    int c_in_ = 32;
    int c_hid_ = 128;
    int side_ = 112;
    std::vector<WeightT> w_up_p_;
    ncnn::Mat b_up_;
    std::vector<float> w_dw_t_;
    ncnn::Mat b_dw_;
    std::vector<WeightT> w_down_p_;
    ncnn::Mat b_down_;
};
DEFINE_LAYER_CREATOR(MixFFN_HWC)
