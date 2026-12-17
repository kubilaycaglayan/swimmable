#include "resize_lean.h"
#include <algorithm>
#include <cmath>
#include <cfloat>
#include <cstring>
#include <stdexcept>
#include <vector>
#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif

namespace swimmable {
namespace {

constexpr double kPi = 3.1415926535897932384626433832795;
constexpr int kCoefBits = 11;
constexpr int kCoefScale = 1 << kCoefBits;

inline uint8_t saturate_u8(int v) {
    return v < 0 ? 0 : (v > 255 ? 255 : static_cast<uint8_t>(v));
}

inline int16_t saturate_i16(int v) {
    return v < -32768 ? -32768 : (v > 32767 ? 32767 : static_cast<int16_t>(v));
}

inline int round_even(double v) {
    return static_cast<int>(std::lrint(v));
}

inline int round_even_f(float v) {
    return static_cast<int>(std::lrintf(v));
}

inline int floor_d(double v) {
    return static_cast<int>(std::floor(v));
}

inline int ceil_d(double v) {
    return static_cast<int>(std::ceil(v));
}

inline int clamp_idx(int x, int n) {
    return x < 0 ? 0 : (x >= n ? n - 1 : x);
}

void interpolate_lanczos4(float x, float* coeffs) {
    static constexpr double s45 = 0.70710678118654752440084436210485;
    static constexpr double cs[8][2] = {
        {1, 0}, {-s45, -s45}, {0, 1}, {s45, -s45},
        {-1, 0}, {s45, s45}, {0, -1}, {-s45, s45},
    };
    float sum = 0.f;
    const double y0 = -(x + 3.0) * kPi * 0.25;
    const double s0 = std::sin(y0);
    const double c0 = std::cos(y0);
    for (int i = 0; i < 8; ++i) {
        const float y0_ = x + 3.f - float(i);
        if (std::fabs(y0_) >= 1e-6f) {
            const double y = -y0_ * kPi * 0.25;
            coeffs[i] = static_cast<float>((cs[i][0] * s0 + cs[i][1] * c0) / (y * y));
        } else {
            coeffs[i] = 1e30f;
        }
        sum += coeffs[i];
    }
    const float inv_sum = 1.f / sum;
    for (int i = 0; i < 8; ++i) coeffs[i] *= inv_sum;
}

struct DecimateAlpha {
    int si;
    int di;
    float alpha;
};

int compute_resize_area_tab(int ssize, int dsize, int cn, double scale, std::vector<DecimateAlpha>& tab) {
    tab.clear();
    tab.reserve(size_t(ssize) * 2);
    for (int dx = 0; dx < dsize; ++dx) {
        const double fsx1 = dx * scale;
        const double fsx2 = fsx1 + scale;
        const double cell_width = std::min(scale, ssize - fsx1);
        int sx1 = ceil_d(fsx1);
        int sx2 = floor_d(fsx2);
        sx2 = std::min(sx2, ssize - 1);
        sx1 = std::min(sx1, sx2);

        if (sx1 - fsx1 > 1e-3) {
            tab.push_back({(sx1 - 1) * cn, dx * cn, static_cast<float>((sx1 - fsx1) / cell_width)});
        }
        for (int sx = sx1; sx < sx2; ++sx) {
            tab.push_back({sx * cn, dx * cn, static_cast<float>(1.0 / cell_width)});
        }
        if (fsx2 - sx2 > 1e-3) {
            tab.push_back({sx2 * cn, dx * cn,
                           static_cast<float>(std::min(std::min(fsx2 - sx2, 1.0), cell_width) / cell_width)});
        }
    }
    return static_cast<int>(tab.size());
}

// Generic separable fixed-point resize matching OpenCV's resizeGeneric_ for CV_8U (ksize=2 or ksize=8).
void resize_separable_fixpt(const uint8_t* src, int src_w, int src_h, size_t src_stride,
                            uint8_t* dst, int dst_w, int dst_h, size_t dst_stride,
                            int cn, int ksize, bool area_mode, bool lanczos4) {
    const double inv_scale_x = double(dst_w) / double(src_w);
    const double inv_scale_y = double(dst_h) / double(src_h);
    const double scale_x = 1.0 / inv_scale_x;
    const double scale_y = 1.0 / inv_scale_y;
    const int ksize2 = ksize / 2;

    std::vector<int> xofs(static_cast<size_t>(dst_w));
    std::vector<int16_t> ialpha(static_cast<size_t>(dst_w) * static_cast<size_t>(ksize));
    float cbuf[8] = {0};

    for (int dx = 0; dx < dst_w; ++dx) {
        int sx = 0;
        float fx = 0.f;
        if (!area_mode) {
            fx = static_cast<float>((dx + 0.5) * scale_x - 0.5);
            sx = floor_d(fx);
            fx -= sx;
        } else {
            sx = floor_d(dx * scale_x);
            fx = static_cast<float>((dx + 1) - (sx + 1) * inv_scale_x);
            fx = fx <= 0.f ? 0.f : fx - floor_d(fx);
        }
        if (!lanczos4) {
            if (sx < 0) { fx = 0.f; sx = 0; }
            if (sx >= src_w - 1) { fx = 0.f; sx = src_w - 1; }
            cbuf[0] = 1.f - fx;
            cbuf[1] = fx;
        } else {
            interpolate_lanczos4(fx, cbuf);
        }
        xofs[dx] = sx;
        for (int k = 0; k < ksize; ++k) {
            ialpha[size_t(dx) * size_t(ksize) + k] = saturate_i16(round_even_f(cbuf[k] * kCoefScale));
        }
    }

    std::vector<int> yofs(static_cast<size_t>(dst_h));
    std::vector<int16_t> ibeta(static_cast<size_t>(dst_h) * static_cast<size_t>(ksize));
    for (int dy = 0; dy < dst_h; ++dy) {
        int sy = 0;
        float fy = 0.f;
        if (!area_mode) {
            fy = static_cast<float>((dy + 0.5) * scale_y - 0.5);
            sy = floor_d(fy);
            fy -= sy;
        } else {
            sy = floor_d(dy * scale_y);
            fy = static_cast<float>((dy + 1) - (sy + 1) * inv_scale_y);
            fy = fy <= 0.f ? 0.f : fy - floor_d(fy);
        }
        if (lanczos4) {
            interpolate_lanczos4(fy, cbuf);
        } else {
            cbuf[0] = 1.f - fy;
            cbuf[1] = fy;
        }
        yofs[dy] = sy;
        for (int k = 0; k < ksize; ++k) {
            ibeta[size_t(dy) * size_t(ksize) + k] = saturate_i16(round_even_f(cbuf[k] * kCoefScale));
        }
    }

    // Horizontal pass for each needed source row (cached in a small ring buffer of ksize rows).
    const int dst_row_elems = dst_w * cn;
    std::vector<int32_t> hbuf(size_t(ksize) * size_t(dst_row_elems));
    std::vector<int> cached_sy(size_t(ksize), -1);

    auto compute_hrow = [&](int sy, int slot) {
        if (cached_sy[slot] == sy) return;
        cached_sy[slot] = sy;
        const uint8_t* srow = src + size_t(sy) * src_stride;
        int32_t* out = hbuf.data() + size_t(slot) * size_t(dst_row_elems);
        for (int dx = 0; dx < dst_w; ++dx) {
            const int sx0 = xofs[dx] - (ksize2 - 1);
            const int16_t* a = ialpha.data() + size_t(dx) * size_t(ksize);
            for (int c = 0; c < cn; ++c) {
                int32_t sum = 0;
                for (int k = 0; k < ksize; ++k) {
                    const int cx = clamp_idx(sx0 + k, src_w);
                    sum += int32_t(srow[size_t(cx) * size_t(cn) + c]) * int32_t(a[k]);
                }
                out[size_t(dx) * size_t(cn) + c] = sum;
            }
        }
    };

    constexpr int shift = kCoefBits * 2;
    constexpr int delta = 1 << (shift - 1);

    for (int dy = 0; dy < dst_h; ++dy) {
        const int sy0 = yofs[dy] - (ksize2 - 1);
        const int16_t* b = ibeta.data() + size_t(dy) * size_t(ksize);
        const int32_t* rows[8];
        for (int k = 0; k < ksize; ++k) {
            const int cy = clamp_idx(sy0 + k, src_h);
            const int slot = cy % ksize;
            compute_hrow(cy, slot);
            rows[k] = hbuf.data() + size_t(slot) * size_t(dst_row_elems);
        }
        uint8_t* drow = dst + size_t(dy) * dst_stride;
        if (ksize == 2) {
            const int32_t b0 = b[0], b1 = b[1];
            const int32_t* S0 = rows[0];
            const int32_t* S1 = rows[1];
            for (int i = 0; i < dst_row_elems; ++i) {
                drow[i] = static_cast<uint8_t>((((b0 * (S0[i] >> 4)) >> 16) + ((b1 * (S1[i] >> 4)) >> 16) + 2) >> 2);
            }
        } else {
            for (int i = 0; i < dst_row_elems; ++i) {
                int64_t sum = 0;
                for (int k = 0; k < ksize; ++k) {
                    sum += int64_t(rows[k][i]) * int64_t(b[k]);
                }
                drow[i] = saturate_u8(static_cast<int>((sum + delta) >> shift));
            }
        }
    }
}

const float kMean[3] = {0.485f * 255.f, 0.456f * 255.f, 0.406f * 255.f};
const float kNorm[3] = {1.f / (0.229f * 255.f), 1.f / (0.224f * 255.f), 1.f / (0.225f * 255.f)};

ncnn::Mat normalize_rgb(const uint8_t* pixels, int width, int height) {
    ncnn::Mat tensor = ncnn::Mat::from_pixels(pixels, ncnn::Mat::PIXEL_RGB, width, height);
    if (tensor.empty()) throw std::bad_alloc();
    tensor.substract_mean_normalize(kMean, kNorm);
    return tensor;
}

}  // namespace

void resize_nearest_exact_u8(const uint8_t* src, int src_w, int src_h, size_t src_stride,
                             uint8_t* dst, int dst_w, int dst_h, size_t dst_stride, int cn) {
    std::vector<int> xofs(static_cast<size_t>(dst_w));
    std::vector<int> yofs(static_cast<size_t>(dst_h));
    {
        const double scale = double(src_w) / double(dst_w);
        double f = scale * 0.5;
        for (int i = 0; i < dst_w; ++i) {
            xofs[i] = std::min(floor_d(f), src_w - 1);
            f += scale;
        }
    }
    {
        const double scale = double(src_h) / double(dst_h);
        double f = scale * 0.5;
        for (int i = 0; i < dst_h; ++i) {
            yofs[i] = std::min(floor_d(f), src_h - 1);
            f += scale;
        }
    }
    for (int y = 0; y < dst_h; ++y) {
        const uint8_t* srow = src + size_t(yofs[y]) * src_stride;
        uint8_t* drow = dst + size_t(y) * dst_stride;
        if (cn == 1) {
            for (int x = 0; x < dst_w; ++x) drow[x] = srow[xofs[x]];
        } else {
            for (int x = 0; x < dst_w; ++x) {
                const uint8_t* sp = srow + size_t(xofs[x]) * size_t(cn);
                uint8_t* dp = drow + size_t(x) * size_t(cn);
                for (int c = 0; c < cn; ++c) dp[c] = sp[c];
            }
        }
    }
}

void resize_linear_exact_u8(const uint8_t* src, int src_w, int src_h, size_t src_stride,
                            uint8_t* dst, int dst_w, int dst_h, size_t dst_stride, int cn) {
    // Match OpenCV INTER_LINEAR_EXACT: exact 2x downscale uses INTER_AREA fast (2x2 average).
    if (src_w == dst_w * 2 && src_h == dst_h * 2 && cn != 2) {
        resize_area_u8(src, src_w, src_h, src_stride, dst, dst_w, dst_h, dst_stride, cn);
        return;
    }
    // OpenCV bit-exact linear uses 8-bit fractional weights (ufixedpoint16, scale = 256).
    constexpr int kBits = 8;
    constexpr int kScale = 1 << kBits;
    const double scale_x = double(src_w) / double(dst_w);
    const double scale_y = double(src_h) / double(dst_h);

    std::vector<int> x0(static_cast<size_t>(dst_w)), x1(static_cast<size_t>(dst_w)), wx0(static_cast<size_t>(dst_w)), wx1(static_cast<size_t>(dst_w));
    for (int dx = 0; dx < dst_w; ++dx) {
        const double fx = (dx + 0.5) * scale_x - 0.5;
        int sx = floor_d(fx);
        double frac = fx - sx;
        if (sx < 0) { sx = 0; frac = 0.0; }
        if (sx >= src_w - 1) { sx = src_w - 1; frac = 0.0; }
        x0[dx] = sx;
        x1[dx] = std::min(sx + 1, src_w - 1);
        const int a1 = std::clamp(round_even(frac * kScale), 0, kScale);
        wx1[dx] = a1;
        wx0[dx] = kScale - a1;
    }

    std::vector<int> y0(static_cast<size_t>(dst_h)), y1(static_cast<size_t>(dst_h)), wy0(static_cast<size_t>(dst_h)), wy1(static_cast<size_t>(dst_h));
    for (int dy = 0; dy < dst_h; ++dy) {
        const double fy = (dy + 0.5) * scale_y - 0.5;
        int sy = floor_d(fy);
        double frac = fy - sy;
        if (sy < 0) { sy = 0; frac = 0.0; }
        if (sy >= src_h - 1) { sy = src_h - 1; frac = 0.0; }
        y0[dy] = sy;
        y1[dy] = std::min(sy + 1, src_h - 1);
        const int b1 = std::clamp(round_even(frac * kScale), 0, kScale);
        wy1[dy] = b1;
        wy0[dy] = kScale - b1;
    }

    constexpr int shift = kBits * 2;
    constexpr int delta = 1 << (shift - 1);
    for (int dy = 0; dy < dst_h; ++dy) {
        const uint8_t* r0 = src + size_t(y0[dy]) * src_stride;
        const uint8_t* r1 = src + size_t(y1[dy]) * src_stride;
        uint8_t* drow = dst + size_t(dy) * dst_stride;
        const int by0 = wy0[dy], by1 = wy1[dy];
        for (int dx = 0; dx < dst_w; ++dx) {
            const int sx0 = x0[dx] * cn, sx1 = x1[dx] * cn;
            const int ax0 = wx0[dx], ax1 = wx1[dx];
            for (int c = 0; c < cn; ++c) {
                const int h0 = r0[sx0 + c] * ax0 + r0[sx1 + c] * ax1;
                const int h1 = r1[sx0 + c] * ax0 + r1[sx1 + c] * ax1;
                drow[dx * cn + c] = saturate_u8((h0 * by0 + h1 * by1 + delta) >> shift);
            }
        }
    }
}

void resize_area_u8(const uint8_t* src, int src_w, int src_h, size_t src_stride,
                    uint8_t* dst, int dst_w, int dst_h, size_t dst_stride, int cn) {
    const double inv_scale_x = double(dst_w) / double(src_w);
    const double inv_scale_y = double(dst_h) / double(src_h);
    const double scale_x = 1.0 / inv_scale_x;
    const double scale_y = 1.0 / inv_scale_y;
    const int iscale_x = std::clamp(round_even(scale_x), 1, INT32_MAX);
    const int iscale_y = std::clamp(round_even(scale_y), 1, INT32_MAX);
    const bool is_area_fast = std::abs(scale_x - iscale_x) < DBL_EPSILON &&
                              std::abs(scale_y - iscale_y) < DBL_EPSILON;

    if (scale_x >= 1.0 && scale_y >= 1.0) {
        if (is_area_fast) {
            const int area = iscale_x * iscale_y;
            const float inv_area = 1.f / float(area);
            const bool is_2x2 = (iscale_x == 2 && iscale_y == 2);
            for (int dy = 0; dy < dst_h; ++dy) {
                uint8_t* drow = dst + size_t(dy) * dst_stride;
                const int sy0 = dy * iscale_y;
                for (int dx = 0; dx < dst_w; ++dx) {
                    const int sx0 = dx * iscale_x;
                    for (int c = 0; c < cn; ++c) {
                        int sum = 0;
                        for (int ky = 0; ky < iscale_y; ++ky) {
                            const uint8_t* srow = src + size_t(sy0 + ky) * src_stride;
                            for (int kx = 0; kx < iscale_x; ++kx) {
                                sum += srow[size_t(sx0 + kx) * size_t(cn) + c];
                            }
                        }
                        drow[size_t(dx) * size_t(cn) + c] = is_2x2
                            ? static_cast<uint8_t>((sum + 2) >> 2)
                            : saturate_u8(round_even_f(float(sum) * inv_area));
                    }
                }
            }
            return;
        }

        std::vector<DecimateAlpha> xtab, ytab;
        const int xtab_size = compute_resize_area_tab(src_w, dst_w, cn, scale_x, xtab);
        const int ytab_size = compute_resize_area_tab(src_h, dst_h, 1, scale_y, ytab);
        std::vector<int> tabofs(size_t(dst_h) + 1, 0);
        int dy_idx = 0;
        for (int k = 0; k < ytab_size; ++k) {
            if (k == 0 || ytab[k].di != ytab[k - 1].di) tabofs[dy_idx++] = k;
        }
        tabofs[dy_idx] = ytab_size;

        const int dst_row_elems = dst_w * cn;
        const DecimateAlpha* xtab_ptr = xtab.data();
        const DecimateAlpha* ytab_ptr = ytab.data();
        const int* tabofs_ptr = tabofs.data();

        struct AreaSpan3 {
            int s_left;
            float w_left;
            int s_start;
            int s_end;
            float w_mid;
            int s_right;
            float w_right;
        };
        std::vector<AreaSpan3> spans3;
        if (cn == 3) {
            spans3.resize(size_t(dst_w));
            for (int dx = 0; dx < dst_w; ++dx) {
                const double fsx1 = dx * scale_x;
                const double fsx2 = fsx1 + scale_x;
                const double cell_width = std::min(scale_x, src_w - fsx1);
                int sx1 = ceil_d(fsx1);
                int sx2 = floor_d(fsx2);
                sx2 = std::min(sx2, src_w - 1);
                sx1 = std::min(sx1, sx2);
                AreaSpan3 sp{-1, 0.f, sx1, sx2, static_cast<float>(1.0 / cell_width), -1, 0.f};
                if (sx1 - fsx1 > 1e-3) {
                    sp.s_left = sx1 - 1;
                    sp.w_left = static_cast<float>((sx1 - fsx1) / cell_width);
                }
                if (fsx2 - sx2 > 1e-3) {
                    sp.s_right = sx2;
                    sp.w_right = static_cast<float>(std::min(std::min(fsx2 - sx2, 1.0), cell_width) / cell_width);
                }
                spans3[size_t(dx)] = sp;
            }
        }
        const AreaSpan3* spans3_ptr = spans3.data();

#ifdef SWM_MULTITHREADED
        const int nT = std::min(4, dst_h);
#else
        const int nT = 1;
#endif

        #pragma omp parallel for num_threads(nT)
        for (int t = 0; t < nT; ++t) {
            const int dy_start = (t * dst_h) / nT;
            const int dy_end = ((t + 1) * dst_h) / nT;
            std::vector<float> buf(static_cast<size_t>(dst_row_elems));
            std::vector<float> sum(static_cast<size_t>(dst_row_elems));
            float* buf_p = buf.data();
            float* sum_p = sum.data();

            for (int dy = dy_start; dy < dy_end; ++dy) {
                std::memset(sum_p, 0, size_t(dst_row_elems) * sizeof(float));
                for (int k = tabofs_ptr[dy]; k < tabofs_ptr[dy + 1]; ++k) {
                    const uint8_t* srow = src + size_t(ytab_ptr[k].si) * src_stride;
                    const float beta = ytab_ptr[k].alpha;
                    if (cn == 3) {
                        for (int dx = 0; dx < dst_w; ++dx) {
                            const AreaSpan3& sp = spans3_ptr[dx];
                            int r = 0, g = 0, b = 0;
                            const uint8_t* p = srow + size_t(sp.s_start) * 3;
                            for (int sx = sp.s_start; sx < sp.s_end; ++sx, p += 3) {
                                r += p[0];
                                g += p[1];
                                b += p[2];
                            }
                            float fr = float(r) * sp.w_mid;
                            float fg = float(g) * sp.w_mid;
                            float fb = float(b) * sp.w_mid;
                            if (sp.s_left >= 0) {
                                const uint8_t* pl = srow + size_t(sp.s_left) * 3;
                                fr += float(pl[0]) * sp.w_left;
                                fg += float(pl[1]) * sp.w_left;
                                fb += float(pl[2]) * sp.w_left;
                            }
                            if (sp.s_right >= 0) {
                                const uint8_t* pr = srow + size_t(sp.s_right) * 3;
                                fr += float(pr[0]) * sp.w_right;
                                fg += float(pr[1]) * sp.w_right;
                                fb += float(pr[2]) * sp.w_right;
                            }
                            buf_p[dx * 3 + 0] = fr;
                            buf_p[dx * 3 + 1] = fg;
                            buf_p[dx * 3 + 2] = fb;
                        }
                    } else if (cn == 4) {
                        std::memset(buf_p, 0, size_t(dst_row_elems) * sizeof(float));
#ifdef __wasm_simd128__
                        for (int xk = 0; xk < xtab_size; ++xk) {
                            const int si = xtab_ptr[xk].si;
                            const int di = xtab_ptr[xk].di;
                            const v128_t valpha = wasm_f32x4_splat(xtab_ptr[xk].alpha);
                            const v128_t px = wasm_f32x4_make(
                                float(srow[si + 0]), float(srow[si + 1]),
                                float(srow[si + 2]), float(srow[si + 3]));
                            wasm_v128_store(buf_p + di, wasm_f32x4_add(wasm_v128_load(buf_p + di), wasm_f32x4_mul(px, valpha)));
                        }
#else
                        for (int xk = 0; xk < xtab_size; ++xk) {
                            const int si = xtab_ptr[xk].si;
                            const int di = xtab_ptr[xk].di;
                            const float alpha = xtab_ptr[xk].alpha;
                            buf_p[di + 0] += float(srow[si + 0]) * alpha;
                            buf_p[di + 1] += float(srow[si + 1]) * alpha;
                            buf_p[di + 2] += float(srow[si + 2]) * alpha;
                            buf_p[di + 3] += float(srow[si + 3]) * alpha;
                        }
#endif
                    } else {
                        std::memset(buf_p, 0, size_t(dst_row_elems) * sizeof(float));
                        for (int xk = 0; xk < xtab_size; ++xk) {
                            const int si = xtab_ptr[xk].si;
                            const int di = xtab_ptr[xk].di;
                            const float alpha = xtab_ptr[xk].alpha;
                            for (int c = 0; c < cn; ++c) {
                                buf_p[di + c] += float(srow[si + c]) * alpha;
                            }
                        }
                    }
                    int i = 0;
#ifdef __wasm_simd128__
                    const v128_t vbeta = wasm_f32x4_splat(beta);
                    for (; i + 3 < dst_row_elems; i += 4) {
                        v128_t s = wasm_v128_load(sum_p + i);
                        s = wasm_f32x4_add(s, wasm_f32x4_mul(wasm_v128_load(buf_p + i), vbeta));
                        wasm_v128_store(sum_p + i, s);
                    }
#endif
                    for (; i < dst_row_elems; ++i) {
                        sum_p[i] += buf_p[i] * beta;
                    }
                }
                uint8_t* drow = dst + size_t(dy) * dst_stride;
                for (int i = 0; i < dst_row_elems; ++i) {
                    drow[i] = saturate_u8(round_even_f(sum_p[i]));
                }
            }
        }
        return;
    }

    // Fallback when upscaling in at least one axis: OpenCV area-mode bilinear.
    resize_separable_fixpt(src, src_w, src_h, src_stride, dst, dst_w, dst_h, dst_stride, cn, 2, true, false);
}

void resize_lanczos4_u8(const uint8_t* src, int src_w, int src_h, size_t src_stride,
                        uint8_t* dst, int dst_w, int dst_h, size_t dst_stride, int cn) {
    resize_separable_fixpt(src, src_w, src_h, src_stride, dst, dst_w, dst_h, dst_stride, cn, 8, false, true);
}

ncnn::Mat segmentation_tensor_lean(const Image& image) {
    if (image.width <= 0 || image.height <= 0 ||
        image.pixels.size() != size_t(image.width) * size_t(image.height) * 3) {
        throw std::invalid_argument("invalid_rgb_image");
    }
    std::vector<uint8_t> resized(448 * 448 * 3);
    const size_t src_stride = size_t(image.width) * 3;
    const size_t dst_stride = 448 * 3;
    if (std::max(image.width, image.height) > 448) {
        resize_area_u8(image.pixels.data(), image.width, image.height, src_stride,
                       resized.data(), 448, 448, dst_stride, 3);
    } else {
        resize_linear_exact_u8(image.pixels.data(), image.width, image.height, src_stride,
                               resized.data(), 448, 448, dst_stride, 3);
    }
    return normalize_rgb(resized.data(), 448, 448);
}

ncnn::Mat segmentation_tensor_from_rgb448(const uint8_t* rgb448) {
    if (!rgb448) throw std::invalid_argument("invalid_rgb448");
    return normalize_rgb(rgb448, 448, 448);
}

ncnn::Mat regression_tensor_lean(const Image& image) {
    if (image.width != 224 || image.height != 224 ||
        image.pixels.size() != 224 * 224 * 3) {
        throw std::invalid_argument("expected_224_rgb_image");
    }
    return normalize_rgb(image.pixels.data(), 224, 224);
}

std::vector<uint8_t> selector_mask_lean(const uint8_t* mask448) {
    std::vector<uint8_t> result(224 * 224);
    resize_nearest_exact_u8(mask448, 448, 448, 448, result.data(), 224, 224, 224, 1);
    for (auto& value : result) value = value != 0;
    return result;
}

std::optional<PreparedCropLean> prepare_crop_lean(const Image& image, const uint8_t* mask224) {
    if (image.width <= 0 || image.height <= 0 ||
        image.pixels.size() != size_t(image.width) * size_t(image.height) * 3) {
        throw std::invalid_argument("invalid_rgb_image");
    }
    std::vector<uint8_t> black(224 * 224, 0);
    auto selected = select_crop(mask224, black.data(), 224, 224);
    if (!selected) return {};

    const auto box = selected->box;
    const int x0 = std::clamp(int(std::floor(double(box[0]) * image.width / 224.0)), 0, image.width);
    const int x1 = std::max(x0 + 1, std::min(image.width, int(std::ceil(double(box[2]) * image.width / 224.0))));
    const int y0 = std::clamp(int(std::floor(double(box[1]) * image.height / 224.0)), 0, image.height);
    const int y1 = std::max(y0 + 1, std::min(image.height, int(std::ceil(double(box[3]) * image.height / 224.0))));
    const double scale = std::min(224.0 / (x1 - x0), 224.0 / (y1 - y0));
    const int w = std::clamp(int(std::nearbyint((x1 - x0) * scale)), 1, 224);
    const int h = std::clamp(int(std::nearbyint((y1 - y0) * scale)), 1, 224);
    const int ox = (224 - w) / 2;
    const int oy = (224 - h) / 2;

    PreparedCropLean result{Image{224, 224, PixelBuffer(224 * 224 * 3, 0)}, *selected, {x0, y0, x1, y1}, {w, h, ox, oy}};
    const size_t src_stride = size_t(image.width) * 3;
    const uint8_t* src_roi = image.pixels.data() + size_t(y0) * src_stride + size_t(x0) * 3;
    const size_t dst_stride = 224 * 3;
    uint8_t* dst_roi = result.canvas.pixels.data() + size_t(oy) * dst_stride + size_t(ox) * 3;

    resize_lanczos4_u8(src_roi, x1 - x0, y1 - y0, src_stride, dst_roi, w, h, dst_stride, 3);

    std::vector<uint8_t> resized_mask(size_t(w) * size_t(h));
    const uint8_t* mask_roi = mask224 + size_t(box[1]) * 224 + size_t(box[0]);
    resize_nearest_exact_u8(mask_roi, box[2] - box[0], box[3] - box[1], 224,
                            resized_mask.data(), w, h, size_t(w), 1);

    for (int y = 0; y < h; ++y) {
        uint8_t* row = dst_roi + size_t(y) * dst_stride;
        const uint8_t* mrow = resized_mask.data() + size_t(y) * size_t(w);
        for (int x = 0; x < w; ++x) {
            if (!mrow[x]) {
                row[size_t(x) * 3 + 0] = 0;
                row[size_t(x) * 3 + 1] = 0;
                row[size_t(x) * 3 + 2] = 0;
            }
        }
    }
    return result;
}

}  // namespace swimmable
