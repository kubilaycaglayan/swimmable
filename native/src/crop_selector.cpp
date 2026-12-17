#include "crop_selector.h"
#include <algorithm>
#include <cmath>
#include <cfenv>
#include <stdexcept>
#include <tuple>
#include <vector>
namespace swimmable {
std::optional<Crop> select_crop(const uint8_t* water, const uint8_t* black, int width, int height) {
    if (!water || !black || width != 224 || height != 224) throw std::invalid_argument("expected 224x224 masks");
    if (std::fegetround() != FE_TONEAREST) throw std::runtime_error("round-to-even required");
    auto rnd=[](double x){return static_cast<int>(std::nearbyint(x));};
    int l=width,t=height,r=-1,b=-1,total=0;
    for(int y=0;y<height;++y) for(int x=0;x<width;++x) if(water[y*width+x]) {
        ++total; l=std::min(l,x);r=std::max(r,x);t=std::min(t,y);b=std::max(b,y);
    }
    if(r<l) return {};
    ++r; ++b;
    const int bw=r-l,bh=b-t,minimum=std::max(32,rnd(height*width*.0005));
    if(total<minimum) return {};
    const int lower=std::max(t,b-std::max(1,rnd(bh*.35)));
    int lower_total=0;
    for(int y=lower;y<b;++y) for(int x=0;x<width;++x) lower_total+=water[y*width+x]!=0;
    if(lower_total<minimum) return {};
    std::vector<int> boundaries;
    for(int x=l;x<=r;x+=std::max(1,rnd(width/56.0))) boundaries.push_back(x);
    if(boundaries.back()!=r) boundaries.push_back(r);
    bool black_all_zero = true;
    for (int i = 0; i < width * height; ++i) {
        if (black[i]) { black_all_zero = false; break; }
    }
    auto table = [&](const uint8_t* mask, int start) {
        std::vector<int32_t> result((height + 1) * (width + 1), 0);
        for (int y = 0; y < height; ++y) {
            int32_t sum = 0;
            const uint8_t* mrow = mask + y * width;
            int32_t* prev = result.data() + y * (width + 1);
            int32_t* curr = result.data() + (y + 1) * (width + 1);
            if (start < 0 || y >= start) {
                for (int x = 0; x < width; ++x) {
                    sum += mrow[x] != 0;
                    curr[x + 1] = prev[x + 1] + sum;
                }
            }
        }
        return result;
    };
    auto wt = table(water, -1);
    std::vector<int32_t> bt;
    if (!black_all_zero) bt = table(black, -1);
    // 1D prefix sum of water pixels in rows [lower, b) replaces full 2D lt table:
    // for every top <= lower, rect(lt, left, top, right, b) == lower_pixels identically.
    int32_t lower_col[225] = {0};
    for (int x = 0; x < width; ++x) {
        int32_t col_sum = 0;
        for (int y = lower; y < b; ++y) col_sum += water[y * width + x] != 0;
        lower_col[x + 1] = lower_col[x] + col_sum;
    }
    const int stride = width + 1;
    auto rect = [&](const std::vector<int32_t>& a, int left, int top, int right, int bottom) -> int32_t {
        return a[bottom * stride + right] - a[top * stride + right] - a[bottom * stride + left] + a[top * stride + left];
    };
    double log_tab[225];
    double scale_tab[225];
    log_tab[0] = 0.0;
    scale_tab[0] = 0.0;
    for (int k = 1; k <= 224; ++k) {
        log_tab[k] = std::log(double(k));
        scale_tab[k] = 224.0 / double(k);
    }

    const int minarea = std::max(256, rnd(bw * bh * .10));
    constexpr double inv_224sq = 1.0 / (224.0 * 224.0);
    using Rank = std::tuple<int, int, int64_t, double, double, int, int, int>;
    std::optional<Rank> best;
    std::optional<Crop> selected;
    int best_bucket = 1000000;
    int64_t best_wp = -1;
    const int32_t* wt_b_row = wt.data() + b * stride;
    for (size_t i = 0; i + 1 < boundaries.size(); ++i) for (size_t j = i + 1; j < boundaries.size(); ++j) {
        const int left = boundaries[i], right = boundaries[j], cw = right - left;
        if (cw < 8) continue;
        const int32_t lower_pixels = lower_col[right] - lower_col[left];
        if (lower_pixels < minimum) continue;
        const int min_ch_area = std::max(8, (minarea + cw - 1) / cw);
        int top_lo = t;
        int top_hi = std::min(lower, b - min_ch_area);
        if (top_lo > top_hi) continue;
        if (black_all_zero && best) {
            const double ratio_min = std::max(0.0, 1.0 - (best_bucket + 0.5) * 0.005 - 1e-9);
            const double r_lo = ratio_min - (0.5 / 224.0);
            if (r_lo > 0.0) {
                const int ch_min = std::max(min_ch_area, int(std::floor(r_lo * cw)) - 1);
                const int ch_max = int(std::ceil(double(cw) / r_lo)) + 1;
                top_hi = std::min(top_hi, b - ch_min);
                top_lo = std::max(top_lo, b - ch_max);
                if (top_lo > top_hi) continue;
            }
        }
        const double log_cw = log_tab[cw];
        const double scale_w = scale_tab[cw];
        const int32_t wt_b_diff = wt_b_row[right] - wt_b_row[left];
        for (int top = top_lo; top <= top_hi; ++top) {
            const int ch = b - top;
            const int area = cw * ch;
            const double scale = (cw >= ch) ? scale_w : scale_tab[ch];
            const int rw = (cw >= ch) ? 224 : std::max(1, rnd(cw * scale));
            const int rh = (cw >= ch) ? std::max(1, rnd(ch * scale)) : 224;
            const double occupied = double(rw * rh) * inv_224sq;
            const int32_t bp = black_all_zero ? 0 : rect(bt, left, top, right, b);
            const double inv_area = 1.0 / double(area);
            const double br = black_all_zero ? (1.0 - occupied) : (1.0 - (double(area - bp) * inv_area) * occupied);
            const int bucket = rnd(br / .005);
            if (best && bucket > best_bucket) continue;
            const int32_t wp = wt_b_diff - (wt[top * stride + right] - wt[top * stride + left]);
            if (best && bucket == best_bucket && int64_t(wp) < best_wp) continue;
            const double wr = (double(wp) * inv_area) * occupied;
            const double shape = std::abs(log_cw - log_tab[ch]);
            Rank rank{3, -bucket, int64_t(wp), wr, -shape, -left, -top, -right};
            if (!best || rank > *best) {
                best = rank;
                best_bucket = bucket;
                best_wp = int64_t(wp);
                selected = Crop{{left, top, right, b}, {wr, br, 1.0, double(wp), shape}};
            }
        }
    }
    return selected;
}
}
