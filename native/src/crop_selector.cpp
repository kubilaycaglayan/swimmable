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
    auto lt = table(water, lower);
    const int stride = width + 1;
    auto rect = [&](const std::vector<int32_t>& a, int left, int top, int right, int bottom) -> int32_t {
        return a[bottom * stride + right] - a[top * stride + right] - a[bottom * stride + left] + a[top * stride + left];
    };
    double log_tab[225];
    log_tab[0] = 0.0;
    for (int k = 1; k <= 224; ++k) log_tab[k] = std::log(double(k));

    const int minarea = std::max(256, rnd(bw * bh * .10));
    constexpr double inv_224sq = 1.0 / (224.0 * 224.0);
    using Rank = std::tuple<int, int, int64_t, double, double, int, int, int>;
    std::optional<Rank> best;
    std::optional<Crop> selected;
    for (size_t i = 0; i + 1 < boundaries.size(); ++i) for (size_t j = i + 1; j < boundaries.size(); ++j) {
        int left = boundaries[i], right = boundaries[j], cw = right - left;
        if (cw < 8) continue;
        const int32_t lower_pixels = rect(lt, left, lower, right, b);
        if (lower_pixels < minimum) continue;
        const double inv_lower = 1.0 / double(lower_pixels);
        const double log_cw = log_tab[cw];
        const double scale_w = 224.0 / double(cw);
        for (int top = t; top <= lower; ++top) {
            int ch = b - top, area = cw * ch;
            if (ch < 8 || area < minarea) continue;
            double retention = double(rect(lt, left, top, right, b)) * inv_lower;
            if (retention + 1e-12 < .95) continue;
            const int32_t wp = rect(wt, left, top, right, b);
            const int32_t bp = black_all_zero ? 0 : rect(bt, left, top, right, b);
            const double scale = std::min(scale_w, 224.0 / double(ch));
            const int rw = std::max(1, rnd(cw * scale)), rh = std::max(1, rnd(ch * scale));
            const double occupied = double(rw * rh) * inv_224sq;
            const double inv_area = 1.0 / double(area);
            const double wr = (double(wp) * inv_area) * occupied;
            const double br = 1.0 - (double(area - bp) * inv_area) * occupied;
            const double shape = std::abs(log_cw - log_tab[ch]);
            const int tier = retention >= .995 ? 3 : (retention >= .98 ? 2 : 1);
            const int bucket = rnd(br / .005);
            Rank rank{tier, -bucket, int64_t(wp), wr, -shape, -left, -top, -right};
            if (!best || rank > *best) {
                best = rank;
                selected = Crop{{left, top, right, b}, {wr, br, retention, double(wp), shape}};
            }
        }
    }
    return selected;
}
}
