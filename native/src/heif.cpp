#include "image.h"
#include "latency_profile.h"
#include <libheif/heif.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <array>
#include <fstream>
#include <thread>
#include <vector>
#ifdef __AVX2__
#include <immintrin.h>
#endif

#include <stdexcept>
namespace swimmable {
namespace {
struct HeifAreaSpan {
    int start = 0;
    int end = 0;
    float w_first = 0.f;
    float w_mid = 0.f;
    float w_last = 0.f;
};
static std::vector<HeifAreaSpan> build_heif_area_spans(int src_len, int dst_len) {
    std::vector<HeifAreaSpan> spans(dst_len);
    const double scale = double(src_len) / double(dst_len);
    const float inv_scale = float(1.0 / scale);
    for (int d = 0; d < dst_len; ++d) {
        const double f0 = d * scale;
        const double f1 = (d + 1) * scale;
        int s0 = int(std::floor(f0));
        int s1 = int(std::ceil(f1));
        if (s0 < 0) s0 = 0;
        if (s1 > src_len) s1 = src_len;
        if (s1 <= s0) s1 = std::min(src_len, s0 + 1);
        HeifAreaSpan sp;
        sp.start = s0;
        sp.end = s1;
        if (s1 - s0 == 1) {
            sp.w_first = 1.f;
            sp.w_mid = 0.f;
            sp.w_last = 0.f;
        } else {
            sp.w_first = float((s0 + 1 - f0) * inv_scale);
            sp.w_mid = inv_scale;
            sp.w_last = float((f1 - (s1 - 1)) * inv_scale);
        }
        spans[d] = sp;
    }
    return spans;
}
static inline void convert_yuv420_row_to_planar(const uint8_t* yrow, const uint8_t* cbrow, const uint8_t* crrow,
                                                int w, uint8_t* rr, uint8_t* gg, uint8_t* bb) {
    int x = 0;
#ifdef __AVX2__
    // Exact BT.601 full-range via 32-bit lanes (bit-exact with scalar (c*v + 32768) >> 16)
    const __m256i v128 = _mm256_set1_epi32(128);
    const __m256i vhalf = _mm256_set1_epi32(32768);
    const __m256i c_r = _mm256_set1_epi32(91881);
    const __m256i c_gb = _mm256_set1_epi32(22554);
    const __m256i c_gr = _mm256_set1_epi32(46802);
    const __m256i c_b = _mm256_set1_epi32(116130);
    const __m256i vzero = _mm256_setzero_si256();
    const __m256i v255 = _mm256_set1_epi32(255);
    const __m256i pack_shuf = _mm256_setr_epi8(
        0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    for (; x + 7 < w; x += 8) {
        const __m256i Y = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(yrow + x)));
        const __m128i cb4 = _mm_cvtsi32_si128(*reinterpret_cast<const int*>(cbrow + (x >> 1)));
        const __m128i cr4 = _mm_cvtsi32_si128(*reinterpret_cast<const int*>(crrow + (x >> 1)));
        const __m256i Cb = _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_unpacklo_epi8(cb4, cb4)), v128);
        const __m256i Cr = _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_unpacklo_epi8(cr4, cr4)), v128);
        const __m256i dr = _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(Cr, c_r), vhalf), 16);
        const __m256i dg = _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(Cb, c_gb), _mm256_mullo_epi32(Cr, c_gr)), vhalf), 16);
        const __m256i db = _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(Cb, c_b), vhalf), 16);
        const __m256i R = _mm256_shuffle_epi8(_mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(Y, dr), vzero), v255), pack_shuf);
        const __m256i G = _mm256_shuffle_epi8(_mm256_min_epi32(_mm256_max_epi32(_mm256_sub_epi32(Y, dg), vzero), v255), pack_shuf);
        const __m256i B = _mm256_shuffle_epi8(_mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(Y, db), vzero), v255), pack_shuf);
        uint32_t rlo = uint32_t(_mm_cvtsi128_si32(_mm256_castsi256_si128(R)));
        uint32_t rhi = uint32_t(_mm_cvtsi128_si32(_mm256_extracti128_si256(R, 1)));
        uint32_t glo = uint32_t(_mm_cvtsi128_si32(_mm256_castsi256_si128(G)));
        uint32_t ghi = uint32_t(_mm_cvtsi128_si32(_mm256_extracti128_si256(G, 1)));
        uint32_t blo = uint32_t(_mm_cvtsi128_si32(_mm256_castsi256_si128(B)));
        uint32_t bhi = uint32_t(_mm_cvtsi128_si32(_mm256_extracti128_si256(B, 1)));
        std::memcpy(rr + x, &rlo, 4); std::memcpy(rr + x + 4, &rhi, 4);
        std::memcpy(gg + x, &glo, 4); std::memcpy(gg + x + 4, &ghi, 4);
        std::memcpy(bb + x, &blo, 4); std::memcpy(bb + x + 4, &bhi, 4);
    }
#endif
    for (; x < w; ++x) {
        const int Y = int(yrow[x]);
        const int Cb = int(cbrow[x >> 1]) - 128;
        const int Cr = int(crrow[x >> 1]) - 128;
        const int r = Y + ((91881 * Cr + 32768) >> 16);
        const int g = Y - ((22554 * Cb + 46802 * Cr + 32768) >> 16);
        const int b = Y + ((116130 * Cb + 32768) >> 16);
        rr[x] = uint8_t(r < 0 ? 0 : (r > 255 ? 255 : r));
        gg[x] = uint8_t(g < 0 ? 0 : (g > 255 ? 255 : g));
        bb[x] = uint8_t(b < 0 ? 0 : (b > 255 ? 255 : b));
    }
}
static inline void convert_yuv420_row_span(const uint8_t* yrow, const uint8_t* cbrow, const uint8_t* crrow,
                                           int x0, int count, uint8_t* dst) {
    int i = 0;
    if ((x0 & 1) && count > 0) {
        const int x = x0;
        const int Y = int(yrow[x]);
        const int Cb = int(cbrow[x >> 1]) - 128;
        const int Cr = int(crrow[x >> 1]) - 128;
        const int r = Y + ((91881 * Cr + 32768) >> 16);
        const int g = Y - ((22554 * Cb + 46802 * Cr + 32768) >> 16);
        const int b = Y + ((116130 * Cb + 32768) >> 16);
        dst[0] = uint8_t(r < 0 ? 0 : (r > 255 ? 255 : r));
        dst[1] = uint8_t(g < 0 ? 0 : (g > 255 ? 255 : g));
        dst[2] = uint8_t(b < 0 ? 0 : (b > 255 ? 255 : b));
        i = 1;
    }
    for (; i + 1 < count; i += 2) {
        const int x = x0 + i;
        const int Cb = int(cbrow[x >> 1]) - 128;
        const int Cr = int(crrow[x >> 1]) - 128;
        const int dr = (91881 * Cr + 32768) >> 16;
        const int dg = (22554 * Cb + 46802 * Cr + 32768) >> 16;
        const int db = (116130 * Cb + 32768) >> 16;
        const int Y0 = int(yrow[x]);
        const int r0 = Y0 + dr, g0 = Y0 - dg, b0 = Y0 + db;
        dst[i * 3 + 0] = uint8_t(r0 < 0 ? 0 : (r0 > 255 ? 255 : r0));
        dst[i * 3 + 1] = uint8_t(g0 < 0 ? 0 : (g0 > 255 ? 255 : g0));
        dst[i * 3 + 2] = uint8_t(b0 < 0 ? 0 : (b0 > 255 ? 255 : b0));
        const int Y1 = int(yrow[x + 1]);
        const int r1 = Y1 + dr, g1 = Y1 - dg, b1 = Y1 + db;
        dst[i * 3 + 3] = uint8_t(r1 < 0 ? 0 : (r1 > 255 ? 255 : r1));
        dst[i * 3 + 4] = uint8_t(g1 < 0 ? 0 : (g1 > 255 ? 255 : g1));
        dst[i * 3 + 5] = uint8_t(b1 < 0 ? 0 : (b1 > 255 ? 255 : b1));
    }
    if (i < count) {
        const int x = x0 + i;
        const int Y = int(yrow[x]);
        const int Cb = int(cbrow[x >> 1]) - 128;
        const int Cr = int(crrow[x >> 1]) - 128;
        const int r = Y + ((91881 * Cr + 32768) >> 16);
        const int g = Y - ((22554 * Cb + 46802 * Cr + 32768) >> 16);
        const int b = Y + ((116130 * Cb + 32768) >> 16);
        dst[i * 3 + 0] = uint8_t(r < 0 ? 0 : (r > 255 ? 255 : r));
        dst[i * 3 + 1] = uint8_t(g < 0 ? 0 : (g > 255 ? 255 : g));
        dst[i * 3 + 2] = uint8_t(b < 0 ? 0 : (b > 255 ? 255 : b));
    }
}
}  // namespace

void yuv420_row_to_rgb(const Image& image, int y, int x0, int count, uint8_t* dst_rgb) {
    const uint8_t* yrow = image.yuv_y + size_t(y) * size_t(image.yuv_sy);
    const uint8_t* cbrow = image.yuv_cb + size_t(y >> 1) * size_t(image.yuv_scb);
    const uint8_t* crrow = image.yuv_cr + size_t(y >> 1) * size_t(image.yuv_scr);
    convert_yuv420_row_span(yrow, cbrow, crrow, x0, count, dst_rgb);
}

void yuv420_roi_to_rgb(const Image& image, int x0, int y0, int rw, int rh, uint8_t* dst_rgb) {
    const int nthreads = (rh >= 256 && rw >= 256) ? 6 : 1;
    auto worker = [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            yuv420_row_to_rgb(image, y0 + r, x0, rw, dst_rgb + size_t(r) * size_t(rw) * 3u);
        }
    };
    if (nthreads == 1) {
        worker(0, rh);
        return;
    }
    std::vector<std::thread> threads;
    threads.reserve(size_t(nthreads - 1));
    for (int t = 1; t < nthreads; ++t) {
        threads.emplace_back(worker, (t * rh) / nthreads, ((t + 1) * rh) / nthreads);
    }
    worker(0, rh / nthreads);
    for (auto& th : threads) th.join();
}

static Image decode_heif_impl(const std::string& path) {
    SWIM_PROFILE("heif_decode_total");
    static const bool initialized=[](){auto error=heif_init(nullptr);if(error.code!=heif_error_Ok)throw std::runtime_error("heif_init_failed");return true;}();
    (void)initialized;
    std::unique_ptr<heif_context,decltype(&heif_context_free)> context(heif_context_alloc(),heif_context_free);
    if(!context)throw std::bad_alloc();
    heif_error error;
    { SWIM_PROFILE("heif_read_container"); error=heif_context_read_from_file(context.get(),path.c_str(),nullptr); }
    if(error.code!=heif_error_Ok)throw std::runtime_error("heif_read_failed");
    heif_image_handle* raw_handle=nullptr;
    error=heif_context_get_primary_image_handle(context.get(),&raw_handle);
    if(error.code!=heif_error_Ok)throw std::runtime_error("heif_primary_image_failed");
    std::unique_ptr<heif_image_handle,decltype(&heif_image_handle_release)> handle(raw_handle,heif_image_handle_release);
    int w=heif_image_handle_get_width(handle.get()),h=heif_image_handle_get_height(handle.get());
    if(w<=0 || h<=0 || uint64_t(w)*h>50000000)throw std::runtime_error("image_dimensions_invalid");
    heif_image* raw_image=nullptr;
    std::unique_ptr<heif_decoding_options,decltype(&heif_decoding_options_free)> options(heif_decoding_options_alloc(),heif_decoding_options_free);
    options->num_codec_threads=1;
    std::array<uint8_t,64> header{};
    std::ifstream header_file(path,std::ios::binary);
    header_file.read(reinterpret_cast<char*>(header.data()),header.size());
    const std::string mime=heif_get_file_mime_type(header.data(),int(header_file.gcount()));
    const bool avif=mime=="image/avif" || mime=="image/avif-sequence";
    const char* selected=avif ? "dav1d" : "libde265";
    // Parallelize independent HEIF grid tiles; leave the untested AVIF path unchanged.
    int heif_threads = 6;
    if (const char* env_t = std::getenv("SWIMMABLE_HEIF_THREADS")) {
        int parsed = std::atoi(env_t);
        if (parsed > 0 && parsed <= 32) heif_threads = parsed;
    }
    heif_context_set_max_decoding_threads(context.get(),avif ? 0 : heif_threads);
    options->decoder_id=std::getenv("SWIMMABLE_HEIF_DECODER") ? std::getenv("SWIMMABLE_HEIF_DECODER") : selected;
    const bool prefer_yuv420 = !avif && (!std::getenv("SWIMMABLE_HEIF_RGB")) && (heif_image_handle_get_luma_bits_per_pixel(handle.get()) == 8);
    if (prefer_yuv420) {
        { SWIM_PROFILE("heif_decode_pixels"); error=heif_decode_image(handle.get(),&raw_image,heif_colorspace_YCbCr,heif_chroma_420,options.get()); }
        if(error.code!=heif_error_Ok)throw std::runtime_error(std::string("heif_decode_failed: ")+error.message);
        std::unique_ptr<heif_image,decltype(&heif_image_release)> image(raw_image,heif_image_release);
        w=heif_image_get_width(image.get(),heif_channel_Y);
        h=heif_image_get_height(image.get(),heif_channel_Y);
        if(w<=0 || h<=0 || uint64_t(w)*h>50000000)throw std::runtime_error("image_dimensions_invalid");
        int sy=0,scb=0,scr=0;
        const uint8_t* py=heif_image_get_plane_readonly(image.get(),heif_channel_Y,&sy);
        const uint8_t* pcb=heif_image_get_plane_readonly(image.get(),heif_channel_Cb,&scb);
        const uint8_t* pcr=heif_image_get_plane_readonly(image.get(),heif_channel_Cr,&scr);
        if(!py || !pcb || !pcr || heif_image_get_bits_per_pixel_range(image.get(),heif_channel_Y)!=8)
            throw std::runtime_error("heif_yuv_invalid");
        Image result;
        result.width = w;
        result.height = h;
        result.yuv_y = py;
        result.yuv_cb = pcb;
        result.yuv_cr = pcr;
        result.yuv_sy = sy;
        result.yuv_scb = scb;
        result.yuv_scr = scr;
        result.external_owner = std::shared_ptr<void>(image.release(), [](void* p) {
            heif_image_release(static_cast<heif_image*>(p));
        });
        if (w >= 448 && h >= 448) {
            SWIM_PROFILE("heif_yuv_to_seg448");
            result.seg448.resize(448u * 448u * 3u);
            const auto xspans = build_heif_area_spans(w, 448);
            const auto yspans = build_heif_area_spans(h, 448);
            const int nthreads = std::min(heif_threads, 6);
            auto worker_fn = [&](int dy0, int dy1) {
                std::vector<uint8_t> rr(static_cast<size_t>(w));
                std::vector<uint8_t> gg(static_cast<size_t>(w));
                std::vector<uint8_t> bb(static_cast<size_t>(w));
                alignas(32) float acc_r[448], acc_g[448], acc_b[448];
                for (int dy = dy0; dy < dy1; ++dy) {
                    std::fill_n(acc_r, 448, 0.f);
                    std::fill_n(acc_g, 448, 0.f);
                    std::fill_n(acc_b, 448, 0.f);
                    const auto& ys = yspans[dy];
                    for (int sy_i = ys.start; sy_i < ys.end; ++sy_i) {
                        const float wy = (sy_i == ys.start) ? ys.w_first
                                       : (sy_i == ys.end - 1) ? ys.w_last
                                       : ys.w_mid;
                        const uint8_t* yrow = py + size_t(sy_i) * size_t(sy);
                        const uint8_t* cbrow = pcb + size_t(sy_i >> 1) * size_t(scb);
                        const uint8_t* crrow = pcr + size_t(sy_i >> 1) * size_t(scr);
                        convert_yuv420_row_to_planar(yrow, cbrow, crrow, w, rr.data(), gg.data(), bb.data());
                        const uint8_t* rp = rr.data();
                        const uint8_t* gp = gg.data();
                        const uint8_t* bp = bb.data();
                        for (int dx = 0; dx < 448; ++dx) {
                            const auto& xs = xspans[dx];
                            const int s0 = xs.start;
                            const int s1 = xs.end;
                            float r = rp[s0] * xs.w_first;
                            float g = gp[s0] * xs.w_first;
                            float b = bp[s0] * xs.w_first;
                            if (s1 - s0 > 1) {
                                const int last = s1 - 1;
                                uint32_t mr = 0, mg = 0, mb = 0;
                                for (int sx = s0 + 1; sx < last; ++sx) {
                                    mr += rp[sx];
                                    mg += gp[sx];
                                    mb += bp[sx];
                                }
                                r += float(mr) * xs.w_mid + rp[last] * xs.w_last;
                                g += float(mg) * xs.w_mid + gp[last] * xs.w_last;
                                b += float(mb) * xs.w_mid + bp[last] * xs.w_last;
                            }
                            acc_r[dx] += r * wy;
                            acc_g[dx] += g * wy;
                            acc_b[dx] += b * wy;
                        }
                    }
                    uint8_t* out_row = result.seg448.data() + size_t(dy) * 448u * 3u;
                    for (int dx = 0; dx < 448; ++dx) {
                        int vr = int(std::lrintf(acc_r[dx]));
                        int vg = int(std::lrintf(acc_g[dx]));
                        int vb = int(std::lrintf(acc_b[dx]));
                        out_row[dx * 3 + 0] = uint8_t(vr < 0 ? 0 : (vr > 255 ? 255 : vr));
                        out_row[dx * 3 + 1] = uint8_t(vg < 0 ? 0 : (vg > 255 ? 255 : vg));
                        out_row[dx * 3 + 2] = uint8_t(vb < 0 ? 0 : (vb > 255 ? 255 : vb));
                    }
                }
            };
            std::vector<std::thread> threads;
            threads.reserve(size_t(nthreads - 1));
            for (int t = 1; t < nthreads; ++t) {
                const int dy0 = (t * 448) / nthreads;
                const int dy1 = ((t + 1) * 448) / nthreads;
                threads.emplace_back(worker_fn, dy0, dy1);
            }
            worker_fn(0, 448 / nthreads);
            for (auto& th : threads) th.join();
        }
        { SWIM_PROFILE("heif_release_decoder"); handle.reset(); context.reset(); }
        return result;
    }
    { SWIM_PROFILE("heif_decode_pixels"); error=heif_decode_image(handle.get(),&raw_image,heif_colorspace_RGB,heif_chroma_interleaved_RGB,options.get()); }
    if(error.code!=heif_error_Ok)throw std::runtime_error(std::string("heif_decode_failed: ")+error.message);
    std::unique_ptr<heif_image,decltype(&heif_image_release)> image(raw_image,heif_image_release);
    w=heif_image_get_width(image.get(),heif_channel_interleaved);
    h=heif_image_get_height(image.get(),heif_channel_interleaved);
    if(w<=0 || h<=0 || uint64_t(w)*h>50000000)throw std::runtime_error("image_dimensions_invalid");
    int stride=0;
    const uint8_t* source=heif_image_get_plane_readonly(image.get(),heif_channel_interleaved,&stride);
    if(!source || stride<w*3)throw std::runtime_error("heif_rgb_invalid");
    Image result;
    result.width=w;result.height=h;
    result.external_data=source;
    result.external_stride=stride;
    result.external_owner=std::shared_ptr<void>(image.release(),[](void* p){ heif_image_release(static_cast<heif_image*>(p)); });
    { SWIM_PROFILE("heif_release_decoder"); handle.reset();context.reset(); }
    return result;
}
Image decode_heif(const std::string& path) {
    return decode_heif_impl(path);
}

}
