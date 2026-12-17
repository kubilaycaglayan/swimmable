#include "jpeg_lean.h"
#include "jpeg_rst_parallel.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <csetjmp>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <jpeglib.h>
#include <stdexcept>
#ifdef SWM_MULTITHREADED
#include <simpleomp.h>
#endif
#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif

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

struct AreaSpan {
    int s_left;
    float w_left;
    int s_start;
    int s_end;
    float w_mid;
    int s_right;
    float w_right;
};

struct RowTarget {
    int count = 0;
    int d[2] = {0, 0};
    float w[2] = {0.f, 0.f};
};

void build_area_spans(int ssize, int dsize, bool flip, std::vector<AreaSpan>& spans) {
    spans.resize(size_t(dsize));
    const double scale = double(ssize) / double(dsize);
    for (int d = 0; d < dsize; ++d) {
        const double fs1 = d * scale;
        const double fs2 = fs1 + scale;
        const double cell_width = std::min(scale, ssize - fs1);
        int s1 = int(std::ceil(fs1));
        int s2 = int(std::floor(fs2));
        s2 = std::min(s2, ssize - 1);
        s1 = std::min(s1, s2);

        AreaSpan sp{-1, 0.f, s1, s2, float(1.0 / cell_width), -1, 0.f};
        if (s1 - fs1 > 1e-3) {
            sp.s_left = s1 - 1;
            sp.w_left = float((s1 - fs1) / cell_width);
        }
        if (fs2 - s2 > 1e-3) {
            sp.s_right = s2;
            sp.w_right = float(std::min(std::min(fs2 - s2, 1.0), cell_width) / cell_width);
        }
        if (flip) {
            const int orig_start = sp.s_start;
            const int orig_end = sp.s_end;
            sp.s_start = ssize - orig_end;
            sp.s_end = ssize - orig_start;
            if (sp.s_left >= 0) sp.s_left = ssize - 1 - sp.s_left;
            if (sp.s_right >= 0) sp.s_right = ssize - 1 - sp.s_right;
        }
        spans[d] = sp;
    }
}

void build_row_targets(int ssize, int dsize, std::vector<RowTarget>& targets) {
    targets.assign(size_t(ssize), RowTarget{});
    const double scale = double(ssize) / double(dsize);
    auto add_target = [&](int s, int d, float w) {
        RowTarget& rt = targets[size_t(s)];
        if (rt.count < 2) {
            rt.d[rt.count] = d;
            rt.w[rt.count] = w;
            ++rt.count;
        }
    };
    for (int d = 0; d < dsize; ++d) {
        const double fs1 = d * scale;
        const double fs2 = fs1 + scale;
        const double cell_width = std::min(scale, ssize - fs1);
        int s1 = int(std::ceil(fs1));
        int s2 = int(std::floor(fs2));
        s2 = std::min(s2, ssize - 1);
        s1 = std::min(s1, s2);
        if (s1 - fs1 > 1e-3) {
            add_target(s1 - 1, d, float((s1 - fs1) / cell_width));
        }
        const float w_mid = float(1.0 / cell_width);
        for (int s = s1; s < s2; ++s) {
            add_target(s, d, w_mid);
        }
        if (fs2 - s2 > 1e-3) {
            add_target(s2, d, float(std::min(std::min(fs2 - s2, 1.0), cell_width) / cell_width));
        }
    }
}

inline void decimate_row_rgb(const uint8_t* srow, const AreaSpan* spans, int dsize, float* buf) {
    for (int d = 0; d < dsize; ++d) {
        const AreaSpan& sp = spans[d];
        int r = 0, g = 0, b = 0;
        const uint8_t* p = srow + size_t(sp.s_start) * 3;
        for (int s = sp.s_start; s < sp.s_end; ++s, p += 3) {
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
        buf[d * 3 + 0] = fr;
        buf[d * 3 + 1] = fg;
        buf[d * 3 + 2] = fb;
    }
}

inline void accum_row_scaled(float* dst_row, const float* buf, int n, float beta) {
    int i = 0;
#ifdef __wasm_simd128__
    const v128_t vbeta = wasm_f32x4_splat(beta);
    for (; i + 3 < n; i += 4) {
        v128_t s = wasm_v128_load(dst_row + i);
        s = wasm_f32x4_add(s, wasm_f32x4_mul(wasm_v128_load(buf + i), vbeta));
        wasm_v128_store(dst_row + i, s);
    }
#endif
    for (; i < n; ++i) {
        dst_row[i] += buf[i] * beta;
    }
}

inline uint8_t sat_u8(int v) {
    return v < 0 ? 0 : (v > 255 ? 255 : uint8_t(v));
}

DecodedJpegWithResize decode_jpeg_impl(const uint8_t* bytes, size_t size, bool want_resize448) {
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
#ifdef SWM_MULTITHREADED
    // P25: Parallel DRI/RST multi-threaded decode on Wasm MT (reuses simpleomp pthread pool, auto-fallback when DRI==0)
    if (!cmyk && decoder.restart_interval > 0 && !decoder.progressive_mode && decoder.num_components == 3 &&
        (orient == 1 || orient == 4 || orient >= 5)) {
        RstIndex rst;
        if (parse_jpeg_rst_index(bytes, size, rst)) {
            const int nthreads = std::max(1, std::min(4, omp_get_max_threads()));
            const auto bands = partition_rst_bands(rst, nthreads);
            if (bands.size() >= 2) {
                const int w = rst.src_w, h = rst.src_h;
                jpeg_destroy_decompress(&decoder);
                DecodedJpegWithResize out;
                Image& result = out.image;
                result.width = orient >= 5 ? h : w;
                result.height = orient >= 5 ? w : h;
                result.pixels.resize(size_t(w) * size_t(h) * 3u);
                const size_t src_row_bytes = size_t(w) * 3u;
                const size_t dst_row_bytes = size_t(result.width) * 3u;
                const bool can_stream_resize = want_resize448 && w > 448 && h > 448;
                std::vector<float> acc;
                std::vector<AreaSpan> spans;
                std::vector<RowTarget> row_targets;
                if (can_stream_resize) {
                    acc.assign(448 * 448 * 3, 0.f);
                    const bool flip_span = (orient >= 5) ? (orient == 7 || orient == 8) : false;
                    build_area_spans(w, 448, flip_span, spans);
                    build_row_targets(h, 448, row_targets);
                }
                const bool flip_y = (orient == 7 || orient == 8 || orient == 4);
                const bool reverse_x = (orient == 6 || orient == 7);
                const ptrdiff_t src_step = reverse_x ? -ptrdiff_t(src_row_bytes) : ptrdiff_t(src_row_bytes);
                std::mutex seg_mu;
                std::atomic<bool> any_err{false};

                const int nb = int(bands.size());
                #pragma omp parallel for num_threads(nb)
                for (int bidx = 0; bidx < nb; ++bidx) {
                    const RstBand& band = bands[size_t(bidx)];
                    const int band_h = band.y1 - band.y0;
                    std::vector<uint8_t> hdr(bytes, bytes + rst.sos_data_offset);
                    hdr[rst.sof0_height_offset] = uint8_t((band_h >> 8) & 0xFF);
                    hdr[rst.sof0_height_offset + 1] = uint8_t(band_h & 0xFF);

                    jpeg_decompress_struct bdec{};
                    LeanJpegError berr{};
                    bdec.err = jpeg_std_error(&berr.base);
                    berr.base.error_exit = lean_jpeg_fail;
                    if (setjmp(berr.jump)) {
                        jpeg_destroy_decompress(&bdec);
                        any_err.store(true, std::memory_order_release);
                        continue;
                    }
                    jpeg_create_decompress(&bdec);
                    ChunkedJpegSource bsrc{};
                    ChunkedJpegSource::attach(&bdec, &bsrc, hdr.data(), hdr.size(),
                        bytes + band.slice_start, band.slice_end - band.slice_start);
                    jpeg_read_header(&bdec, TRUE);
                    bdec.out_color_space = JCS_RGB;
                    jpeg_start_decompress(&bdec);

                    constexpr int kTile = 32;
                    std::vector<uint8_t> tile(orient >= 5 ? size_t(std::min(band_h, kTile)) * src_row_bytes : 0);
                    std::vector<float> row_buf(can_stream_resize ? 448 * 3 : 0);
                    JSAMPROW ptrs[kTile];

                    int safe_lo = -1, safe_hi = -1;
                    if (can_stream_resize) {
                        const int m_first = (orient >= 5 ? (reverse_x ? (h - 1 - (band.y1 - 1)) : band.y0) : (orient == 4 ? (h - 1 - (band.y1 - 1)) : band.y0));
                        const int m_last = (orient >= 5 ? (reverse_x ? (h - 1 - band.y0) : (band.y1 - 1)) : (orient == 4 ? (h - 1 - band.y0) : (band.y1 - 1)));
                        const int lo_d = row_targets[size_t(m_first)].count ? row_targets[size_t(m_first)].d[0] : 0;
                        const int hi_d = row_targets[size_t(m_last)].count ? row_targets[size_t(m_last)].d[row_targets[size_t(m_last)].count - 1] : 447;
                        safe_lo = lo_d + 1;
                        safe_hi = hi_d - 1;
                    }

                    auto accum_row = [&](const uint8_t* srow, int src_y) {
                        const int mapped_y = (orient >= 5 ? (reverse_x ? (h - 1 - src_y) : src_y) : (flip_y ? (h - 1 - src_y) : src_y));
                        const RowTarget& rt = row_targets[size_t(mapped_y)];
                        if (rt.count == 0) return;
                        decimate_row_rgb(srow, spans.data(), 448, row_buf.data());
                        for (int t = 0; t < rt.count; ++t) {
                            const int idx_d = rt.d[t];
                            const float beta = rt.w[t];
                            const bool need_lock = (idx_d < safe_lo || idx_d > safe_hi);
                            std::unique_lock<std::mutex> lk(seg_mu, std::defer_lock);
                            if (need_lock) lk.lock();
                            if (orient < 5) {
                                accum_row_scaled(acc.data() + size_t(idx_d) * 448 * 3, row_buf.data(), 448 * 3, beta);
                            } else {
                                float* col_dst = acc.data() + size_t(idx_d) * 3;
                                const float* bp = row_buf.data();
                                for (int dy = 0; dy < 448; ++dy, col_dst += 448 * 3, bp += 3) {
                                    col_dst[0] += bp[0] * beta;
                                    col_dst[1] += bp[1] * beta;
                                    col_dst[2] += bp[2] * beta;
                                }
                            }
                        }
                    };

                    while (int(bdec.output_scanline) < band_h) {
                        const int local_first = int(bdec.output_scanline);
                        const int count = std::min(kTile, band_h - local_first);
                        const int global_first = band.y0 + local_first;
                        if (orient >= 5) {
                            for (int y = 0; y < count; ++y) ptrs[y] = tile.data() + size_t(y) * src_row_bytes;
                            int read = 0;
                            while (read < count) read += int(jpeg_read_scanlines(&bdec, ptrs + read, JDIMENSION(count - read)));
                            const int ox_start = reverse_x ? h - global_first - count : global_first;
                            const int start_row = reverse_x ? count - 1 : 0;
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
                            if (can_stream_resize) {
                                for (int i = 0; i < count; ++i) accum_row(tile.data() + size_t(i) * src_row_bytes, global_first + i);
                            }
                        } else {
                            for (int y = 0; y < count; ++y) {
                                const int oy = flip_y ? (h - 1 - (global_first + y)) : (global_first + y);
                                ptrs[y] = result.pixels.data() + size_t(oy) * dst_row_bytes;
                            }
                            int read = 0;
                            while (read < count) read += int(jpeg_read_scanlines(&bdec, ptrs + read, JDIMENSION(count - read)));
                            if (can_stream_resize) {
                                for (int i = 0; i < count; ++i) accum_row(ptrs[i], global_first + i);
                            }
                        }
                    }
                    jpeg_finish_decompress(&bdec);
                    jpeg_destroy_decompress(&bdec);
                }

                if (any_err.load(std::memory_order_acquire)) throw std::runtime_error("jpeg_rst_decode_failed");
                if (can_stream_resize) {
                    out.resized448.resize(448 * 448 * 3);
                    const float* ap = acc.data();
                    uint8_t* rp = out.resized448.data();
                    for (size_t i = 0; i < 448u * 448u * 3u; ++i) {
                        int v = int(std::lrintf(ap[i]));
                        rp[i] = uint8_t(v < 0 ? 0 : (v > 255 ? 255 : v));
                    }
                }
                return out;
            }
        }
    }
#endif
    decoder.out_color_space = cmyk ? JCS_CMYK : JCS_RGB;
    jpeg_start_decompress(&decoder);

    const int w = int(decoder.output_width);
    const int h = int(decoder.output_height);
    const int comps = decoder.output_components;
    const size_t src_row_bytes = size_t(w) * size_t(comps);

    DecodedJpegWithResize out;
    Image& result = out.image;
    result.width = orient >= 5 ? h : w;
    result.height = orient >= 5 ? w : h;
    result.pixels.resize(size_t(w) * size_t(h) * 3);
    const size_t dst_row_bytes = size_t(result.width) * 3;

    const bool can_stream_resize = want_resize448 && !cmyk && w > 448 && h > 448 &&
                                   (orient == 1 || orient == 4 || orient >= 5);
    std::vector<float> acc;
    std::vector<float> row_buf;
    std::vector<AreaSpan> spans;
    std::vector<RowTarget> row_targets;
    if (can_stream_resize) {
        acc.assign(448 * 448 * 3, 0.f);
        row_buf.resize(448 * 3);
        if (orient >= 5) {
            const bool flip_y = (orient == 7 || orient == 8);
            build_area_spans(w, 448, flip_y, spans);
            build_row_targets(h, 448, row_targets);
        } else {
            build_area_spans(w, 448, false, spans);
            build_row_targets(h, 448, row_targets);
        }
    }

    constexpr int tile_rows = 32;
#ifdef SWM_MULTITHREADED
    if (can_stream_resize && h > tile_rows && (orient == 1 || orient == 4 || orient >= 5)) {
        const bool is_transposed = (orient >= 5);
        const bool flip_y = (orient == 7 || orient == 8);
        const bool reverse_x = (orient == 6 || orient == 7);
        const ptrdiff_t src_step = reverse_x ? -ptrdiff_t(src_row_bytes) : ptrdiff_t(src_row_bytes);
        std::vector<uint8_t> tiles[2];
        if (is_transposed) {
            const size_t tbytes = size_t(std::min(h, tile_rows)) * src_row_bytes;
            tiles[0].resize(tbytes);
            tiles[1].resize(tbytes);
        }
        std::atomic<int> slot_state[2];
        slot_state[0].store(0, std::memory_order_relaxed);
        slot_state[1].store(0, std::memory_order_relaxed);
        int slot_first[2] = {0, 0};
        int slot_count[2] = {0, 0};
        std::atomic<bool> failed{false};

        #pragma omp parallel num_threads(2)
        {
            const int tid = omp_get_thread_num();
            if (tid == 0) {
                if (setjmp(error.jump)) {
                    failed.store(true, std::memory_order_release);
                    slot_state[0].store(2, std::memory_order_release);
                    slot_state[1].store(2, std::memory_order_release);
                } else {
                    JSAMPROW ptrs[tile_rows];
                    int buf = 0;
                    while (decoder.output_scanline < decoder.output_height) {
                        while (slot_state[buf].load(std::memory_order_acquire) != 0) {}
                        const int first = int(decoder.output_scanline);
                        const int count = std::min(tile_rows, h - first);
                        if (is_transposed) {
                            for (int y = 0; y < count; ++y) ptrs[y] = tiles[buf].data() + size_t(y) * src_row_bytes;
                        } else if (orient == 1) {
                            for (int y = 0; y < count; ++y) ptrs[y] = result.pixels.data() + size_t(first + y) * dst_row_bytes;
                        } else {
                            for (int y = 0; y < count; ++y) ptrs[y] = result.pixels.data() + size_t(h - 1 - (first + y)) * dst_row_bytes;
                        }
                        int read = 0;
                        while (read < count) read += int(jpeg_read_scanlines(&decoder, ptrs + read, JDIMENSION(count - read)));
                        slot_first[buf] = first;
                        slot_count[buf] = count;
                        slot_state[buf].store(1, std::memory_order_release);
                        buf ^= 1;
                    }
                    while (slot_state[buf].load(std::memory_order_acquire) != 0) {}
                    slot_state[buf].store(2, std::memory_order_release);
                }
            } else {
                int buf = 0;
                for (;;) {
                    int st = 0;
                    while ((st = slot_state[buf].load(std::memory_order_acquire)) == 0) {}
                    if (st == 2 || failed.load(std::memory_order_acquire)) break;
                    const int first = slot_first[buf];
                    const int count = slot_count[buf];
                    if (is_transposed) {
                        const uint8_t* tdata = tiles[buf].data();
                        for (int y = 0; y < count; ++y) {
                            const uint8_t* srow = tdata + size_t(y) * src_row_bytes;
                            decimate_row_rgb(srow, spans.data(), 448, row_buf.data());
                            const int ox = reverse_x ? (h - 1 - (first + y)) : (first + y);
                            const RowTarget& rt = row_targets[size_t(ox)];
                            for (int t = 0; t < rt.count; ++t) {
                                const int dx = rt.d[t];
                                const float beta = rt.w[t];
                                float* col_dst = acc.data() + size_t(dx) * 3;
                                const float* bp = row_buf.data();
                                for (int dy = 0; dy < 448; ++dy, col_dst += 448 * 3, bp += 3) {
                                    col_dst[0] += bp[0] * beta;
                                    col_dst[1] += bp[1] * beta;
                                    col_dst[2] += bp[2] * beta;
                                }
                            }
                        }
                        const int ox_start = reverse_x ? h - first - count : first;
                        const int start_row = reverse_x ? count - 1 : 0;
                        for (int x = 0; x < w; ++x) {
                            const int oy = flip_y ? w - 1 - x : x;
                            const uint8_t* src = tdata + size_t(start_row) * src_row_bytes + size_t(x) * 3;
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
                        for (int y = 0; y < count; ++y) {
                            const int oy = (orient == 4) ? (h - 1 - (first + y)) : (first + y);
                            const uint8_t* srow = result.pixels.data() + size_t(oy) * dst_row_bytes;
                            decimate_row_rgb(srow, spans.data(), 448, row_buf.data());
                            const RowTarget& rt = row_targets[size_t(oy)];
                            for (int t = 0; t < rt.count; ++t) {
                                accum_row_scaled(acc.data() + size_t(rt.d[t]) * 448 * 3, row_buf.data(), 448 * 3, rt.w[t]);
                            }
                        }
                    }
                    slot_state[buf].store(0, std::memory_order_release);
                    buf ^= 1;
                }
            }
        }
        if (failed.load(std::memory_order_acquire)) {
            jpeg_destroy_decompress(&decoder);
            throw std::runtime_error(error.message);
        }
    } else
#endif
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
            if (can_stream_resize) {
                for (int y = 0; y < count; ++y) {
                    const uint8_t* srow = tile.data() + size_t(y) * src_row_bytes;
                    decimate_row_rgb(srow, spans.data(), 448, row_buf.data());
                    const int ox = reverse_x ? (h - 1 - (first + y)) : (first + y);
                    const RowTarget& rt = row_targets[size_t(ox)];
                    for (int t = 0; t < rt.count; ++t) {
                        const int dx = rt.d[t];
                        const float beta = rt.w[t];
                        float* col_dst = acc.data() + size_t(dx) * 3;
                        const float* bp = row_buf.data();
                        for (int dy = 0; dy < 448; ++dy, col_dst += 448 * 3, bp += 3) {
                            col_dst[0] += bp[0] * beta;
                            col_dst[1] += bp[1] * beta;
                            col_dst[2] += bp[2] * beta;
                        }
                    }
                }
            }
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
            if (can_stream_resize) {
                for (int y = 0; y < count; ++y) {
                    const int oy = first + y;
                    decimate_row_rgb(ptrs[y], spans.data(), 448, row_buf.data());
                    const RowTarget& rt = row_targets[size_t(oy)];
                    for (int t = 0; t < rt.count; ++t) {
                        accum_row_scaled(acc.data() + size_t(rt.d[t]) * 448 * 3, row_buf.data(), 448 * 3, rt.w[t]);
                    }
                }
            }
        }
    } else if (!cmyk && orient == 4) {
        JSAMPROW ptrs[tile_rows];
        while (decoder.output_scanline < decoder.output_height) {
            const int first = int(decoder.output_scanline);
            const int count = std::min(tile_rows, h - first);
            for (int y = 0; y < count; ++y) ptrs[y] = result.pixels.data() + size_t(h - 1 - (first + y)) * dst_row_bytes;
            int read = 0;
            while (read < count) read += int(jpeg_read_scanlines(&decoder, ptrs + read, JDIMENSION(count - read)));
            if (can_stream_resize) {
                for (int y = 0; y < count; ++y) {
                    const int oy = h - 1 - (first + y);
                    decimate_row_rgb(ptrs[y], spans.data(), 448, row_buf.data());
                    const RowTarget& rt = row_targets[size_t(oy)];
                    for (int t = 0; t < rt.count; ++t) {
                        accum_row_scaled(acc.data() + size_t(rt.d[t]) * 448 * 3, row_buf.data(), 448 * 3, rt.w[t]);
                    }
                }
            }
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

    if (can_stream_resize) {
        out.resized448.resize(448 * 448 * 3);
        const float* ap = acc.data();
        uint8_t* rp = out.resized448.data();
        for (int i = 0; i < 448 * 448 * 3; ++i) {
            rp[i] = sat_u8(int(std::lrintf(ap[i])));
        }
    }
    return out;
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
    return decode_jpeg_impl(bytes, size, false).image;
}

DecodedJpegWithResize decode_jpeg_memory_exif_and_resize448(const uint8_t* bytes, size_t size) {
    return decode_jpeg_impl(bytes, size, true);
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
