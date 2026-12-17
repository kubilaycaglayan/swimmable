#pragma once
#include <algorithm>
#include <csetjmp>
#include <cstdint>
#include <cstring>
#include <jpeglib.h>
#include <mutex>
#include <vector>

namespace swimmable {

struct RstIndex {
    int src_w = 0;
    int src_h = 0;
    int mcu_w = 16;
    int mcu_h = 16;
    int dri = 0;
    int scanlines_per_rst = 0;
    size_t sof0_height_offset = 0;
    size_t sos_data_offset = 0;
    size_t eoi_offset = 0;
    std::vector<size_t> interval_starts;
};

inline bool parse_jpeg_rst_index(const uint8_t* data, size_t len, RstIndex& out) {
    if (!data || len < 64 || data[0] != 0xFF || data[1] != 0xD8) return false;
    size_t pos = 2;
    int max_h = 1, max_v = 1;
    bool has_sof0 = false;
    while (pos + 4 <= len) {
        if (data[pos] != 0xFF) return false;
        while (pos < len && data[pos] == 0xFF) ++pos;
        if (pos >= len) return false;
        const uint8_t marker = data[pos++];
        if (marker == 0xD9 || marker == 0x00) return false;
        if (marker == 0xD8 || marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7)) continue;
        if (pos + 2 > len) return false;
        const size_t seg_len = (size_t(data[pos]) << 8) | size_t(data[pos + 1]);
        if (seg_len < 2 || pos + seg_len > len) return false;
        if (marker == 0xC2 || marker == 0xC1 || marker == 0xC3) return false;  // reject progressive/non-baseline
        if (marker == 0xC0) {
            if (seg_len < 11) return false;
            const uint8_t prec = data[pos + 2];
            const int h = (int(data[pos + 3]) << 8) | int(data[pos + 4]);
            const int w = (int(data[pos + 5]) << 8) | int(data[pos + 6]);
            const int ncomp = data[pos + 7];
            if (prec != 8 || ncomp != 3 || w <= 0 || h <= 0 || seg_len < size_t(8 + ncomp * 3)) return false;
            max_h = 1;
            max_v = 1;
            for (int c = 0; c < ncomp; ++c) {
                const uint8_t hv = data[pos + 8 + c * 3 + 1];
                max_h = std::max(max_h, int(hv >> 4));
                max_v = std::max(max_v, int(hv & 0x0F));
            }
            out.src_w = w;
            out.src_h = h;
            out.mcu_w = max_h * 8;
            out.mcu_h = max_v * 8;
            out.sof0_height_offset = pos + 3;
            has_sof0 = true;
        } else if (marker == 0xDD) {
            if (seg_len != 4) return false;
            out.dri = (int(data[pos + 2]) << 8) | int(data[pos + 3]);
        } else if (marker == 0xDA) {
            out.sos_data_offset = pos + seg_len;
            break;
        }
        pos += seg_len;
    }
    if (!has_sof0 || out.dri <= 0 || out.sos_data_offset == 0 || out.sos_data_offset >= len) return false;
    const int mcu_cols = (out.src_w + out.mcu_w - 1) / out.mcu_w;
    if (mcu_cols <= 0 || (out.dri % mcu_cols) != 0) return false;
    const int mcu_rows_per_rst = out.dri / mcu_cols;
    out.scanlines_per_rst = mcu_rows_per_rst * out.mcu_h;
    if (out.scanlines_per_rst <= 0) return false;

    out.interval_starts.clear();
    out.interval_starts.reserve(256);
    out.interval_starts.push_back(out.sos_data_offset);

    const uint8_t* cur = data + out.sos_data_offset;
    const uint8_t* end = data + len;
    int expected_rst = 0;
    while (cur < end) {
        const void* found = std::memchr(cur, 0xFF, size_t(end - cur));
        if (!found) return false;
        const uint8_t* p = static_cast<const uint8_t*>(found);
        while (p < end && *p == 0xFF) ++p;
        if (p >= end) return false;
        const uint8_t m = *p++;
        if (m == 0x00) {
            cur = p;
            continue;
        }
        if (m >= 0xD0 && m <= 0xD7) {
            if ((m - 0xD0) != expected_rst) return false;
            expected_rst = (expected_rst + 1) & 7;
            out.interval_starts.push_back(size_t(p - data));
            cur = p;
            continue;
        }
        if (m == 0xD9) {
            out.eoi_offset = size_t((p - 2) - data);
            break;
        }
        return false;
    }
    if (out.eoi_offset == 0 || out.interval_starts.size() < 16) return false;
    const int mcu_rows = (out.src_h + out.mcu_h - 1) / out.mcu_h;
    const int expected_intervals = (mcu_rows + mcu_rows_per_rst - 1) / mcu_rows_per_rst;
    if (int(out.interval_starts.size()) != expected_intervals) return false;
    return true;
}

struct ChunkedJpegSource {
    jpeg_source_mgr pub;
    const uint8_t* chunks[3];
    size_t lens[3];
    int idx;
    static void init_source(j_decompress_ptr) {}
    static boolean fill_input_buffer(j_decompress_ptr cinfo) {
        auto* src = reinterpret_cast<ChunkedJpegSource*>(cinfo->src);
        if (src->idx >= 3) {
            static const JOCTET fake_eoi[2] = {0xFF, 0xD9};
            src->pub.next_input_byte = fake_eoi;
            src->pub.bytes_in_buffer = 2;
            return TRUE;
        }
        src->pub.next_input_byte = src->chunks[src->idx];
        src->pub.bytes_in_buffer = src->lens[src->idx];
        src->idx++;
        return TRUE;
    }
    static void skip_input_data(j_decompress_ptr cinfo, long num_bytes) {
        auto* src = reinterpret_cast<ChunkedJpegSource*>(cinfo->src);
        while (num_bytes > 0) {
            if (src->pub.bytes_in_buffer == 0) fill_input_buffer(cinfo);
            const size_t avail = src->pub.bytes_in_buffer;
            const size_t step = std::min(avail, size_t(num_bytes));
            src->pub.next_input_byte += step;
            src->pub.bytes_in_buffer -= step;
            num_bytes -= long(step);
        }
    }
    static void term_source(j_decompress_ptr) {}
    static void attach(j_decompress_ptr cinfo, ChunkedJpegSource* src,
                       const uint8_t* hdr, size_t hdr_len,
                       const uint8_t* body, size_t body_len) {
        static const uint8_t eoi[2] = {0xFF, 0xD9};
        src->chunks[0] = hdr;
        src->lens[0] = hdr_len;
        src->chunks[1] = body;
        src->lens[1] = body_len;
        src->chunks[2] = eoi;
        src->lens[2] = 2;
        src->idx = 0;
        src->pub.init_source = init_source;
        src->pub.fill_input_buffer = fill_input_buffer;
        src->pub.skip_input_data = skip_input_data;
        src->pub.resync_to_restart = jpeg_resync_to_restart;
        src->pub.term_source = term_source;
        src->pub.bytes_in_buffer = 0;
        src->pub.next_input_byte = nullptr;
        cinfo->src = &src->pub;
    }
};

struct RstBand {
    int y0 = 0;
    int y1 = 0;
    size_t slice_start = 0;
    size_t slice_end = 0;
};

inline std::vector<RstBand> partition_rst_bands(const RstIndex& idx, int num_threads) {
    std::vector<RstBand> bands;
    const int total = int(idx.interval_starts.size());
    if (num_threads <= 1 || total < 16) return bands;
    std::vector<int> cuts;
    cuts.push_back(0);
    for (int t = 1; t < num_threads; ++t) {
        int k = ((t * total) / num_threads) & ~7;
        if (k > cuts.back() && k < total) cuts.push_back(k);
    }
    cuts.push_back(total);
    if (cuts.size() < 3) return bands;  // fewer than 2 bands
    const int nb = int(cuts.size()) - 1;
    bands.reserve(size_t(nb));
    for (int b = 0; b < nb; ++b) {
        const int k0 = cuts[b];
        const int k1 = cuts[b + 1];
        RstBand rb;
        rb.y0 = k0 * idx.scanlines_per_rst;
        rb.y1 = (b + 1 == nb) ? idx.src_h : std::min(idx.src_h, k1 * idx.scanlines_per_rst);
        rb.slice_start = idx.interval_starts[size_t(k0)];
        rb.slice_end = (b + 1 == nb) ? idx.eoi_offset : (idx.interval_starts[size_t(k1)] - 2);
        if (rb.y1 > rb.y0 && rb.slice_end > rb.slice_start) bands.push_back(rb);
    }
    return bands;
}

}  // namespace swimmable
