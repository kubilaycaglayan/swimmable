#include "crop_selector.h"
#include "image.h"
#include "jpeg_lean.h"
#include "models.h"
#include "resize_lean.h"

#include <allocator.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#include <emscripten/heap.h>
#include <malloc.h>
#define SWM_EXPORT extern "C" EMSCRIPTEN_KEEPALIVE
#else
#define SWM_EXPORT extern "C"
#endif

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

size_t current_wasm_heap_bytes() {
#ifdef __EMSCRIPTEN__
    return emscripten_get_heap_size();
#else
    return 0;
#endif
}

struct MallocStats {
    size_t used = 0;
    size_t free_bytes = 0;
};

MallocStats current_malloc_stats() {
#ifdef __EMSCRIPTEN__
    struct mallinfo mi = mallinfo();
    return {static_cast<size_t>(mi.uordblks), static_cast<size_t>(mi.fordblks)};
#else
    return {};
#endif
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (static_cast<unsigned char>(c) >= 0x20) out += c;
    }
    return out;
}

#ifdef SWM_MULTITHREADED
using PoolAllocatorType = ncnn::PoolAllocator;
constexpr bool kMultithreaded = true;
#else
using PoolAllocatorType = ncnn::UnlockedPoolAllocator;
constexpr bool kMultithreaded = false;
#endif

#ifdef __wasm_simd128__
constexpr bool kSimdEnabled = true;
#else
constexpr bool kSimdEnabled = false;
#endif

class TrackingAllocator final : public ncnn::Allocator {
public:
    explicit TrackingAllocator(ncnn::Allocator* inner = nullptr) : inner_(inner) {}

    void set_inner(ncnn::Allocator* inner) { inner_ = inner; }

    void* fastMalloc(size_t size) override {
        void* ptr = inner_ ? inner_->fastMalloc(size) : ncnn::fastMalloc(size);
        if (!ptr) return nullptr;
#ifdef SWM_MULTITHREADED
        std::lock_guard<std::mutex> lock(mu_);
#endif
        sizes_[ptr] = size;
        live_bytes_ += size;
        if (live_bytes_ > peak_live_bytes_) peak_live_bytes_ = live_bytes_;
        if (size > max_single_bytes_) max_single_bytes_ = size;
        ++alloc_count_;
        return ptr;
    }

    void fastFree(void* ptr) override {
        if (!ptr) return;
        {
#ifdef SWM_MULTITHREADED
            std::lock_guard<std::mutex> lock(mu_);
#endif
            auto it = sizes_.find(ptr);
            if (it != sizes_.end()) {
                live_bytes_ -= it->second;
                sizes_.erase(it);
            }
        }
        if (inner_) inner_->fastFree(ptr);
        else ncnn::fastFree(ptr);
    }

    void reset_phase_peak() {
#ifdef SWM_MULTITHREADED
        std::lock_guard<std::mutex> lock(mu_);
#endif
        peak_live_bytes_ = live_bytes_;
        max_single_bytes_ = 0;
        alloc_count_ = 0;
    }

    size_t peak_live_bytes() const { return peak_live_bytes_; }
    size_t live_bytes() const { return live_bytes_; }
    size_t max_single_bytes() const { return max_single_bytes_; }
    uint64_t alloc_count() const { return alloc_count_; }

private:
    ncnn::Allocator* inner_;
#ifdef SWM_MULTITHREADED
    mutable std::mutex mu_;
#endif
    std::unordered_map<void*, size_t> sizes_;
    size_t live_bytes_ = 0;
    size_t peak_live_bytes_ = 0;
    size_t max_single_bytes_ = 0;
    uint64_t alloc_count_ = 0;
};

struct EngineState {
    std::unique_ptr<PoolAllocatorType> shared_allocator;
    std::unique_ptr<TrackingAllocator> blob_tracker;
    std::unique_ptr<TrackingAllocator> workspace_tracker;
    std::unique_ptr<swimmable::Models> models;
    int num_threads = 1;
    bool use_fp16 = false;
    uint64_t allocator_clear_count = 0;
    size_t init_peak_blob_bytes = 0;
    size_t init_peak_ws_bytes = 0;

    std::string last_result_json;
    std::string last_memory_json;
    std::string last_error;

    std::vector<uint8_t> diag_mask448;
    std::vector<uint8_t> diag_mask224;
    std::vector<uint8_t> diag_model_input_jpeg;

    // Lightweight cached segmentation state for live JIT tracked frames (~50 KB)
    bool has_cached_mask = false;
    int cached_mask_w = 0;
    int cached_mask_h = 0;
    int cached_water_pixels = 0;
    std::vector<uint8_t> cached_mask224;
    std::optional<swimmable::Crop> cached_selected;

    void clear_cached_mask() {
        has_cached_mask = false;
        cached_mask_w = 0;
        cached_mask_h = 0;
        cached_water_pixels = 0;
        cached_mask224.clear();
        cached_mask224.shrink_to_fit();
        cached_selected.reset();
    }

    void clear_diagnostics() {
        diag_mask448.clear();
        diag_mask448.shrink_to_fit();
        diag_mask224.clear();
        diag_mask224.shrink_to_fit();
        diag_model_input_jpeg.clear();
        diag_model_input_jpeg.shrink_to_fit();
    }

    void clear_allocators() {
        if (shared_allocator) shared_allocator->clear();
        ++allocator_clear_count;
    }
};

EngineState g_state;

int run_pipeline(swimmable::Image source, const uint8_t* borrowed_rgba, int rgba_w, int rgba_h,
                 double decode_ms, bool return_diagnostics, bool live_jit = false, bool reuse_cached_mask = false,
                 std::vector<uint8_t> pre_resized448 = {}) {
    if (!g_state.models) {
        g_state.last_error = "engine_not_initialized";
        return 1;
    }
    g_state.clear_diagnostics();
    const bool is_rgba = (borrowed_rgba != nullptr);
    const int input_w = is_rgba ? rgba_w : source.width;
    const int input_h = is_rgba ? rgba_h : source.height;
    const size_t heap_before = current_wasm_heap_bytes();
    const auto t_total_start = Clock::now();

    double seg_resize_ms = 0.0;
    double seg_extract_ms = 0.0;
    double mask_resize_ms = 0.0;
    double crop_select_ms = 0.0;
    double crop_lanczos_ms = 0.0;
    double jpeg_roundtrip_ms = 0.0;
    double reg_extract_ms = 0.0;
    double allocator_clear_ms = 0.0;

    size_t heap_after_segment = heap_before;
    size_t seg_blob_peak = 0;
    size_t seg_ws_peak = 0;
    size_t seg_max_alloc = 0;
    uint64_t seg_alloc_count = 0;

    const bool can_reuse = is_rgba && reuse_cached_mask && !return_diagnostics &&
                           g_state.has_cached_mask &&
                           g_state.cached_mask_w == input_w &&
                           g_state.cached_mask_h == input_h &&
                           g_state.cached_mask224.size() == 224 * 224;

    std::vector<uint8_t> mask224;
    int water_pixels = 0;
    std::optional<swimmable::Crop> selected;
    auto t4 = t_total_start;

    if (can_reuse) {
        mask224 = g_state.cached_mask224;
        water_pixels = g_state.cached_water_pixels;
        selected = g_state.cached_selected;
        t4 = Clock::now();
    } else {
        // 1. Segmentation resize + normalize
        auto t0 = Clock::now();
        ncnn::Mat seg_input;
        if (is_rgba) {
            static constexpr float kMean[3] = {0.485f * 255.f, 0.456f * 255.f, 0.406f * 255.f};
            static constexpr float kNorm[3] = {1.f / (0.229f * 255.f), 1.f / (0.224f * 255.f), 1.f / (0.225f * 255.f)};
            if (input_w == 448 && input_h == 448) {
                seg_input = ncnn::Mat::from_pixels(borrowed_rgba, ncnn::Mat::PIXEL_RGBA2RGB, 448, 448);
            } else {
                std::vector<uint8_t> resized_rgba(448 * 448 * 4);
                const size_t src_stride = size_t(input_w) * 4;
                const size_t dst_stride = 448 * 4;
                if (std::max(input_w, input_h) > 448) {
                    swimmable::resize_area_u8(borrowed_rgba, input_w, input_h, src_stride,
                                              resized_rgba.data(), 448, 448, dst_stride, 4);
                } else {
                    swimmable::resize_linear_exact_u8(borrowed_rgba, input_w, input_h, src_stride,
                                                      resized_rgba.data(), 448, 448, dst_stride, 4);
                }
                seg_input = ncnn::Mat::from_pixels(resized_rgba.data(), ncnn::Mat::PIXEL_RGBA2RGB, 448, 448);
            }
            if (seg_input.empty()) throw std::bad_alloc();
            seg_input.substract_mean_normalize(kMean, kNorm);
        } else if (!pre_resized448.empty()) {
            seg_input = swimmable::segmentation_tensor_from_rgb448(pre_resized448.data());
            pre_resized448.clear();
            pre_resized448.shrink_to_fit();
        } else {
            seg_input = swimmable::segmentation_tensor_lean(source);
        }
        auto t1 = Clock::now();
        seg_resize_ms = elapsed_ms(t0, t1);

        // 2. Segmentation inference
        if (g_state.blob_tracker) g_state.blob_tracker->reset_phase_peak();
        if (g_state.workspace_tracker) g_state.workspace_tracker->reset_phase_peak();
        std::vector<uint8_t> mask448 = g_state.models->segment(seg_input);
        seg_input.release();
        g_state.clear_allocators();
        auto t2 = Clock::now();
        seg_extract_ms = elapsed_ms(t1, t2);
        heap_after_segment = current_wasm_heap_bytes();
        seg_blob_peak = g_state.blob_tracker ? g_state.blob_tracker->peak_live_bytes() : 0;
        seg_ws_peak = g_state.workspace_tracker ? g_state.workspace_tracker->peak_live_bytes() : 0;
        seg_max_alloc = std::max(
            g_state.blob_tracker ? g_state.blob_tracker->max_single_bytes() : 0,
            g_state.workspace_tracker ? g_state.workspace_tracker->max_single_bytes() : 0);
        seg_alloc_count =
            (g_state.blob_tracker ? g_state.blob_tracker->alloc_count() : 0) +
            (g_state.workspace_tracker ? g_state.workspace_tracker->alloc_count() : 0);

        // 3. Selector mask 448 -> 224
        mask224 = swimmable::selector_mask_lean(mask448.data());
        auto t3 = Clock::now();
        mask_resize_ms = elapsed_ms(t2, t3);

        for (uint8_t v : mask224) water_pixels += (v != 0);

        // 4. Crop selection
        std::vector<uint8_t> black(224 * 224, 0);
        selected = swimmable::select_crop(mask224.data(), black.data(), 224, 224);
        t4 = Clock::now();
        crop_select_ms = elapsed_ms(t3, t4);

        if (is_rgba && live_jit) {
            g_state.has_cached_mask = true;
            g_state.cached_mask_w = input_w;
            g_state.cached_mask_h = input_h;
            g_state.cached_water_pixels = water_pixels;
            g_state.cached_mask224 = mask224;
            g_state.cached_selected = selected;
        }

        if (return_diagnostics) {
            g_state.diag_mask448 = std::move(mask448);
            g_state.diag_mask224 = mask224;
        } else {
            mask448.clear();
            mask448.shrink_to_fit();
        }
    }

    if (!selected) {
        source = swimmable::Image{};
        auto tc0 = Clock::now();
        g_state.clear_allocators();
        auto tc1 = Clock::now();
        allocator_clear_ms = elapsed_ms(tc0, tc1);
        const double total_ms = decode_ms + elapsed_ms(t_total_start, tc1);
        const size_t heap_after_cleanup = current_wasm_heap_bytes();
        const auto mstats = current_malloc_stats();

        std::ostringstream oss;
        oss << "{"
            << "\"ok\":true,\"no_water\":true,\"score\":null,"
            << "\"water_pixels\":" << water_pixels << ","
            << "\"input_width\":" << input_w << ",\"input_height\":" << input_h << ","
            << "\"has_diagnostics\":" << (return_diagnostics ? "true" : "false") << ","
            << "\"timings\":{"
            << "\"decode_ms\":" << decode_ms << ","
            << "\"seg_resize_ms\":" << seg_resize_ms << ","
            << "\"seg_extract_ms\":" << seg_extract_ms << ","
            << "\"mask_resize_ms\":" << mask_resize_ms << ","
            << "\"crop_select_ms\":" << crop_select_ms << ","
            << "\"crop_lanczos_ms\":0,\"jpeg_roundtrip_ms\":0,\"reg_extract_ms\":0,"
            << "\"allocator_clear_ms\":" << allocator_clear_ms << ","
            << "\"total_ms\":" << total_ms << "},"
            << "\"memory\":{"
            << "\"heap_before_bytes\":" << heap_before << ","
            << "\"heap_after_segment_bytes\":" << heap_after_segment << ","
            << "\"heap_after_regress_bytes\":" << heap_after_segment << ","
            << "\"heap_after_cleanup_bytes\":" << heap_after_cleanup << ","
            << "\"malloc_used_bytes\":" << mstats.used << ","
            << "\"malloc_free_bytes\":" << mstats.free_bytes << ","
            << "\"seg_blob_peak_bytes\":" << seg_blob_peak << ","
            << "\"seg_ws_peak_bytes\":" << seg_ws_peak << ","
            << "\"seg_max_alloc_bytes\":" << seg_max_alloc << ","
            << "\"seg_alloc_count\":" << seg_alloc_count << ","
            << "\"allocator_cleared\":true}"
            << "}";
        g_state.last_result_json = oss.str();
        return 0;
    }

    // 5. Crop Lanczos4 resize + mask apply
    const auto box = selected->box;
    const int x0 = std::clamp(int(std::floor(double(box[0]) * input_w / 224.0)), 0, input_w);
    const int x1 = std::max(x0 + 1, std::min(input_w, int(std::ceil(double(box[2]) * input_w / 224.0))));
    const int y0 = std::clamp(int(std::floor(double(box[1]) * input_h / 224.0)), 0, input_h);
    const int y1 = std::max(y0 + 1, std::min(input_h, int(std::ceil(double(box[3]) * input_h / 224.0))));
    const double scale = std::min(224.0 / (x1 - x0), 224.0 / (y1 - y0));
    const int w = std::clamp(int(std::nearbyint((x1 - x0) * scale)), 1, 224);
    const int h = std::clamp(int(std::nearbyint((y1 - y0) * scale)), 1, 224);
    const int ox = (224 - w) / 2;
    const int oy = (224 - h) / 2;

    swimmable::Image canvas{224, 224, swimmable::PixelBuffer(224 * 224 * 3, 0)};
    const size_t dst_stride = 224 * 3;
    uint8_t* dst_roi = canvas.pixels.data() + size_t(oy) * dst_stride + size_t(ox) * 3;

    std::vector<uint8_t> resized_mask(size_t(w) * size_t(h));
    const uint8_t* mask_roi = mask224.data() + size_t(box[1]) * 224 + size_t(box[0]);
    swimmable::resize_nearest_exact_u8(mask_roi, box[2] - box[0], box[3] - box[1], 224,
                                       resized_mask.data(), w, h, size_t(w), 1);

    if (is_rgba) {
        std::vector<uint8_t> rgba_roi_dst(size_t(w) * size_t(h) * 4);
        const size_t src_stride = size_t(input_w) * 4;
        const uint8_t* src_roi = borrowed_rgba + size_t(y0) * src_stride + size_t(x0) * 4;
        swimmable::resize_lanczos4_u8(src_roi, x1 - x0, y1 - y0, src_stride,
                                      rgba_roi_dst.data(), w, h, size_t(w) * 4, 4);
        for (int y = 0; y < h; ++y) {
            uint8_t* row = dst_roi + size_t(y) * dst_stride;
            const uint8_t* srow = rgba_roi_dst.data() + size_t(y) * size_t(w) * 4;
            const uint8_t* mrow = resized_mask.data() + size_t(y) * size_t(w);
            for (int x = 0; x < w; ++x) {
                if (mrow[x]) {
                    row[size_t(x) * 3 + 0] = srow[size_t(x) * 4 + 0];
                    row[size_t(x) * 3 + 1] = srow[size_t(x) * 4 + 1];
                    row[size_t(x) * 3 + 2] = srow[size_t(x) * 4 + 2];
                }
            }
        }
    } else {
        const size_t src_stride = size_t(source.width) * 3;
        const uint8_t* src_roi = source.pixels.data() + size_t(y0) * src_stride + size_t(x0) * 3;
        swimmable::resize_lanczos4_u8(src_roi, x1 - x0, y1 - y0, src_stride, dst_roi, w, h, dst_stride, 3);
        // Release large source image immediately before mask/JPEG/regression.
        source = swimmable::Image{};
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
    }
    auto t5 = Clock::now();
    crop_lanczos_ms = elapsed_ms(t4, t5);

    // 6. Q95 4:4:4 JPEG round-trip + regression tensor (skipped in live JIT mode)
    ncnn::Mat reg_input;
    if (live_jit && !return_diagnostics) {
        reg_input = swimmable::regression_tensor_lean(canvas);
        canvas = swimmable::Image{};
    } else {
        std::vector<uint8_t> jpeg = swimmable::encode_jpeg_memory_lean(canvas);
        canvas = swimmable::Image{};
        swimmable::Image decoded_input = swimmable::decode_jpeg_memory_exif(jpeg.data(), jpeg.size());
        reg_input = swimmable::regression_tensor_lean(decoded_input);
        decoded_input = swimmable::Image{};
        if (return_diagnostics) {
            g_state.diag_model_input_jpeg = std::move(jpeg);
        } else {
            jpeg.clear();
            jpeg.shrink_to_fit();
        }
    }
    auto t6 = Clock::now();
    jpeg_roundtrip_ms = elapsed_ms(t5, t6);

    // 7. Regression inference
    if (g_state.blob_tracker) g_state.blob_tracker->reset_phase_peak();
    if (g_state.workspace_tracker) g_state.workspace_tracker->reset_phase_peak();
    const float score = g_state.models->regress(reg_input);
    reg_input.release();
    auto t7 = Clock::now();
    reg_extract_ms = elapsed_ms(t6, t7);
    const size_t heap_after_regress = current_wasm_heap_bytes();
    const size_t reg_blob_peak = g_state.blob_tracker ? g_state.blob_tracker->peak_live_bytes() : 0;
    const size_t reg_ws_peak = g_state.workspace_tracker ? g_state.workspace_tracker->peak_live_bytes() : 0;

    // 8. Clear ncnn allocator pools explicitly after every capture
    g_state.clear_allocators();
    auto t8 = Clock::now();
    allocator_clear_ms = elapsed_ms(t7, t8);
    const double total_ms = decode_ms + elapsed_ms(t_total_start, t8);
    const size_t heap_after_cleanup = current_wasm_heap_bytes();
    const auto mstats = current_malloc_stats();

    std::ostringstream oss;
    oss.precision(7);
    oss << "{"
        << "\"ok\":true,\"no_water\":false,\"score\":" << score << ","
        << "\"crop_box\":[" << box[0] << "," << box[1] << "," << box[2] << "," << box[3] << "],"
        << "\"source_box\":[" << x0 << "," << y0 << "," << x1 << "," << y1 << "],"
        << "\"fit\":[" << w << "," << h << "," << ox << "," << oy << "],"
        << "\"water_pixels\":" << water_pixels << ","
        << "\"input_width\":" << input_w << ",\"input_height\":" << input_h << ","
        << "\"has_diagnostics\":" << (return_diagnostics ? "true" : "false") << ","
        << "\"seg_skipped\":" << (can_reuse ? "true" : "false") << ","
        << "\"timings\":{"
        << "\"decode_ms\":" << decode_ms << ","
        << "\"seg_resize_ms\":" << seg_resize_ms << ","
        << "\"seg_extract_ms\":" << seg_extract_ms << ","
        << "\"mask_resize_ms\":" << mask_resize_ms << ","
        << "\"crop_select_ms\":" << crop_select_ms << ","
        << "\"crop_lanczos_ms\":" << crop_lanczos_ms << ","
        << "\"jpeg_roundtrip_ms\":" << jpeg_roundtrip_ms << ","
        << "\"reg_extract_ms\":" << reg_extract_ms << ","
        << "\"allocator_clear_ms\":" << allocator_clear_ms << ","
        << "\"total_ms\":" << total_ms << "},"
        << "\"memory\":{"
        << "\"heap_before_bytes\":" << heap_before << ","
        << "\"heap_after_segment_bytes\":" << heap_after_segment << ","
        << "\"heap_after_regress_bytes\":" << heap_after_regress << ","
        << "\"heap_after_cleanup_bytes\":" << heap_after_cleanup << ","
        << "\"malloc_used_bytes\":" << mstats.used << ","
        << "\"malloc_free_bytes\":" << mstats.free_bytes << ","
        << "\"seg_blob_peak_bytes\":" << seg_blob_peak << ","
        << "\"seg_ws_peak_bytes\":" << seg_ws_peak << ","
        << "\"seg_max_alloc_bytes\":" << seg_max_alloc << ","
        << "\"seg_alloc_count\":" << seg_alloc_count << ","
        << "\"reg_blob_peak_bytes\":" << reg_blob_peak << ","
        << "\"reg_ws_peak_bytes\":" << reg_ws_peak << ","
        << "\"allocator_cleared\":true}"
        << "}";
    g_state.last_result_json = oss.str();
    return 0;
}

}  // namespace

SWM_EXPORT int swm_init(const char* seg_param, int seg_param_len,
                        const uint8_t* seg_bin, int seg_bin_len,
                        const char* reg_param, int reg_param_len,
                        const uint8_t* reg_bin, int reg_bin_len,
                        int num_threads, int use_fp16) {
    try {
        g_state.last_error.clear();
        g_state.models.reset();
        g_state.clear_diagnostics();

        g_state.shared_allocator.reset();
        g_state.blob_tracker = std::make_unique<TrackingAllocator>(nullptr);
        g_state.workspace_tracker = std::make_unique<TrackingAllocator>(nullptr);

        const int clamped_threads = kMultithreaded ? std::clamp(num_threads, 1, 4) : 1;
        swimmable::ModelOptions opts;
        opts.num_threads = clamped_threads;
        opts.blob_allocator = g_state.blob_tracker.get();
        opts.workspace_allocator = g_state.workspace_tracker.get();
        opts.use_fp16_packed = (use_fp16 != 0);
        opts.use_fp16_storage = (use_fp16 != 0);
        opts.use_fp16_arithmetic = (use_fp16 != 0);

        g_state.models = std::make_unique<swimmable::Models>(
            seg_param, static_cast<size_t>(seg_param_len),
            seg_bin, static_cast<size_t>(seg_bin_len),
            reg_param, static_cast<size_t>(reg_param_len),
            reg_bin, static_cast<size_t>(reg_bin_len),
            opts);
        g_state.init_peak_blob_bytes = g_state.blob_tracker->peak_live_bytes();
        g_state.init_peak_ws_bytes = g_state.workspace_tracker->peak_live_bytes();
        g_state.num_threads = clamped_threads;
        g_state.use_fp16 = (use_fp16 != 0);
        g_state.clear_allocators();
        return 0;
    } catch (const std::exception& e) {
        g_state.last_error = e.what();
        return 1;
    } catch (...) {
        g_state.last_error = "unknown_init_error";
        return 1;
    }
}

SWM_EXPORT int swm_predict_jpeg(const uint8_t* jpeg_bytes, int jpeg_len, int return_diagnostics) {
    try {
        g_state.last_error.clear();
        const auto t0 = Clock::now();
#ifdef SWM_MULTITHREADED
        swimmable::Image img = swimmable::decode_jpeg_memory_exif(jpeg_bytes, static_cast<size_t>(jpeg_len));
        const auto t1 = Clock::now();
        return run_pipeline(std::move(img), nullptr, 0, 0, elapsed_ms(t0, t1), return_diagnostics != 0);
#else
        swimmable::DecodedJpegWithResize decoded = swimmable::decode_jpeg_memory_exif_and_resize448(jpeg_bytes, static_cast<size_t>(jpeg_len));
        const auto t1 = Clock::now();
        return run_pipeline(std::move(decoded.image), nullptr, 0, 0, elapsed_ms(t0, t1),
                            return_diagnostics != 0, false, false, std::move(decoded.resized448));
#endif
    } catch (const std::exception& e) {
        g_state.clear_allocators();
        g_state.last_error = e.what();
        return 1;
    } catch (...) {
        g_state.clear_allocators();
        g_state.last_error = "unknown_predict_jpeg_error";
        return 1;
    }
}

SWM_EXPORT int swm_predict_rgba(const uint8_t* rgba_bytes, int width, int height, int flags) {
    try {
        g_state.last_error.clear();
        if (!rgba_bytes || width <= 0 || height <= 0 || uint64_t(width) * uint64_t(height) > 50000000ULL) {
            g_state.last_error = "invalid_rgba_dimensions";
            return 1;
        }
        const bool return_diagnostics = (flags & 1) != 0;
        const bool live_jit = (flags & 2) != 0;
        const bool reuse_cached_mask = (flags & 4) != 0;
        return run_pipeline(swimmable::Image{}, rgba_bytes, width, height, 0.0,
                            return_diagnostics, live_jit, reuse_cached_mask);
    } catch (const std::exception& e) {
        g_state.clear_allocators();
        g_state.last_error = e.what();
        return 1;
    } catch (...) {
        g_state.clear_allocators();
        g_state.last_error = "unknown_predict_rgba_error";
        return 1;
    }
}

SWM_EXPORT void swm_reset_allocators() {
    g_state.clear_diagnostics();
    g_state.clear_cached_mask();
    g_state.clear_allocators();
}

SWM_EXPORT void swm_clear_diagnostics() {
    g_state.clear_diagnostics();
}

SWM_EXPORT const char* swm_get_memory_stats() {
    const size_t heap_bytes = current_wasm_heap_bytes();
    const auto mstats = current_malloc_stats();
    std::ostringstream oss;
    oss << "{"
        << "\"wasm_heap_bytes\":" << heap_bytes << ","
        << "\"malloc_used_bytes\":" << mstats.used << ","
        << "\"malloc_free_bytes\":" << mstats.free_bytes << ","
        << "\"allocator_clear_count\":" << g_state.allocator_clear_count << ","
        << "\"initialized\":" << (g_state.models ? "true" : "false") << ","
        << "\"multithreaded\":" << (kMultithreaded ? "true" : "false") << ","
        << "\"simd_enabled\":" << (kSimdEnabled ? "true" : "false") << ","
        << "\"num_threads\":" << g_state.num_threads << ","
        << "\"use_fp16\":" << (g_state.use_fp16 ? "true" : "false") << ","
        << "\"init_peak_blob_bytes\":" << g_state.init_peak_blob_bytes << ","
        << "\"init_peak_ws_bytes\":" << g_state.init_peak_ws_bytes
        << "}";
    g_state.last_memory_json = oss.str();
    return g_state.last_memory_json.c_str();
}

SWM_EXPORT void swm_dispose() {
    g_state.models.reset();
    g_state.clear_diagnostics();
    g_state.clear_cached_mask();
    g_state.clear_allocators();
    g_state.blob_tracker.reset();
    g_state.workspace_tracker.reset();
    g_state.shared_allocator.reset();
    g_state.last_result_json.clear();
    g_state.last_memory_json.clear();
    g_state.last_error.clear();
}

SWM_EXPORT const char* swm_result_ptr() { return g_state.last_result_json.c_str(); }
SWM_EXPORT int swm_result_len() { return static_cast<int>(g_state.last_result_json.size()); }
SWM_EXPORT const char* swm_error_ptr() { return g_state.last_error.c_str(); }
SWM_EXPORT const uint8_t* swm_diag_mask448_ptr() { return g_state.diag_mask448.empty() ? nullptr : g_state.diag_mask448.data(); }
SWM_EXPORT int swm_diag_mask448_len() { return static_cast<int>(g_state.diag_mask448.size()); }
SWM_EXPORT const uint8_t* swm_diag_mask224_ptr() { return g_state.diag_mask224.empty() ? nullptr : g_state.diag_mask224.data(); }
SWM_EXPORT int swm_diag_mask224_len() { return static_cast<int>(g_state.diag_mask224.size()); }
SWM_EXPORT const uint8_t* swm_diag_jpeg_ptr() { return g_state.diag_model_input_jpeg.empty() ? nullptr : g_state.diag_model_input_jpeg.data(); }
SWM_EXPORT int swm_diag_jpeg_len() { return static_cast<int>(g_state.diag_model_input_jpeg.size()); }
