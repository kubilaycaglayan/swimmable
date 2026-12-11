#include "image.h"
#include "jpeg_lean.h"
#include "models.h"
#include "preprocess.h"
#include "resize_lean.h"
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::vector<uint8_t> read_bytes(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), {});
}

swimmable::Image make_pattern(int w, int h) {
    swimmable::Image img{w, h, swimmable::PixelBuffer(size_t(w) * size_t(h) * 3)};
    uint32_t state = 0x12345678u ^ (uint32_t(w) << 16) ^ uint32_t(h);
    for (size_t i = 0; i < img.pixels.size(); ++i) {
        state = state * 1664525u + 1013904223u;
        img.pixels[i] = uint8_t((state >> 24) & 0xFF);
    }
    return img;
}

void assert_equal_u8(const char* name, const uint8_t* a, const uint8_t* b, size_t n) {
    size_t diffs = 0;
    int max_diff = 0;
    for (size_t i = 0; i < n; ++i) {
        int d = std::abs(int(a[i]) - int(b[i]));
        if (d > 0) {
            ++diffs;
            if (d > max_diff) max_diff = d;
        }
    }
    if (diffs > 0) {
        std::cerr << "FAIL " << name << ": diffs=" << diffs << "/" << n << " max_diff=" << max_diff << "\n";
        std::exit(1);
    }
    std::cout << "PASS " << name << " (" << n << " bytes exact match)\n";
}

void assert_equal_mat(const char* name, const ncnn::Mat& a, const ncnn::Mat& b) {
    if (a.w != b.w || a.h != b.h || a.c != b.c) {
        std::cerr << "FAIL " << name << ": shape mismatch\n";
        std::exit(1);
    }
    size_t diffs = 0;
    float max_diff = 0.f;
    for (int c = 0; c < a.c; ++c) {
        const float* pa = a.channel(c);
        const float* pb = b.channel(c);
        for (int i = 0; i < a.w * a.h; ++i) {
            float d = std::fabs(pa[i] - pb[i]);
            if (d > 0.f) {
                ++diffs;
                if (d > max_diff) max_diff = d;
            }
        }
    }
    if (diffs > 0) {
        std::cerr << "FAIL " << name << ": diffs=" << diffs << " max_diff=" << max_diff << "\n";
        std::exit(1);
    }
    std::cout << "PASS " << name << " (exact tensor match)\n";
}

void check_resize(const char* name, int sw, int sh, int dw, int dh, int cn, int cv_mode) {
    std::vector<uint8_t> src(size_t(sw) * size_t(sh) * size_t(cn));
    uint32_t state = 0x9E3779B9u ^ uint32_t(sw * 31 + sh * 17 + dw * 13 + dh * 7 + cn);
    for (auto& v : src) {
        state = state * 1664525u + 1013904223u;
        v = uint8_t(state >> 24);
    }
    cv::Mat cv_src(sh, sw, cn == 1 ? CV_8UC1 : CV_8UC3, src.data());
    cv::Mat cv_dst;
    cv::resize(cv_src, cv_dst, {dw, dh}, 0, 0, cv_mode);

    std::vector<uint8_t> lean_dst(size_t(dw) * size_t(dh) * size_t(cn));
    if (cv_mode == cv::INTER_NEAREST_EXACT) {
        swimmable::resize_nearest_exact_u8(src.data(), sw, sh, size_t(sw) * cn, lean_dst.data(), dw, dh, size_t(dw) * cn, cn);
    } else if (cv_mode == cv::INTER_LINEAR_EXACT) {
        swimmable::resize_linear_exact_u8(src.data(), sw, sh, size_t(sw) * cn, lean_dst.data(), dw, dh, size_t(dw) * cn, cn);
    } else if (cv_mode == cv::INTER_AREA) {
        swimmable::resize_area_u8(src.data(), sw, sh, size_t(sw) * cn, lean_dst.data(), dw, dh, size_t(dw) * cn, cn);
    } else if (cv_mode == cv::INTER_LANCZOS4) {
        swimmable::resize_lanczos4_u8(src.data(), sw, sh, size_t(sw) * cn, lean_dst.data(), dw, dh, size_t(dw) * cn, cn);
    }
    assert_equal_u8(name, cv_dst.data, lean_dst.data(), lean_dst.size());
}

}  // namespace

int main(int argc, char** argv) {
    // 1. Direct resize parity across all 4 modes and edge-case dimensions.
    check_resize("INTER_NEAREST_EXACT 448->224 c1", 448, 448, 224, 224, 1, cv::INTER_NEAREST_EXACT);
    check_resize("INTER_NEAREST_EXACT 137x91->224x149 c1", 137, 91, 224, 149, 1, cv::INTER_NEAREST_EXACT);
    check_resize("INTER_LINEAR_EXACT 320x240->448x448 c3", 320, 240, 448, 448, 3, cv::INTER_LINEAR_EXACT);
    check_resize("INTER_LINEAR_EXACT 448x448->224x224 c3", 448, 448, 224, 224, 3, cv::INTER_LINEAR_EXACT);
    check_resize("INTER_AREA 720x1280->448x448 c3", 720, 1280, 448, 448, 3, cv::INTER_AREA);
    check_resize("INTER_AREA 896x896->448x448 c3 (fast)", 896, 896, 448, 448, 3, cv::INTER_AREA);
    check_resize("INTER_AREA 4032x3024->448x448 c3", 4032, 3024, 448, 448, 3, cv::INTER_AREA);
    check_resize("INTER_AREA 720x300->448x448 c3 (mixed)", 720, 300, 448, 448, 3, cv::INTER_AREA);
    check_resize("INTER_LANCZOS4 512x384->224x168 c3", 512, 384, 224, 168, 3, cv::INTER_LANCZOS4);
    check_resize("INTER_LANCZOS4 100x80->224x179 c3", 100, 80, 224, 179, 3, cv::INTER_LANCZOS4);

    // 2. Full preprocessing parity against OpenCV preprocess.cpp on synthetic images.
    for (auto [w, h] : std::vector<std::pair<int, int>>{{720, 1280}, {320, 240}, {1600, 1200}}) {
        auto img = make_pattern(w, h);
        auto t_cv = swimmable::segmentation_tensor(img);
        auto t_lean = swimmable::segmentation_tensor_lean(img);
        assert_equal_mat("segmentation_tensor", t_cv, t_lean);
    }

    // 3. Optional real JPEG + model end-to-end parity if arguments are passed:
    //    resize-parity-test <jpeg_path> <model_dir>
    if (argc >= 3) {
        const std::string jpeg_path = argv[1];
        const std::string model_dir = argv[2];
        auto raw_bytes = read_bytes(jpeg_path);
        auto img_cv = swimmable::decode_jpeg(jpeg_path);
        auto img_lean = swimmable::decode_jpeg_memory_exif(raw_bytes.data(), raw_bytes.size());
        if (img_cv.width != img_lean.width || img_cv.height != img_lean.height) {
            std::cerr << "FAIL jpeg decode dims mismatch\n";
            return 1;
        }
        assert_equal_u8("decode_jpeg_memory_exif", img_cv.pixels.data(), img_lean.pixels.data(), img_cv.pixels.size());

        auto seg_t_cv = swimmable::segmentation_tensor(img_cv);
        auto seg_t_lean = swimmable::segmentation_tensor_lean(img_lean);
        assert_equal_mat("real_jpeg_seg_tensor", seg_t_cv, seg_t_lean);

        // Compare file-loaded Models vs memory-loaded Models.
        swimmable::Models file_models(model_dir);
        auto read_str = [](const std::string& p) {
            std::ifstream f(p, std::ios::binary);
            return std::string(std::istreambuf_iterator<char>(f), {});
        };
        swimmable::Models mem_models(
            read_str(model_dir + "/segformer_b0_step1_448.ncnn.param"),
            read_bytes(model_dir + "/segformer_b0_step1_448.ncnn.bin"),
            read_str(model_dir + "/regressor_fast_v2.2.ncnn.param"),
            read_bytes(model_dir + "/regressor_fast_v2.2.ncnn.bin")
        );

        auto mask_cv = file_models.segment(seg_t_cv);
        auto mask_lean = mem_models.segment(seg_t_lean);
        assert_equal_u8("real_jpeg_mask448", mask_cv.data(), mask_lean.data(), mask_cv.size());

        auto smask_cv = swimmable::selector_mask(mask_cv.data());
        auto smask_lean = swimmable::selector_mask_lean(mask_lean.data());
        assert_equal_u8("real_jpeg_mask224", smask_cv.data(), smask_lean.data(), smask_cv.size());

        auto crop_cv = swimmable::prepare_crop(img_cv, smask_cv.data());
        auto crop_lean = swimmable::prepare_crop_lean(img_lean, smask_lean.data());
        if (crop_cv.has_value() != crop_lean.has_value()) {
            std::cerr << "FAIL prepare_crop presence mismatch\n";
            return 1;
        }
        if (crop_cv) {
            assert_equal_u8("real_jpeg_crop_canvas", crop_cv->canvas.pixels.data(), crop_lean->canvas.pixels.data(), crop_cv->canvas.pixels.size());
            auto jpg_cv = swimmable::encode_jpeg_memory(crop_cv->canvas);
            auto jpg_lean = swimmable::encode_jpeg_memory_lean(crop_lean->canvas);
            assert_equal_u8("real_jpeg_roundtrip_bytes", jpg_cv.data(), jpg_lean.data(), jpg_cv.size());
            auto rt_cv = swimmable::decode_jpeg_memory(jpg_cv);
            auto rt_lean = swimmable::decode_jpeg_memory_exif(jpg_lean.data(), jpg_lean.size());
            assert_equal_u8("real_jpeg_roundtrip_rgb", rt_cv.pixels.data(), rt_lean.pixels.data(), rt_cv.pixels.size());
            float score_cv = file_models.regress(swimmable::regression_tensor(rt_cv));
            float score_lean = mem_models.regress(swimmable::regression_tensor_lean(rt_lean));
            std::cout << "score_cv=" << score_cv << " score_lean=" << score_lean << " diff=" << std::fabs(score_cv - score_lean) << "\n";
            if (std::fabs(score_cv - score_lean) > 1e-6f) {
                std::cerr << "FAIL score mismatch\n";
                return 1;
            }
        }
    }
    std::cout << "ALL PARITY CHECKS PASSED\n";
    return 0;
}
