#pragma once
#include <net.h>
#include <cstdint>
#include <string>
#include <vector>
namespace swimmable {
int default_num_threads();
struct ModelOptions {
    int num_threads = 0;
    ncnn::Allocator* blob_allocator = nullptr;
    ncnn::Allocator* workspace_allocator = nullptr;
    bool use_fp16_packed = true;
    bool use_fp16_storage = true;
    bool use_fp16_arithmetic = true;
    bool use_bf16_storage = false;
    bool use_bf16_packed = false;
};
class Models {
public:
    explicit Models(const std::string& directory, ncnn::Allocator* allocator = nullptr);
    Models(std::string seg_param, std::vector<uint8_t> seg_bin,
           std::string reg_param, std::vector<uint8_t> reg_bin,
           const ModelOptions& options = {});
    Models(const char* seg_param, size_t seg_param_len,
           const uint8_t* seg_bin, size_t seg_bin_len,
           const char* reg_param, size_t reg_param_len,
           const uint8_t* reg_bin, size_t reg_bin_len,
           const ModelOptions& options = {});
    std::vector<uint8_t> segment(const ncnn::Mat& input);
    float regress(const ncnn::Mat& input);
    void warm();
    int num_threads() const { return num_threads_; }
private:
    // Weight buffers must outlive segmenter_ and regressor_ (ncnn::Net references them zero-copy).
    std::vector<uint8_t> seg_bin_, reg_bin_;
    ncnn::Net segmenter_, regressor_;
    int num_threads_ = 4;
    static void configure(ncnn::Net& net, const ModelOptions& options);
    static ncnn::Mat run(ncnn::Net& net, const ncnn::Mat& input, int size);
};
}
