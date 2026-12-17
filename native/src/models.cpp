#include "models.h"
#include "mask_layers.h"
#include "latency_profile.h"
#include <datareader.h>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#if defined(__linux__) && !defined(__EMSCRIPTEN__)
#include <filesystem>
#include <fstream>
#include <set>
#include <utility>
#endif
#include <stdexcept>
#include <thread>
namespace swimmable {
int default_num_threads() {
    if (const char* env = std::getenv("SWIMMABLE_THREADS")) {
        char* end = nullptr;
        long val = std::strtol(env, &end, 10);
        if (end && end != env && val > 0) return int(std::min<long>(val, 64));
    }
#if defined(__linux__) && !defined(__EMSCRIPTEN__)
    std::set<std::pair<int, int>> cores;
    std::error_code ec;
    const std::filesystem::path cpu_root("/sys/devices/system/cpu");
    if (std::filesystem::exists(cpu_root, ec)) {
        for (const auto& entry : std::filesystem::directory_iterator(cpu_root, ec)) {
            const auto name = entry.path().filename().string();
            if (name.rfind("cpu", 0) != 0 || name.size() <= 3 || !std::isdigit(static_cast<unsigned char>(name[3])))
                continue;
            std::ifstream pkg_f(entry.path() / "topology/physical_package_id");
            std::ifstream core_f(entry.path() / "topology/core_id");
            int pkg = 0, core = 0;
            if (pkg_f >> pkg && core_f >> core) cores.emplace(pkg, core);
        }
    }
    if (!cores.empty()) return std::clamp(int(cores.size()), 1, 4);
#endif
    const unsigned hc = std::thread::hardware_concurrency();
    if (hc <= 1) return 1;
    return std::clamp(int(hc > 4 ? hc / 2 : hc), 1, 4);
}
namespace {
class BufferDataReader final : public ncnn::DataReader {
public:
    BufferDataReader(const uint8_t* data, size_t size) : data_(data), size_(size), pos_(0) {}
    size_t read(void* buf, size_t size) const override {
        const size_t avail = pos_ < size_ ? size_ - pos_ : 0;
        const size_t n = std::min(size, avail);
        if (n > 0) {
            std::memcpy(buf, data_ + pos_, n);
            pos_ += n;
        }
        return n;
    }
private:
    const uint8_t* data_;
    size_t size_;
    mutable size_t pos_;
};
}  // namespace
void Models::configure(ncnn::Net& net, const ModelOptions& options) {
    const int threads = options.num_threads > 0 ? options.num_threads : default_num_threads();
    net.opt.num_threads = std::max(1, threads);
    net.opt.blob_allocator = options.blob_allocator;
    net.opt.workspace_allocator = options.workspace_allocator;
    net.opt.use_vulkan_compute = false;
    net.opt.use_fp16_packed = options.use_fp16_packed;
    net.opt.use_fp16_storage = options.use_fp16_storage;
    net.opt.use_fp16_arithmetic = options.use_fp16_arithmetic;
    net.opt.use_bf16_storage = options.use_bf16_storage;
    net.opt.use_bf16_packed = options.use_bf16_packed;
    net.opt.use_int8_inference = false;
    net.register_custom_layer("ArgMax", ClassArgMax_layer_creator);
    net.register_custom_layer("Tensor.to", MaskCast_layer_creator);
    net.register_custom_layer("InterpAdd", InterpAdd_layer_creator);
    net.register_custom_layer("ReLUConv1x1Head", ReLUConv1x1Head_layer_creator);
    net.register_custom_layer("FusedTiledDecodeHead", FusedTiledDecodeHead_layer_creator);
    net.register_custom_layer("ConvDW3x3GELU_HWC", ConvDW3x3GELU_HWC_layer_creator);
    net.register_custom_layer("SRConvLN_HWC", SRConvLN_HWC_layer_creator);
    net.register_custom_layer("SEBlockSwish", SEBlockSwish_layer_creator);
    net.register_custom_layer("MixFFN_HWC", MixFFN_HWC_layer_creator);
}
Models::Models(const std::string& directory, ncnn::Allocator* allocator) {
    ModelOptions options;
    options.num_threads = default_num_threads();
    options.blob_allocator = allocator;
    options.workspace_allocator = allocator;
    num_threads_ = options.num_threads;
    auto load = [&](ncnn::Net& net, const char* stem, const ModelOptions& opts) {
        configure(net, opts);
        const std::string base = directory + "/" + stem;
        if (net.load_param((base + ".ncnn.param").c_str()) || net.load_model((base + ".ncnn.bin").c_str()))
            throw std::runtime_error("model_load_failed");
    };
    load(segmenter_, "segformer_b0_step1_448", options);
    ModelOptions reg_options = options;
    reg_options.use_bf16_storage = true;
    reg_options.use_bf16_packed = true;
    load(regressor_, "regressor_fast_v2.2", reg_options);
}
Models::Models(std::string seg_param, std::vector<uint8_t> seg_bin,
               std::string reg_param, std::vector<uint8_t> reg_bin,
               const ModelOptions& options)
    : seg_bin_(std::move(seg_bin)), reg_bin_(std::move(reg_bin)),
      num_threads_(options.num_threads > 0 ? options.num_threads : default_num_threads()) {
    if (seg_param.empty() || seg_bin_.empty() || reg_param.empty() || reg_bin_.empty())
        throw std::invalid_argument("empty_model_buffer");
    auto load_mem = [&](ncnn::Net& net, const std::string& param, const std::vector<uint8_t>& bin) {
        configure(net, options);
        if (net.load_param_mem(param.c_str()) != 0)
            throw std::runtime_error("model_param_load_failed");
        if (net.load_model(bin.data()) == 0)
            throw std::runtime_error("model_weights_load_failed");
    };
    load_mem(segmenter_, seg_param, seg_bin_);
    load_mem(regressor_, reg_param, reg_bin_);
}
Models::Models(const char* seg_param, size_t seg_param_len,
               const uint8_t* seg_bin, size_t seg_bin_len,
               const char* reg_param, size_t reg_param_len,
               const uint8_t* reg_bin, size_t reg_bin_len,
               const ModelOptions& options)
    : num_threads_(options.num_threads > 0 ? options.num_threads : default_num_threads()) {
    if (!seg_param || seg_param_len == 0 || !seg_bin || seg_bin_len == 0 ||
        !reg_param || reg_param_len == 0 || !reg_bin || reg_bin_len == 0)
        throw std::invalid_argument("empty_model_buffer");
    auto load_stream = [&](ncnn::Net& net, const char* param, size_t param_len,
                           const uint8_t* bin, size_t bin_len, const ModelOptions& net_opts) {
        configure(net, net_opts);
        std::string param_str(param, param_len);
        if (net.load_param_mem(param_str.c_str()) != 0)
            throw std::runtime_error("model_param_load_failed");
        BufferDataReader dr(bin, bin_len);
        if (net.load_model(dr) != 0)
            throw std::runtime_error("model_weights_load_failed");
    };
    ModelOptions seg_opts = options;
    seg_opts.use_bf16_storage = false;
    seg_opts.use_bf16_packed = false;
    ModelOptions reg_opts = options;
    reg_opts.use_bf16_storage = true;
    reg_opts.use_bf16_packed = true;
    load_stream(segmenter_, seg_param, seg_param_len, seg_bin, seg_bin_len, seg_opts);
    load_stream(regressor_, reg_param, reg_param_len, reg_bin, reg_bin_len, reg_opts);
}
 ncnn::Mat Models::run(ncnn::Net& net,const ncnn::Mat& input,int size) {
    if(input.w!=size || input.h!=size || input.c!=3 || input.elemsize!=4 || input.elempack!=1)
        throw std::invalid_argument("invalid_tensor_shape");
    auto extractor=net.create_extractor();ncnn::Mat output;
    { SWIM_PROFILE(size==448 ? "segment_ncnn_extract" : "regress_ncnn_extract");
      if(extractor.input("in0",input) || extractor.extract("out0",output)) throw std::runtime_error("model_execution_failed"); }
    if(output.elemsize!=4 || output.elempack!=1) throw std::runtime_error("invalid_output_storage");
    return output;
}
std::vector<uint8_t> Models::segment(const ncnn::Mat& input) {
    auto output=run(segmenter_,input,448);
    if(output.w!=448 || output.h!=448 || output.c!=1) throw std::runtime_error("invalid_mask_shape");
    std::vector<uint8_t> mask(448*448);const float* data=output;
    for(size_t i=0;i<mask.size();++i) {
        if(data[i]!=0 && data[i]!=1) throw std::runtime_error("invalid_mask_value");
        mask[i]=data[i]!=0;
    }
    return mask;
}
float Models::regress(const ncnn::Mat& input) {
    auto output=run(regressor_,input,224);
    if(output.w!=1 || output.h!=1 || output.c!=1) throw std::runtime_error("invalid_score_shape");
    float score=output[0];
    if(!std::isfinite(score) || score<0 || score>1) throw std::runtime_error("invalid_prediction");
    return score;
}
void Models::warm() {
    ncnn::Mat segment_input(448,448,3),regress_input(224,224,3);
    segment_input.fill(0.f);regress_input.fill(0.f);
    segment(segment_input);regress(regress_input);
}
}
