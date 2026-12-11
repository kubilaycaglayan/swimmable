#include "models.h"
#include "mask_layers.h"
#include "latency_profile.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace swimmable {
void Models::configure(ncnn::Net& net, const ModelOptions& options) {
    net.opt.num_threads = std::max(1, options.num_threads);
    net.opt.blob_allocator = options.blob_allocator;
    net.opt.workspace_allocator = options.workspace_allocator;
    net.opt.use_vulkan_compute = false;
    net.opt.use_fp16_packed = options.use_fp16_packed;
    net.opt.use_fp16_storage = options.use_fp16_storage;
    net.opt.use_fp16_arithmetic = options.use_fp16_arithmetic;
    net.opt.use_bf16_storage = false;
    net.opt.use_int8_inference = false;
    net.register_custom_layer("ArgMax", ClassArgMax_layer_creator);
    net.register_custom_layer("Tensor.to", MaskCast_layer_creator);
}
Models::Models(const std::string& directory, ncnn::Allocator* allocator) {
    ModelOptions options;
    options.blob_allocator = allocator;
    options.workspace_allocator = allocator;
    num_threads_ = options.num_threads;
    auto load = [&](ncnn::Net& net, const char* stem) {
        configure(net, options);
        const std::string base = directory + "/" + stem;
        if (net.load_param((base + ".ncnn.param").c_str()) || net.load_model((base + ".ncnn.bin").c_str()))
            throw std::runtime_error("model_load_failed");
    };
    load(segmenter_, "segformer_b0_step1_448");
    load(regressor_, "regressor_fast_v2.2");
}
Models::Models(std::string seg_param, std::vector<uint8_t> seg_bin,
               std::string reg_param, std::vector<uint8_t> reg_bin,
               const ModelOptions& options)
    : seg_bin_(std::move(seg_bin)), reg_bin_(std::move(reg_bin)), num_threads_(std::max(1, options.num_threads)) {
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
