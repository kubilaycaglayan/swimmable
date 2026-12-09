#include "models.h"
#include "mask_layers.h"
#include "latency_profile.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace swimmable {
Models::Models(const std::string& directory,ncnn::Allocator* allocator) {
    auto load=[&](ncnn::Net& net,const char* stem) {
        net.opt.num_threads=4;
        net.opt.blob_allocator=allocator;net.opt.workspace_allocator=allocator;
        net.opt.use_vulkan_compute=false;
        net.opt.use_fp16_packed=false;
        net.opt.use_fp16_storage=false;
        net.opt.use_fp16_arithmetic=false;
        net.opt.use_bf16_storage=false;
        net.opt.use_int8_inference=false;
        net.register_custom_layer("ArgMax",ClassArgMax_layer_creator);
        net.register_custom_layer("Tensor.to",MaskCast_layer_creator);
        const std::string base=directory+"/"+stem;
        if(net.load_param((base+".ncnn.param").c_str()) || net.load_model((base+".ncnn.bin").c_str()))
            throw std::runtime_error("model_load_failed");
    };
    load(segmenter_,"segformer_b0_step1_448");load(regressor_,"regressor_fast_v2.2");
}
ncnn::Mat Models::run(ncnn::Net& net,const std::vector<float>& values,int size) {
    if(values.size()!=size_t(size)*size*3) throw std::invalid_argument("invalid_tensor_shape");
    ncnn::Mat input(size,size,3);
    { SWIM_PROFILE(size==448 ? "segment_tensor_copy" : "regress_tensor_copy");
      for(int c=0;c<3;++c) std::copy_n(values.data()+size_t(c)*size*size,size_t(size)*size,static_cast<float*>(input.channel(c))); }
    auto extractor=net.create_extractor();ncnn::Mat output;
    { SWIM_PROFILE(size==448 ? "segment_ncnn_extract" : "regress_ncnn_extract");
      if(extractor.input("in0",input) || extractor.extract("out0",output)) throw std::runtime_error("model_execution_failed"); }
    if(output.elemsize!=4 || output.elempack!=1) throw std::runtime_error("invalid_output_storage");
    return output;
}
std::vector<uint8_t> Models::segment(const std::vector<float>& input) {
    auto output=run(segmenter_,input,448);
    if(output.w!=448 || output.h!=448 || output.c!=1) throw std::runtime_error("invalid_mask_shape");
    std::vector<uint8_t> mask(448*448);const float* data=output;
    for(size_t i=0;i<mask.size();++i) {
        if(data[i]!=0 && data[i]!=1) throw std::runtime_error("invalid_mask_value");
        mask[i]=data[i]!=0;
    }
    return mask;
}
float Models::regress(const std::vector<float>& input) {
    auto output=run(regressor_,input,224);
    if(output.w!=1 || output.h!=1 || output.c!=1) throw std::runtime_error("invalid_score_shape");
    float score=output[0];
    if(!std::isfinite(score) || score<0 || score>1) throw std::runtime_error("invalid_prediction");
    return score;
}
void Models::warm() {
    segment(std::vector<float>(3*448*448,0));regress(std::vector<float>(3*224*224,0));
}
}
