#include "inference.h"
#include "preprocess.h"
#include "latency_profile.h"
#include <chrono>
#include <filesystem>
#include <cstdlib>
#include <fstream>
#include <future>
#include <iostream>
namespace swimmable {
namespace {
void trace_rss(const char* stage) {
    if(!std::getenv("SWIMMABLE_TRACE_RSS")) return;
    std::ifstream status("/proc/self/status");
    std::string line;
    while(std::getline(status,line))
        if(line.rfind("VmRSS:",0)==0 || line.rfind("VmHWM:",0)==0)
            std::cerr<<"rss "<<stage<<' '<<line<<'\n';
}
}
std::optional<Prediction> predict_photo(Models& models,const std::string& original,const std::string& model_input,const std::string& diagnostics,Image* deferred_release) {
    SWIM_PROFILE("request_core");
    using Clock=std::chrono::steady_clock;
    auto start=Clock::now();
    Image source;
    { SWIM_PROFILE("decode_image"); source=decode_image(original); }
    trace_rss("decoded");
    ncnn::Mat segment_input;
    { SWIM_PROFILE("segmentation_tensor"); segment_input=segmentation_tensor(source); }
    std::vector<uint8_t> full_mask;
    { SWIM_PROFILE("segment_model"); full_mask=models.segment(segment_input); }
    segment_input={};
    trace_rss("segmented");
    std::vector<uint8_t> mask;
    { SWIM_PROFILE("selector_mask_resize"); mask=selector_mask(full_mask.data()); }
    if(!diagnostics.empty()) {
        SWIM_PROFILE("mask_diagnostics_write");
        std::filesystem::create_directories(diagnostics);
        { SWIM_PROFILE("mask_448_png"); write_mask_png(full_mask.data(),448,diagnostics+"/water-mask-448.png"); }
        { SWIM_PROFILE("mask_224_png"); write_mask_png(mask.data(),224,diagnostics+"/selector-mask-224.png"); }
    }
    std::optional<PreparedCrop> crop;
    { SWIM_PROFILE("prepare_crop"); crop=prepare_crop(source,mask.data()); }
    trace_rss("cropped");
    if(!crop) return {};
    std::future<void> source_diagnostic;
    if(!diagnostics.empty()) {
        auto box=crop->source_box;
        source_diagnostic=std::async(std::launch::async,[&source,&diagnostics,box] {
            SWIM_PROFILE("source_diagnostic_jpeg");
            encode_jpeg_region(source,box[0],box[1],box[2]-box[0],box[3]-box[1],diagnostics+"/selected-source-region.jpg");
        });
    } else if(deferred_release) {
        *deferred_release=std::move(source);
    } else {
        { SWIM_PROFILE("release_source"); source=Image{}; }
        trace_rss("released_source");
    }
    std::vector<uint8_t> jpeg;
    { SWIM_PROFILE("model_input_jpeg_encode"); jpeg=encode_jpeg_memory(crop->canvas); }
    Image decoded_input;
    { SWIM_PROFILE("model_input_jpeg_decode"); decoded_input=decode_jpeg_memory(jpeg); }
    ncnn::Mat tensor;
    { SWIM_PROFILE("regression_tensor"); tensor=regression_tensor(decoded_input); }
    auto before=Clock::now();
    float score;
    { SWIM_PROFILE("regress_model"); score=models.regress(tensor); }
    auto after=Clock::now();
    { SWIM_PROFILE("model_input_jpeg_write");
      std::ofstream file(model_input,std::ios::binary);
      file.write(reinterpret_cast<const char*>(jpeg.data()),jpeg.size());file.close();
      if(!file) throw std::runtime_error("output_write_failed"); }
    if(!diagnostics.empty()) {
        SWIM_PROFILE("final_diagnostic_copy");
        std::filesystem::copy_file(model_input,diagnostics+"/final-model-input.jpg",std::filesystem::copy_options::overwrite_existing);
    }
    if(source_diagnostic.valid()) {
        source_diagnostic.get();
        { SWIM_PROFILE("release_source"); source=Image{}; }
        trace_rss("released_source");
    }
    return Prediction{score,std::chrono::duration<double>(before-start).count(),std::chrono::duration<double>(after-before).count()};
}
}
