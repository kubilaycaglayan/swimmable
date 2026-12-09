#include "inference.h"
#include "preprocess.h"
#include <chrono>
#include <filesystem>
#include <cstdlib>
#include <fstream>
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
std::optional<Prediction> predict_photo(Models& models,const std::string& original,const std::string& model_input,const std::string& diagnostics) {
    using Clock=std::chrono::steady_clock;
    auto start=Clock::now();
    Image source=decode_image(original);
    trace_rss("decoded");
    auto full_mask=models.segment(segmentation_tensor(source));
    trace_rss("segmented");
    auto mask=selector_mask(full_mask.data());
    if(!diagnostics.empty()) {
        std::filesystem::create_directories(diagnostics);
        write_mask_png(full_mask.data(),448,diagnostics+"/water-mask-448.png");
        write_mask_png(mask.data(),224,diagnostics+"/selector-mask-224.png");
    }
    auto crop=prepare_crop(source,mask.data());
    trace_rss("cropped");
    if(!crop) return {};
    if(!diagnostics.empty()) {
        auto box=crop->source_box;
        encode_jpeg_region(source,box[0],box[1],box[2]-box[0],box[3]-box[1],diagnostics+"/selected-source-region.jpg");
    }
    source=Image{};
    trace_rss("released_source");
    encode_jpeg(crop->canvas,model_input);
    auto tensor=regression_tensor(decode_jpeg(model_input));
    if(!diagnostics.empty()) std::filesystem::copy_file(model_input,diagnostics+"/final-model-input.jpg",std::filesystem::copy_options::overwrite_existing);
    auto before=Clock::now();
    float score=models.regress(tensor);
    auto after=Clock::now();
    return Prediction{score,std::chrono::duration<double>(before-start).count(),std::chrono::duration<double>(after-before).count()};
}
}
