#include "preprocess.h"
#include <opencv2/core.hpp>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iomanip>
template<class T,class Allocator> void save(const std::filesystem::path& path,const std::vector<T,Allocator>& data) {
    std::ofstream f(path,std::ios::binary);f.write(reinterpret_cast<const char*>(data.data()),data.size()*sizeof(T));
    if(!f) throw std::runtime_error("artifact_write_failed");
}
void save(const std::filesystem::path& path,const ncnn::Mat& data) {
    std::ofstream f(path,std::ios::binary);
    for(int c=0;c<data.c;++c)
        f.write(reinterpret_cast<const char*>(data.channel(c).data),size_t(data.w)*data.h*sizeof(float));
    if(!f) throw std::runtime_error("artifact_write_failed");
}
int main(int argc,char** argv) {
    if(argc!=4) return 2;
    try {
        cv::setNumThreads(4);
        std::filesystem::path directory(argv[3]);std::filesystem::create_directories(directory);
        auto source=swimmable::decode_image(argv[1]);
        save(directory/"source.u8",source.pixels);
        save(directory/"segmentation.f32",swimmable::segmentation_tensor(source));
        std::vector<uint8_t> mask(448*448);
        std::ifstream f(argv[2],std::ios::binary);
        if(!f.read(reinterpret_cast<char*>(mask.data()),mask.size())) throw std::runtime_error("mask_read_failed");
        auto selector=swimmable::selector_mask(mask.data());save(directory/"selector.u8",selector);
        auto crop=swimmable::prepare_crop(source,selector.data());
        if(!crop) {std::cout<<"{\"state\":\"no_water\"}\n";return 0;}
        save(directory/"canvas.u8",crop->canvas.pixels);
        swimmable::encode_jpeg(crop->canvas,(directory/"model-input.jpg").string());
        auto decoded=swimmable::decode_jpeg((directory/"model-input.jpg").string());
        save(directory/"decoded.u8",decoded.pixels);
        save(directory/"regression.f32",swimmable::regression_tensor(decoded));
        std::cout<<std::setprecision(17)<<"{\"state\":\"ok\",\"box\":[";
        for(int i=0;i<4;++i)std::cout<<(i?",":"")<<crop->selected.box[i];
        std::cout<<"],\"fit\":[";
        for(int i=0;i<4;++i)std::cout<<(i?",":"")<<crop->fit[i];
        std::cout<<"],\"source_box\":[";
        for(int i=0;i<4;++i)std::cout<<(i?",":"")<<crop->source_box[i];
        std::cout<<"]}\n";
    } catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
