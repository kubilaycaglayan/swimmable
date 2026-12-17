#include "preprocess.h"
#include "latency_profile.h"
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace swimmable {
namespace {
const float mean[3]={.485f*255.f,.456f*255.f,.406f*255.f};
const float norm[3]={1.f/(.229f*255.f),1.f/(.224f*255.f),1.f/(.225f*255.f)};
cv::Mat view(const Image& image) {
    if(!image.valid())
        throw std::invalid_argument("invalid RGB image");
    return cv::Mat(image.height,image.width,CV_8UC3,const_cast<uint8_t*>(image.data()),size_t(image.stride()));
}
ncnn::Mat normalize(const uint8_t* pixels,int width,int height) {
    ncnn::Mat tensor=ncnn::Mat::from_pixels(pixels,ncnn::Mat::PIXEL_RGB,width,height);
    if(tensor.empty()) throw std::bad_alloc();
    tensor.substract_mean_normalize(mean,norm);
    return tensor;
}
}
ncnn::Mat segmentation_tensor(const Image& image) {
    if(image.seg448.size()==448u*448u*3u) {
        SWIM_PROFILE("segmentation_normalize");
        return normalize(image.seg448.data(),448,448);
    }
    cv::Mat resized;
    { SWIM_PROFILE("segmentation_resize"); cv::resize(view(image),resized,{448,448},0,0,std::max(image.width,image.height)>448 ? cv::INTER_AREA:cv::INTER_LINEAR_EXACT); }
    { SWIM_PROFILE("segmentation_normalize"); return normalize(resized.ptr<uint8_t>(),448,448); }
}
ncnn::Mat regression_tensor(const Image& image) {
    if(image.width!=224 || image.height!=224) throw std::invalid_argument("expected 224 RGB image");
    view(image);
    return normalize(image.pixels.data(),224,224);
}
std::vector<uint8_t> selector_mask(const uint8_t* mask448) {
    std::vector<uint8_t> result(224*224);
    cv::Mat source(448,448,CV_8U,const_cast<uint8_t*>(mask448)),output(224,224,CV_8U,result.data());
    cv::resize(source,output,{224,224},0,0,cv::INTER_NEAREST_EXACT);
    for(auto& value:result) value=value!=0;
    return result;
}
std::optional<PreparedCrop> prepare_crop(const Image& image,const uint8_t* mask224) {
    std::vector<uint8_t> black(224*224,0);
    std::optional<Crop> selected;
    { SWIM_PROFILE("crop_select"); selected=select_crop(mask224,black.data(),224,224); }
    if(!selected) return {};
    auto box=selected->box;
    int x0=std::clamp(int(std::floor(double(box[0])*image.width/224)),0,image.width);
    int x1=std::max(x0+1,std::min(image.width,int(std::ceil(double(box[2])*image.width/224))));
    int y0=std::clamp(int(std::floor(double(box[1])*image.height/224)),0,image.height);
    int y1=std::max(y0+1,std::min(image.height,int(std::ceil(double(box[3])*image.height/224))));
    double scale=std::min(224.0/(x1-x0),224.0/(y1-y0));
    int w=std::clamp(int(std::nearbyint((x1-x0)*scale)),1,224);
    int h=std::clamp(int(std::nearbyint((y1-y0)*scale)),1,224);
    int ox=(224-w)/2,oy=(224-h)/2;
    PreparedCrop result{Image{224,224,PixelBuffer(224*224*3,0)},*selected,{x0,y0,x1,y1},{w,h,ox,oy}};
    cv::Mat target=view(result.canvas)(cv::Rect(ox,oy,w,h));
    if(image.is_yuv420()) {
        cv::Mat roi_rgb(y1-y0,x1-x0,CV_8UC3);
        { SWIM_PROFILE("crop_yuv_roi_to_rgb"); yuv420_roi_to_rgb(image,x0,y0,x1-x0,y1-y0,roi_rgb.ptr<uint8_t>()); }
        { SWIM_PROFILE("crop_lanczos_resize"); cv::resize(roi_rgb,target,{w,h},0,0,cv::INTER_LANCZOS4); }
    } else {
        { SWIM_PROFILE("crop_lanczos_resize"); cv::resize(view(image)(cv::Rect(x0,y0,x1-x0,y1-y0)),target,{w,h},0,0,cv::INTER_LANCZOS4); }
    }
    cv::Mat mask(224,224,CV_8U,const_cast<uint8_t*>(mask224)),resized;
    { SWIM_PROFILE("crop_mask_resize"); cv::resize(mask(cv::Rect(box[0],box[1],box[2]-box[0],box[3]-box[1])),resized,{w,h},0,0,cv::INTER_NEAREST_EXACT); }
    { SWIM_PROFILE("crop_mask_apply"); for(int y=0;y<h;++y) for(int x=0;x<w;++x) if(!resized.ptr<uint8_t>(y)[x])
        std::fill_n(target.ptr<uint8_t>(y)+x*3,3,0); }
    return result;
}
}
