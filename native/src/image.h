#pragma once
#include <cstdint>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>
namespace swimmable {
template<class T> struct UninitializedPixelAllocator : std::allocator<T> {
    using value_type=T;
    UninitializedPixelAllocator() noexcept=default;
    template<class U> UninitializedPixelAllocator(const UninitializedPixelAllocator<U>&) noexcept {}
    template<class U> struct rebind { using other=UninitializedPixelAllocator<U>; };
    template<class U> void construct(U* pointer) { ::new (static_cast<void*>(pointer)) U; }
    template<class U,class... Args> void construct(U* pointer,Args&&... args) {
        ::new (static_cast<void*>(pointer)) U(std::forward<Args>(args)...);
    }
};
template<class T,class U> bool operator==(const UninitializedPixelAllocator<T>&,const UninitializedPixelAllocator<U>&) { return true; }
template<class T,class U> bool operator!=(const UninitializedPixelAllocator<T>&,const UninitializedPixelAllocator<U>&) { return false; }
using PixelBuffer=std::vector<uint8_t,UninitializedPixelAllocator<uint8_t>>;
struct Image {
    int width=0,height=0;
    PixelBuffer pixels;
    std::vector<uint8_t> seg448;
    const uint8_t* external_data=nullptr;
    int external_stride=0;
    const uint8_t* yuv_y=nullptr;
    const uint8_t* yuv_cb=nullptr;
    const uint8_t* yuv_cr=nullptr;
    int yuv_sy=0,yuv_scb=0,yuv_scr=0;
    int yuv_raw_w=0,yuv_raw_h=0,yuv_rot_ccw=0;
    std::shared_ptr<void> external_owner;
    bool is_yuv420() const { return yuv_y!=nullptr && yuv_cb!=nullptr && yuv_cr!=nullptr; }
    const uint8_t* data() const { return external_data ? external_data : pixels.data(); }
    int stride() const { return external_data ? external_stride : width*3; }
    bool valid() const {
        if(width<=0 || height<=0) return false;
        if(is_yuv420()) {
            const int rw = yuv_raw_w > 0 ? yuv_raw_w : width;
            return yuv_sy>=rw && yuv_scb>=(rw+1)/2 && yuv_scr>=(rw+1)/2;
        }
        if(external_data) return external_stride>=width*3;
        return pixels.size()==size_t(width)*height*3;
    }
};
void yuv420_row_to_rgb(const Image& image, int y, int x0, int count, uint8_t* dst_rgb);
void yuv420_roi_to_rgb(const Image& image, int x0, int y0, int rw, int rh, uint8_t* dst_rgb);
void write_mask_png(const uint8_t* pixels, int size, const std::string& path);
void encode_jpeg_region(const Image& image, int x, int y, int width, int height, const std::string& path, bool subsample=true);
void encode_jpeg(const Image& image, const std::string& path, bool subsample=false);
std::vector<uint8_t> encode_jpeg_memory(const Image& image);
Image decode_jpeg_memory(const std::vector<uint8_t>& bytes);
Image decode_image(const std::string& path);
Image decode_heif(const std::string& path);
Image decode_png(const std::string& path);
Image decode_jpeg(const std::string& path);
}
