#include "image.h"
#include "latency_profile.h"
#include <libheif/heif.h>
#include <algorithm>
#include <cstdlib>
#include <memory>
#include <malloc.h>
#include <array>
#include <fstream>
#include <thread>
#include <vector>

#include <stdexcept>
namespace swimmable {
static Image decode_heif_impl(const std::string& path) {
    SWIM_PROFILE("heif_decode_total");
    static const bool initialized=[](){auto error=heif_init(nullptr);if(error.code!=heif_error_Ok)throw std::runtime_error("heif_init_failed");return true;}();
    (void)initialized;
    std::unique_ptr<heif_context,decltype(&heif_context_free)> context(heif_context_alloc(),heif_context_free);
    if(!context)throw std::bad_alloc();
    heif_error error;
    { SWIM_PROFILE("heif_read_container"); error=heif_context_read_from_file(context.get(),path.c_str(),nullptr); }
    if(error.code!=heif_error_Ok)throw std::runtime_error("heif_read_failed");
    heif_image_handle* raw_handle=nullptr;
    error=heif_context_get_primary_image_handle(context.get(),&raw_handle);
    if(error.code!=heif_error_Ok)throw std::runtime_error("heif_primary_image_failed");
    std::unique_ptr<heif_image_handle,decltype(&heif_image_handle_release)> handle(raw_handle,heif_image_handle_release);
    int w=heif_image_handle_get_width(handle.get()),h=heif_image_handle_get_height(handle.get());
    if(w<=0 || h<=0 || uint64_t(w)*h>50000000)throw std::runtime_error("image_dimensions_invalid");
    heif_image* raw_image=nullptr;
    std::unique_ptr<heif_decoding_options,decltype(&heif_decoding_options_free)> options(heif_decoding_options_alloc(),heif_decoding_options_free);
    options->num_codec_threads=1;
    std::array<uint8_t,64> header{};
    std::ifstream header_file(path,std::ios::binary);
    header_file.read(reinterpret_cast<char*>(header.data()),header.size());
    const std::string mime=heif_get_file_mime_type(header.data(),int(header_file.gcount()));
    const bool avif=mime=="image/avif" || mime=="image/avif-sequence";
    const char* selected=avif ? "dav1d" : "libde265";
    // Parallelize independent HEIF grid tiles; leave the untested AVIF path unchanged.
    int heif_threads = 6;
    if (const char* env_t = std::getenv("SWIMMABLE_HEIF_THREADS")) {
        int parsed = std::atoi(env_t);
        if (parsed > 0 && parsed <= 32) heif_threads = parsed;
    }
    heif_context_set_max_decoding_threads(context.get(),avif ? 0 : heif_threads);
    options->decoder_id=std::getenv("SWIMMABLE_HEIF_DECODER") ? std::getenv("SWIMMABLE_HEIF_DECODER") : selected;
    const bool prefer_yuv420 = !avif && (!std::getenv("SWIMMABLE_HEIF_RGB")) && (heif_image_handle_get_luma_bits_per_pixel(handle.get()) == 8);
    if (prefer_yuv420) {
        { SWIM_PROFILE("heif_decode_pixels"); error=heif_decode_image(handle.get(),&raw_image,heif_colorspace_YCbCr,heif_chroma_420,options.get()); }
        if(error.code!=heif_error_Ok)throw std::runtime_error(std::string("heif_decode_failed: ")+error.message);
        std::unique_ptr<heif_image,decltype(&heif_image_release)> image(raw_image,heif_image_release);
        w=heif_image_get_width(image.get(),heif_channel_Y);
        h=heif_image_get_height(image.get(),heif_channel_Y);
        if(w<=0 || h<=0 || uint64_t(w)*h>50000000)throw std::runtime_error("image_dimensions_invalid");
        int sy=0,scb=0,scr=0;
        const uint8_t* py=heif_image_get_plane_readonly(image.get(),heif_channel_Y,&sy);
        const uint8_t* pcb=heif_image_get_plane_readonly(image.get(),heif_channel_Cb,&scb);
        const uint8_t* pcr=heif_image_get_plane_readonly(image.get(),heif_channel_Cr,&scr);
        if(!py || !pcb || !pcr || heif_image_get_bits_per_pixel_range(image.get(),heif_channel_Y)!=8)
            throw std::runtime_error("heif_yuv_invalid");
        Image result;
        result.width=w;result.height=h;
        result.pixels.resize(size_t(w)*h*3);
        {
            SWIM_PROFILE("heif_yuv_to_rgb");
            const int nthreads = std::min(heif_threads, std::max(1, h / 64));
            auto worker_fn = [&](int y0, int y1) {
                for(int y=y0;y<y1;++y) {
                    const uint8_t* yrow=py+size_t(y)*sy;
                    const uint8_t* cbrow=pcb+size_t(y>>1)*scb;
                    const uint8_t* crrow=pcr+size_t(y>>1)*scr;
                    uint8_t* dst=result.pixels.data()+size_t(y)*size_t(w)*3;
                    int x=0;
                    for(;x+1<w;x+=2) {
                        const int Cb=int(cbrow[x>>1])-128;
                        const int Cr=int(crrow[x>>1])-128;
                        const int dr=(91881*Cr+32768)>>16;
                        const int dg=(22554*Cb+46802*Cr+32768)>>16;
                        const int db=(116130*Cb+32768)>>16;
                        const int Y0=int(yrow[x]);
                        const int r0=Y0+dr, g0=Y0-dg, b0=Y0+db;
                        dst[x*3+0]=uint8_t(r0<0?0:(r0>255?255:r0));
                        dst[x*3+1]=uint8_t(g0<0?0:(g0>255?255:g0));
                        dst[x*3+2]=uint8_t(b0<0?0:(b0>255?255:b0));
                        const int Y1=int(yrow[x+1]);
                        const int r1=Y1+dr, g1=Y1-dg, b1=Y1+db;
                        dst[x*3+3]=uint8_t(r1<0?0:(r1>255?255:r1));
                        dst[x*3+4]=uint8_t(g1<0?0:(g1>255?255:g1));
                        dst[x*3+5]=uint8_t(b1<0?0:(b1>255?255:b1));
                    }
                    if(x<w) {
                        const int Y=int(yrow[x]);
                        const int Cb=int(cbrow[x>>1])-128;
                        const int Cr=int(crrow[x>>1])-128;
                        const int r=Y+((91881*Cr+32768)>>16);
                        const int g=Y-((22554*Cb+46802*Cr+32768)>>16);
                        const int b=Y+((116130*Cb+32768)>>16);
                        dst[x*3+0]=uint8_t(r<0?0:(r>255?255:r));
                        dst[x*3+1]=uint8_t(g<0?0:(g>255?255:g));
                        dst[x*3+2]=uint8_t(b<0?0:(b>255?255:b));
                    }
                }
            };
            std::vector<std::thread> threads;
            threads.reserve(size_t(nthreads - 1));
            for(int t=1;t<nthreads;++t) {
                const int y0=(t*h)/nthreads;
                const int y1=((t+1)*h)/nthreads;
                threads.emplace_back(worker_fn, y0, y1);
            }
            worker_fn(0, h/nthreads);
            for(auto& th : threads) th.join();
        }
        { SWIM_PROFILE("heif_release_decoder"); image.reset();handle.reset();context.reset(); }
        return result;
    }
    { SWIM_PROFILE("heif_decode_pixels"); error=heif_decode_image(handle.get(),&raw_image,heif_colorspace_RGB,heif_chroma_interleaved_RGB,options.get()); }
    if(error.code!=heif_error_Ok)throw std::runtime_error(std::string("heif_decode_failed: ")+error.message);
    std::unique_ptr<heif_image,decltype(&heif_image_release)> image(raw_image,heif_image_release);
    w=heif_image_get_width(image.get(),heif_channel_interleaved);
    h=heif_image_get_height(image.get(),heif_channel_interleaved);
    if(w<=0 || h<=0 || uint64_t(w)*h>50000000)throw std::runtime_error("image_dimensions_invalid");
    int stride=0;
    const uint8_t* source=heif_image_get_plane_readonly(image.get(),heif_channel_interleaved,&stride);
    if(!source || stride<w*3)throw std::runtime_error("heif_rgb_invalid");
    Image result;
    result.width=w;result.height=h;
    result.external_data=source;
    result.external_stride=stride;
    result.external_owner=std::shared_ptr<void>(image.release(),[](void* p){ heif_image_release(static_cast<heif_image*>(p)); });
    { SWIM_PROFILE("heif_release_decoder"); handle.reset();context.reset(); }
    return result;
}
Image decode_heif(const std::string& path) {
    Image result=decode_heif_impl(path);
    { SWIM_PROFILE("heif_malloc_trim"); malloc_trim(0); }
    return result;
}

}
