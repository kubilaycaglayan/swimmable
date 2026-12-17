#include "image.h"
#include "latency_profile.h"
#include <libheif/heif.h>
#include <algorithm>
#include <cstdlib>
#include <memory>
#include <malloc.h>
#include <array>
#include <fstream>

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
