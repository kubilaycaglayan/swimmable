#include "image.h"
#include <png.h>
#include <cstdio>
#include <stdexcept>
namespace swimmable {
Image decode_png(const std::string& path) {
    Image result;
    FILE* file=std::fopen(path.c_str(),"rb");
    if(!file) throw std::runtime_error("image_open_failed");
    png_structp decoder=png_create_read_struct(PNG_LIBPNG_VER_STRING,nullptr,nullptr,nullptr);
    if(!decoder){std::fclose(file);throw std::bad_alloc();}
    png_infop info=png_create_info_struct(decoder);
    if(!info){png_destroy_read_struct(&decoder,nullptr,nullptr);std::fclose(file);throw std::bad_alloc();}
    if(setjmp(png_jmpbuf(decoder))) {
        png_destroy_read_struct(&decoder,&info,nullptr);std::fclose(file);throw std::runtime_error("png_decode_failed");
    }
    png_init_io(decoder,file);png_read_info(decoder,info);
    const auto w=png_get_image_width(decoder,info),h=png_get_image_height(decoder,info);
    if(!w || !h || uint64_t(w)*h>50000000) png_error(decoder,"invalid dimensions");
    const int color=png_get_color_type(decoder,info),depth=png_get_bit_depth(decoder,info);
    if(depth==16) png_set_strip_16(decoder);
    if(color==PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(decoder);
    if(color==PNG_COLOR_TYPE_GRAY && depth<8) png_set_expand_gray_1_2_4_to_8(decoder);
    if(color==PNG_COLOR_TYPE_GRAY || color==PNG_COLOR_TYPE_GRAY_ALPHA) png_set_gray_to_rgb(decoder);
    if(color & PNG_COLOR_MASK_ALPHA) png_set_strip_alpha(decoder);
    int passes=png_set_interlace_handling(decoder);
    png_read_update_info(decoder,info);
    if(png_get_rowbytes(decoder,info)!=size_t(w)*3) png_error(decoder,"unexpected RGB stride");
    result.width=w;result.height=h;result.pixels.assign(size_t(w)*h*3,0);
    for(int pass=0;pass<passes;++pass) for(unsigned y=0;y<h;++y)
        png_read_row(decoder,result.pixels.data()+size_t(y)*w*3,nullptr);
    png_read_end(decoder,info);png_destroy_read_struct(&decoder,&info,nullptr);std::fclose(file);
    return result;
}
Image decode_image(const std::string& path) {
    FILE* file=std::fopen(path.c_str(),"rb");
    if(!file) throw std::runtime_error("image_open_failed");
    unsigned char magic[8]{};auto count=std::fread(magic,1,8,file);std::fclose(file);
    if(count>=2 && magic[0]==255 && magic[1]==216)return decode_jpeg(path);
    if(count==8 && png_sig_cmp(magic,0,8)==0)return decode_png(path);
    if(count==8 && magic[4]=='f' && magic[5]=='t' && magic[6]=='y' && magic[7]=='p')return decode_heif(path);
    throw std::runtime_error("unsupported_image_codec");
}
void write_mask_png(const uint8_t* pixels,int size,const std::string& path) {
    std::vector<uint8_t> gray(size_t(size)*size);
    for(size_t i=0;i<gray.size();++i)gray[i]=pixels[i]?255:0;
    png_image image{};image.version=PNG_IMAGE_VERSION;
    image.width=size;image.height=size;image.format=PNG_FORMAT_GRAY;
    if(!png_image_write_to_file(&image,path.c_str(),0,gray.data(),0,nullptr)) {
        std::string message=image.message;png_image_free(&image);throw std::runtime_error(message);
    }
    png_image_free(&image);
}

}
