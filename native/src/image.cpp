#include "image.h"
#include "latency_profile.h"
#include <cstdio>
#include <cstdlib>
#include <jpeglib.h>
#include <libexif/exif-data.h>
#include <csetjmp>
#include <stdexcept>
#include <algorithm>
namespace swimmable {
namespace {
struct Error { jpeg_error_mgr base; std::jmp_buf jump; char message[JMSG_LENGTH_MAX]; };
void fail(j_common_ptr context) {
    auto* error=reinterpret_cast<Error*>(context->err);
    (*context->err->format_message)(context,error->message);
    std::longjmp(error->jump,1);
}
int orientation(const std::string& path) {
    ExifData* data=exif_data_new_from_file(path.c_str());
    if(!data) return 1;
    ExifEntry* entry=exif_content_get_entry(data->ifd[EXIF_IFD_0],EXIF_TAG_ORIENTATION);
    int value=entry && entry->size>=2 ? exif_get_short(entry->data,exif_data_get_byte_order(data)):1;
    exif_data_unref(data); return value>=1 && value<=8 ? value:1;
}
}
Image decode_jpeg(const std::string& path) {
    Image result;
    std::vector<uint8_t> row;
    int orient=orientation(path);
    FILE* file=std::fopen(path.c_str(),"rb");
    if(!file) throw std::runtime_error("image_open_failed");
    jpeg_decompress_struct decoder{}; Error error{};
    decoder.err=jpeg_std_error(&error.base);error.base.error_exit=fail;
    if(setjmp(error.jump)) {
        jpeg_destroy_decompress(&decoder);std::fclose(file);
        throw std::runtime_error(error.message);
    }
    { SWIM_PROFILE("jpeg_read_header");
      jpeg_create_decompress(&decoder);jpeg_stdio_src(&decoder,file);jpeg_read_header(&decoder,TRUE); }
    if(decoder.image_width==0 || decoder.image_height==0 || uint64_t(decoder.image_width)*decoder.image_height>50000000) {
        jpeg_destroy_decompress(&decoder);std::fclose(file);throw std::runtime_error("image_dimensions_invalid");
    }
    const bool cmyk=decoder.jpeg_color_space==JCS_CMYK || decoder.jpeg_color_space==JCS_YCCK;
    decoder.out_color_space=cmyk?JCS_CMYK:JCS_RGB;
    { SWIM_PROFILE("jpeg_start_decompress"); jpeg_start_decompress(&decoder); }
    int w=decoder.output_width,h=decoder.output_height;
    result.width=orient>=5?h:w;result.height=orient>=5?w:h;
    constexpr int tile_rows=32;
    std::vector<uint8_t> tile;
    { SWIM_PROFILE("jpeg_rgb_allocate");
      result.pixels.resize(size_t(w)*h*3);
      if(orient>=5) tile.resize(size_t(std::min(h,tile_rows))*w*decoder.output_components);
      else row.resize(size_t(w)*decoder.output_components); }
    { SWIM_PROFILE("jpeg_scanlines_rgb");
    while(decoder.output_scanline<decoder.output_height) {
        if(orient>=5) {
            const int first=decoder.output_scanline;
            const int count=std::min(tile_rows,h-first);
            for(int y=0;y<count;++y) {
                JSAMPROW scan=tile.data()+size_t(y)*w*decoder.output_components;
                jpeg_read_scanlines(&decoder,&scan,1);
            }
            // Transpose a short run of scanlines so writes to each output row
            // stay adjacent in memory, including for 90-degree rotations.
            for(int x=0;x<w;++x) {
                const int oy=orient==5 || orient==6 ? x : w-1-x;
                const bool reverse=orient==6 || orient==7;
                for(int index=0;index<count;++index) {
                    const int local_y=reverse ? count-1-index : index;
                    const int y=first+local_y;
                    const int ox=reverse ? h-1-y : y;
                    const auto* src=tile.data()+(size_t(local_y)*w+x)*decoder.output_components;
                    auto* dst=result.pixels.data()+(size_t(oy)*h+ox)*3;
                    if(!cmyk) std::copy_n(src,3,dst);
                    else for(int c=0;c<3;++c) {
                        int value=src[c]*src[3]+128;
                        dst[c]=uint8_t((value+(value>>8))>>8);
                    }
                }
            }
            continue;
        }
        int y=decoder.output_scanline;JSAMPROW scan=row.data();jpeg_read_scanlines(&decoder,&scan,1);
        for(int x=0;x<w;++x) {
            int ox=x,oy=y;
            switch(orient) {
                case 2:ox=w-1-x;break;
                case 3:ox=w-1-x;oy=h-1-y;break;
                case 4:oy=h-1-y;break;
                case 5:ox=y;oy=x;break;
                case 6:ox=h-1-y;oy=x;break;
                case 7:ox=h-1-y;oy=w-1-x;break;
                case 8:ox=y;oy=w-1-x;break;
            }
            auto* dst=result.pixels.data()+(size_t(oy)*result.width+ox)*3;
            if(!cmyk) std::copy_n(row.data()+x*3,3,dst);
            else for(int c=0;c<3;++c) { // Pillow uses inverted JPEG CMYK samples.
                int value=row[x*4+c]*row[x*4+3]+128;
                dst[c]=uint8_t((value+(value>>8))>>8);
            }
        }
    }
    }
    { SWIM_PROFILE("jpeg_finish_decompress"); jpeg_finish_decompress(&decoder);jpeg_destroy_decompress(&decoder);std::fclose(file); }
    return result;
}
void encode_jpeg_region(const Image& image,int x,int y,int width,int height,const std::string& path,bool subsample) {
    if(image.width<=0 || image.height<=0 || image.pixels.size()!=size_t(image.width)*image.height*3)
        throw std::invalid_argument("invalid RGB image");
    if(x<0 || y<0 || width<=0 || height<=0 || x+width>image.width || y+height>image.height) throw std::invalid_argument("invalid JPEG region");
    FILE* file=std::fopen(path.c_str(),"wb");
    if(!file) throw std::runtime_error("output_open_failed");
    jpeg_compress_struct encoder{};Error error{};
    encoder.err=jpeg_std_error(&error.base);error.base.error_exit=fail;
    if(setjmp(error.jump)) {jpeg_destroy_compress(&encoder);std::fclose(file);throw std::runtime_error(error.message);}
    jpeg_create_compress(&encoder);jpeg_stdio_dest(&encoder,file);
    encoder.image_width=width;encoder.image_height=height;
    encoder.input_components=3;encoder.in_color_space=JCS_RGB;
    jpeg_set_defaults(&encoder);jpeg_set_quality(&encoder,95,TRUE);
    if(!subsample) for(int c=0;c<3;++c) {encoder.comp_info[c].h_samp_factor=1;encoder.comp_info[c].v_samp_factor=1;}
    jpeg_start_compress(&encoder,TRUE);
    while(encoder.next_scanline<encoder.image_height) {
        JSAMPROW row=const_cast<uint8_t*>(image.pixels.data()+(size_t(encoder.next_scanline+y)*image.width+x)*3);
        jpeg_write_scanlines(&encoder,&row,1);
    }
    jpeg_finish_compress(&encoder);jpeg_destroy_compress(&encoder);
    if(std::fclose(file)) throw std::runtime_error("output_write_failed");
}

void encode_jpeg(const Image& image,const std::string& path,bool subsample) {
    encode_jpeg_region(image,0,0,image.width,image.height,path,subsample);
}

std::vector<uint8_t> encode_jpeg_memory(const Image& image) {
    if(image.width<=0 || image.height<=0 || image.pixels.size()!=size_t(image.width)*image.height*3)
        throw std::invalid_argument("invalid RGB image");
    jpeg_compress_struct encoder{};Error error{};
    unsigned char* data=nullptr;unsigned long size=0;
    encoder.err=jpeg_std_error(&error.base);error.base.error_exit=fail;
    if(setjmp(error.jump)) {
        jpeg_destroy_compress(&encoder);std::free(data);
        throw std::runtime_error(error.message);
    }
    jpeg_create_compress(&encoder);jpeg_mem_dest(&encoder,&data,&size);
    encoder.image_width=image.width;encoder.image_height=image.height;
    encoder.input_components=3;encoder.in_color_space=JCS_RGB;
    jpeg_set_defaults(&encoder);jpeg_set_quality(&encoder,95,TRUE);
    for(int c=0;c<3;++c) {encoder.comp_info[c].h_samp_factor=1;encoder.comp_info[c].v_samp_factor=1;}
    jpeg_start_compress(&encoder,TRUE);
    while(encoder.next_scanline<encoder.image_height) {
        JSAMPROW row=const_cast<uint8_t*>(image.pixels.data()+size_t(encoder.next_scanline)*image.width*3);
        jpeg_write_scanlines(&encoder,&row,1);
    }
    jpeg_finish_compress(&encoder);jpeg_destroy_compress(&encoder);
    std::vector<uint8_t> result(data,data+size);
    std::free(data);
    return result;
}

Image decode_jpeg_memory(const std::vector<uint8_t>& bytes) {
    if(bytes.empty()) throw std::invalid_argument("empty JPEG");
    jpeg_decompress_struct decoder{};Error error{};
    decoder.err=jpeg_std_error(&error.base);error.base.error_exit=fail;
    if(setjmp(error.jump)) {
        jpeg_destroy_decompress(&decoder);
        throw std::runtime_error(error.message);
    }
    jpeg_create_decompress(&decoder);
    jpeg_mem_src(&decoder,bytes.data(),bytes.size());
    jpeg_read_header(&decoder,TRUE);
    if(decoder.image_width==0 || decoder.image_height==0 || uint64_t(decoder.image_width)*decoder.image_height>50000000) {
        jpeg_destroy_decompress(&decoder);throw std::runtime_error("image_dimensions_invalid");
    }
    decoder.out_color_space=JCS_RGB;
    jpeg_start_decompress(&decoder);
    Image result{int(decoder.output_width),int(decoder.output_height),std::vector<uint8_t>(size_t(decoder.output_width)*decoder.output_height*3)};
    while(decoder.output_scanline<decoder.output_height) {
        JSAMPROW row=result.pixels.data()+size_t(decoder.output_scanline)*result.width*3;
        jpeg_read_scanlines(&decoder,&row,1);
    }
    jpeg_finish_decompress(&decoder);jpeg_destroy_decompress(&decoder);
    return result;
}

}
