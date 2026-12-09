#include "image.h"
#include "latency_profile.h"
#include <cstdio>
#include <cstdlib>
#include <jpeglib.h>
#include <libexif/exif-data.h>
#include <csetjmp>
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <algorithm>
#include <thread>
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
    std::vector<uint8_t> tiles[2];
    struct TransposeWorker {
        std::mutex mu;
        std::condition_variable cv_work;
        std::condition_variable cv_done;
        bool busy[2]={false,false};
        int first[2]={0,0};
        int count[2]={0,0};
        bool stop=false;
        std::thread thread;
        void shutdown() {
            if(!thread.joinable()) return;
            {
                std::lock_guard<std::mutex> lock(mu);
                stop=true;
            }
            cv_work.notify_one();
            thread.join();
        }
    } worker;
    int orient=orientation(path);
    FILE* file=std::fopen(path.c_str(),"rb");
    if(!file) throw std::runtime_error("image_open_failed");
    jpeg_decompress_struct decoder{}; Error error{};
    decoder.err=jpeg_std_error(&error.base);error.base.error_exit=fail;
    if(setjmp(error.jump)) {
        worker.shutdown();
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
    const int comps=decoder.output_components;
    const size_t src_row_bytes=size_t(w)*comps;
    const size_t dst_row_bytes=size_t(result.width)*3;
    const bool use_pipeline=(orient>=5 && h>tile_rows);
    { SWIM_PROFILE("jpeg_rgb_allocate");
      result.pixels.resize(size_t(w)*h*3);
      if(orient>=5) {
          const size_t tile_bytes=size_t(std::min(h,tile_rows))*src_row_bytes;
          tiles[0].resize(tile_bytes);
          if(use_pipeline) tiles[1].resize(tile_bytes);
      } else if(cmyk || (orient!=1 && orient!=4)) row.resize(src_row_bytes); }
    { SWIM_PROFILE("jpeg_scanlines_rgb");
    if(orient>=5) {
        JSAMPROW ptrs[tile_rows];
        const bool flip_y=(orient==7 || orient==8);
        const bool reverse_x=(orient==6 || orient==7);
        const ptrdiff_t src_step=reverse_x ? -ptrdiff_t(src_row_bytes) : ptrdiff_t(src_row_bytes);
        auto transpose_tile=[&](const uint8_t* tile_data,int first,int count) {
            const int ox_start=reverse_x ? h-first-count : first;
            const int start_row=reverse_x ? count-1 : 0;
            if(!cmyk) {
                for(int x=0;x<w;++x) {
                    const int oy=flip_y ? w-1-x : x;
                    const uint8_t* src=tile_data+size_t(start_row)*src_row_bytes+size_t(x)*3;
                    uint8_t* dst=result.pixels.data()+size_t(oy)*dst_row_bytes+size_t(ox_start)*3;
                    for(int i=0;i<count;++i) {
                        dst[0]=src[0]; dst[1]=src[1]; dst[2]=src[2];
                        dst+=3; src+=src_step;
                    }
                }
            } else {
                for(int x=0;x<w;++x) {
                    const int oy=flip_y ? w-1-x : x;
                    const uint8_t* src=tile_data+size_t(start_row)*src_row_bytes+size_t(x)*4;
                    uint8_t* dst=result.pixels.data()+size_t(oy)*dst_row_bytes+size_t(ox_start)*3;
                    for(int i=0;i<count;++i) {
                        for(int c=0;c<3;++c) {
                            int value=src[c]*src[3]+128;
                            dst[c]=uint8_t((value+(value>>8))>>8);
                        }
                        dst+=3; src+=src_step;
                    }
                }
            }
        };
        if(use_pipeline) {
            worker.thread=std::thread([&]() {
                int idx=0;
                for(;;) {
                    int f=0,cnt=0;
                    {
                        std::unique_lock<std::mutex> lock(worker.mu);
                        worker.cv_work.wait(lock,[&]{ return worker.busy[idx] || worker.stop; });
                        if(!worker.busy[idx]) break;
                        f=worker.first[idx]; cnt=worker.count[idx];
                    }
                    transpose_tile(tiles[idx].data(),f,cnt);
                    {
                        std::lock_guard<std::mutex> lock(worker.mu);
                        worker.busy[idx]=false;
                    }
                    worker.cv_done.notify_one();
                    idx^=1;
                }
            });
            int buf=0;
            while(decoder.output_scanline<decoder.output_height) {
                {
                    std::unique_lock<std::mutex> lock(worker.mu);
                    worker.cv_done.wait(lock,[&]{ return !worker.busy[buf]; });
                }
                const int first=decoder.output_scanline;
                const int count=std::min(tile_rows,h-first);
                for(int y=0;y<count;++y) ptrs[y]=tiles[buf].data()+size_t(y)*src_row_bytes;
                int read=0;
                while(read<count) read+=jpeg_read_scanlines(&decoder,ptrs+read,count-read);
                {
                    std::lock_guard<std::mutex> lock(worker.mu);
                    worker.first[buf]=first;
                    worker.count[buf]=count;
                    worker.busy[buf]=true;
                }
                worker.cv_work.notify_one();
                buf^=1;
            }
            worker.shutdown();
        } else {
            while(decoder.output_scanline<decoder.output_height) {
                const int first=decoder.output_scanline;
                const int count=std::min(tile_rows,h-first);
                for(int y=0;y<count;++y) ptrs[y]=tiles[0].data()+size_t(y)*src_row_bytes;
                int read=0;
                while(read<count) read+=jpeg_read_scanlines(&decoder,ptrs+read,count-read);
                transpose_tile(tiles[0].data(),first,count);
            }
        }
    } else if(!cmyk && orient==1) {
        JSAMPROW ptrs[tile_rows];
        while(decoder.output_scanline<decoder.output_height) {
            const int first=decoder.output_scanline;
            const int count=std::min(tile_rows,h-first);
            for(int y=0;y<count;++y) ptrs[y]=result.pixels.data()+size_t(first+y)*dst_row_bytes;
            int read=0;
            while(read<count) read+=jpeg_read_scanlines(&decoder,ptrs+read,count-read);
        }
    } else if(!cmyk && orient==4) {
        JSAMPROW ptrs[tile_rows];
        while(decoder.output_scanline<decoder.output_height) {
            const int first=decoder.output_scanline;
            const int count=std::min(tile_rows,h-first);
            for(int y=0;y<count;++y) ptrs[y]=result.pixels.data()+size_t(h-1-(first+y))*dst_row_bytes;
            int read=0;
            while(read<count) read+=jpeg_read_scanlines(&decoder,ptrs+read,count-read);
        }
    } else {
        while(decoder.output_scanline<decoder.output_height) {
            int y=decoder.output_scanline;JSAMPROW scan=row.data();jpeg_read_scanlines(&decoder,&scan,1);
            const int oy=(orient==3 || orient==4) ? h-1-y : y;
            const bool flip_x=(orient==2 || orient==3);
            uint8_t* dst_row=result.pixels.data()+size_t(oy)*dst_row_bytes;
            if(!cmyk) {
                for(int x=0;x<w;++x) {
                    const int ox=flip_x ? w-1-x : x;
                    std::copy_n(row.data()+size_t(x)*3,3,dst_row+size_t(ox)*3);
                }
            } else {
                for(int x=0;x<w;++x) {
                    const int ox=flip_x ? w-1-x : x;
                    uint8_t* dst=dst_row+size_t(ox)*3;
                    for(int c=0;c<3;++c) { // Pillow uses inverted JPEG CMYK samples.
                        int value=row[x*4+c]*row[x*4+3]+128;
                        dst[c]=uint8_t((value+(value>>8))>>8);
                    }
                }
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
    Image result{int(decoder.output_width),int(decoder.output_height),PixelBuffer(size_t(decoder.output_width)*decoder.output_height*3)};
    while(decoder.output_scanline<decoder.output_height) {
        JSAMPROW row=result.pixels.data()+size_t(decoder.output_scanline)*result.width*3;
        jpeg_read_scanlines(&decoder,&row,1);
    }
    jpeg_finish_decompress(&decoder);jpeg_destroy_decompress(&decoder);
    return result;
}

}
