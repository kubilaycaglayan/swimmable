#include <atomic>
#include "image.h"
#include "jpeg_rst_parallel.h"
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
#include <cmath>
#include <thread>
namespace swimmable {
namespace {
struct AreaSpan {
    int s_left;
    float w_left;
    int s_start;
    int s_end;
    float w_mid;
    int s_right;
    float w_right;
};
struct RowTarget {
    int count=0;
    int d[2]={0,0};
    float w[2]={0.f,0.f};
};
void build_area_spans(int ssize,int dsize,bool flip,std::vector<AreaSpan>& spans) {
    spans.resize(size_t(dsize));
    const double scale=double(ssize)/double(dsize);
    for(int d=0;d<dsize;++d) {
        const double fs1=d*scale;
        const double fs2=fs1+scale;
        const double cell_width=std::min(scale,ssize-fs1);
        int s1=int(std::ceil(fs1));
        int s2=int(std::floor(fs2));
        s2=std::min(s2,ssize-1);
        s1=std::min(s1,s2);
        AreaSpan sp{-1,0.f,s1,s2,float(1.0/cell_width),-1,0.f};
        if(s1-fs1>1e-3) { sp.s_left=s1-1; sp.w_left=float((s1-fs1)/cell_width); }
        if(fs2-s2>1e-3) { sp.s_right=s2; sp.w_right=float(std::min(std::min(fs2-s2,1.0),cell_width)/cell_width); }
        if(flip) {
            const int orig_start=sp.s_start,orig_end=sp.s_end;
            sp.s_start=ssize-orig_end; sp.s_end=ssize-orig_start;
            if(sp.s_left>=0) sp.s_left=ssize-1-sp.s_left;
            if(sp.s_right>=0) sp.s_right=ssize-1-sp.s_right;
        }
        spans[d]=sp;
    }
}
void build_row_targets(int ssize,int dsize,std::vector<RowTarget>& targets) {
    targets.assign(size_t(ssize),RowTarget{});
    const double scale=double(ssize)/double(dsize);
    auto add_target=[&](int s,int d,float w) {
        RowTarget& rt=targets[size_t(s)];
        if(rt.count<2) { rt.d[rt.count]=d; rt.w[rt.count]=w; ++rt.count; }
    };
    for(int d=0;d<dsize;++d) {
        const double fs1=d*scale;
        const double fs2=fs1+scale;
        const double cell_width=std::min(scale,ssize-fs1);
        int s1=int(std::ceil(fs1));
        int s2=int(std::floor(fs2));
        s2=std::min(s2,ssize-1);
        s1=std::min(s1,s2);
        if(s1-fs1>1e-3) add_target(s1-1,d,float((s1-fs1)/cell_width));
        const float w_mid=float(1.0/cell_width);
        for(int s=s1;s<s2;++s) add_target(s,d,w_mid);
        if(fs2-s2>1e-3) add_target(s2,d,float(std::min(std::min(fs2-s2,1.0),cell_width)/cell_width));
    }
}
inline void decimate_row_rgb(const uint8_t* srow,const AreaSpan* spans,int dsize,float* buf) {
    for(int d=0;d<dsize;++d) {
        const AreaSpan& sp=spans[d];
        int r=0,g=0,b=0;
        const uint8_t* p=srow+size_t(sp.s_start)*3;
        for(int s=sp.s_start;s<sp.s_end;++s,p+=3) { r+=p[0]; g+=p[1]; b+=p[2]; }
        float fr=float(r)*sp.w_mid,fg=float(g)*sp.w_mid,fb=float(b)*sp.w_mid;
        if(sp.s_left>=0) { const uint8_t* pl=srow+size_t(sp.s_left)*3; fr+=float(pl[0])*sp.w_left; fg+=float(pl[1])*sp.w_left; fb+=float(pl[2])*sp.w_left; }
        if(sp.s_right>=0) { const uint8_t* pr=srow+size_t(sp.s_right)*3; fr+=float(pr[0])*sp.w_right; fg+=float(pr[1])*sp.w_right; fb+=float(pr[2])*sp.w_right; }
        buf[d*3+0]=fr; buf[d*3+1]=fg; buf[d*3+2]=fb;
    }
}
inline uint8_t sat_u8(int v) { return v<0 ? 0 : (v>255 ? 255 : uint8_t(v)); }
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
    // P25: Parallel DRI/RST multi-threaded decode for iPhone baseline JPEGs (auto-fallback when DRI==0)
    if(!cmyk && decoder.restart_interval>0 && !decoder.progressive_mode && decoder.num_components==3 &&
       (orient==1 || orient==4 || orient>=5)) {
        std::fseek(file,0,SEEK_END);
        const long fsize=std::ftell(file);
        std::fseek(file,0,SEEK_SET);
        if(fsize>0 && fsize<=50000000) {
            std::vector<uint8_t> raw_bytes(static_cast<size_t>(fsize));
            if(std::fread(raw_bytes.data(),1,size_t(fsize),file)==size_t(fsize)) {
                RstIndex rst;
                if(parse_jpeg_rst_index(raw_bytes.data(),raw_bytes.size(),rst)) {
                    const auto bands=partition_rst_bands(rst,6);
                    if(bands.size()>=2) {
                        const int w=rst.src_w, h=rst.src_h;
                        jpeg_destroy_decompress(&decoder);
                        std::fclose(file);
                        result.width=orient>=5?h:w;
                        result.height=orient>=5?w:h;
                        const size_t src_row_bytes=size_t(w)*3u;
                        const size_t dst_row_bytes=size_t(result.width)*3u;
                        const bool stream_seg=(w>448 && h>448);
                        std::vector<AreaSpan> seg_spans;
                        std::vector<RowTarget> seg_targets;
                        std::vector<float> seg_accum;
                        if(stream_seg) {
                            const bool flip_span=(orient>=5) ? (orient==7 || orient==8) : false;
                            build_area_spans(w,448,flip_span,seg_spans);
                            build_row_targets(h,448,seg_targets);
                            seg_accum.assign(448u*448u*3u,0.f);
                        }
                        { SWIM_PROFILE("jpeg_rgb_allocate"); result.pixels.resize(size_t(w)*size_t(h)*3u); }
                        std::mutex seg_mu;
                        std::atomic<bool> any_error{false};
                        const bool flip_y=(orient==7 || orient==8 || orient==4);
                        const bool reverse_x=(orient==6 || orient==7);
                        {
                            SWIM_PROFILE("jpeg_rst_parallel_decode");
                            auto decode_band=[&](size_t bidx) {
                                const RstBand& band=bands[bidx];
                                const int band_h=band.y1-band.y0;
                                std::vector<uint8_t> hdr(raw_bytes.begin(),raw_bytes.begin()+ptrdiff_t(rst.sos_data_offset));
                                hdr[rst.sof0_height_offset]=uint8_t((band_h>>8)&0xFF);
                                hdr[rst.sof0_height_offset+1]=uint8_t(band_h&0xFF);

                                jpeg_decompress_struct bdec{};
                                Error berr{};
                                bdec.err=jpeg_std_error(&berr.base);
                                berr.base.error_exit=fail;
                                if(setjmp(berr.jump)) {
                                    jpeg_destroy_decompress(&bdec);
                                    any_error.store(true);
                                    return;
                                }
                                jpeg_create_decompress(&bdec);
                                ChunkedJpegSource bsrc{};
                                ChunkedJpegSource::attach(&bdec,&bsrc,hdr.data(),hdr.size(),
                                    raw_bytes.data()+band.slice_start,band.slice_end-band.slice_start);
                                jpeg_read_header(&bdec,TRUE);
                                bdec.out_color_space=JCS_RGB;
                                jpeg_start_decompress(&bdec);

                                constexpr int kTile=32;
                                std::vector<uint8_t> tile(orient>=5 ? size_t(std::min(band_h,kTile))*src_row_bytes : 0);
                                std::vector<float> seg_tmp(stream_seg ? 448u*3u : 0);
                                JSAMPROW ptrs[kTile];

                                // Determine interior vs boundary seg target indices for lock-free accumulation
                                int safe_lo=-1, safe_hi=-1;
                                if(stream_seg) {
                                    const int m_first=reverse_x ? (h-1-(band.y1-1)) : (orient==4 ? (h-1-(band.y1-1)) : band.y0);
                                    const int m_last=reverse_x ? (h-1-band.y0) : (orient==4 ? (h-1-band.y0) : (band.y1-1));
                                    const int lo_d=seg_targets[size_t(m_first)].count ? seg_targets[size_t(m_first)].d[0] : 0;
                                    const int hi_d=seg_targets[size_t(m_last)].count ? seg_targets[size_t(m_last)].d[seg_targets[size_t(m_last)].count-1] : 447;
                                    safe_lo=lo_d+1;
                                    safe_hi=hi_d-1;
                                }

                                auto accum_row=[&](const uint8_t* row_ptr,int src_y) {
                                    const int mapped_y=(orient>=5 ? (reverse_x ? (h-1-src_y) : src_y) : (flip_y ? (h-1-src_y) : src_y));
                                    const RowTarget& rt=seg_targets[size_t(mapped_y)];
                                    if(rt.count==0) return;
                                    decimate_row_rgb(row_ptr,seg_spans.data(),448,seg_tmp.data());
                                    for(int k=0;k<rt.count;++k) {
                                        const int idx_d=rt.d[k];
                                        const float beta=rt.w[k];
                                        const bool need_lock=(idx_d<safe_lo || idx_d>safe_hi);
                                        std::unique_lock<std::mutex> lk(seg_mu,std::defer_lock);
                                        if(need_lock) lk.lock();
                                        if(orient<5) {
                                            float* dst=seg_accum.data()+size_t(idx_d)*448u*3u;
                                            for(int j=0;j<448*3;++j) dst[j]+=seg_tmp[j]*beta;
                                        } else {
                                            for(int dy=0;dy<448;++dy) {
                                                float* dst=seg_accum.data()+(size_t(dy)*448u+size_t(idx_d))*3u;
                                                dst[0]+=seg_tmp[dy*3+0]*beta;
                                                dst[1]+=seg_tmp[dy*3+1]*beta;
                                                dst[2]+=seg_tmp[dy*3+2]*beta;
                                            }
                                        }
                                    }
                                };

                                const ptrdiff_t src_step=reverse_x ? -ptrdiff_t(src_row_bytes) : ptrdiff_t(src_row_bytes);
                                while(int(bdec.output_scanline)<band_h) {
                                    const int local_first=int(bdec.output_scanline);
                                    const int count=std::min(kTile,band_h-local_first);
                                    const int global_first=band.y0+local_first;
                                    if(orient>=5) {
                                        for(int y=0;y<count;++y) ptrs[y]=tile.data()+size_t(y)*src_row_bytes;
                                        int read=0;
                                        while(read<count) read+=jpeg_read_scanlines(&bdec,ptrs+read,count-read);
                                        const int ox_start=reverse_x ? h-global_first-count : global_first;
                                        const int start_row=reverse_x ? count-1 : 0;
                                        for(int x=0;x<w;++x) {
                                            const int oy=flip_y ? w-1-x : x;
                                            const uint8_t* src=tile.data()+size_t(start_row)*src_row_bytes+size_t(x)*3;
                                            uint8_t* dst=result.pixels.data()+size_t(oy)*dst_row_bytes+size_t(ox_start)*3;
                                            for(int i=0;i<count;++i) {
                                                dst[0]=src[0]; dst[1]=src[1]; dst[2]=src[2];
                                                dst+=3; src+=src_step;
                                            }
                                        }
                                        if(stream_seg) {
                                            for(int i=0;i<count;++i) accum_row(tile.data()+size_t(i)*src_row_bytes,global_first+i);
                                        }
                                    } else {
                                        for(int y=0;y<count;++y) {
                                            const int oy=flip_y ? (h-1-(global_first+y)) : (global_first+y);
                                            ptrs[y]=result.pixels.data()+size_t(oy)*dst_row_bytes;
                                        }
                                        int read=0;
                                        while(read<count) read+=jpeg_read_scanlines(&bdec,ptrs+read,count-read);
                                        if(stream_seg) {
                                            for(int i=0;i<count;++i) accum_row(ptrs[i],global_first+i);
                                        }
                                    }
                                }
                                jpeg_finish_decompress(&bdec);
                                jpeg_destroy_decompress(&bdec);
                            };
                            std::vector<std::thread> workers;
                            workers.reserve(bands.size()-1);
                            for(size_t b=1;b<bands.size();++b) workers.emplace_back(decode_band,b);
                            decode_band(0);
                            for(auto& th : workers) th.join();
                        }
                        if(any_error.load()) throw std::runtime_error("jpeg_rst_decode_failed");
                        if(stream_seg) {
                            result.seg448.resize(448u*448u*3u);
                            for(size_t i=0;i<result.seg448.size();++i) {
                                const int v=int(std::lrintf(seg_accum[i]));
                                result.seg448[i]=uint8_t(v<0?0:(v>255?255:v));
                            }
                        }
                        return result;
                    }
                }
            }
        }
    }
    decoder.out_color_space=cmyk?JCS_CMYK:JCS_RGB;
    { SWIM_PROFILE("jpeg_start_decompress"); jpeg_start_decompress(&decoder); }
    int w=decoder.output_width,h=decoder.output_height;
    result.width=orient>=5?h:w;result.height=orient>=5?w:h;
    constexpr int tile_rows=32;
    const int comps=decoder.output_components;
    const size_t src_row_bytes=size_t(w)*comps;
    const size_t dst_row_bytes=size_t(result.width)*3;
    const bool use_pipeline=(orient>=5 && h>tile_rows);
    const bool stream_seg=(!cmyk && w>448 && h>448 && (orient==1 || orient==4 || orient>=5));
    std::vector<AreaSpan> seg_spans;
    std::vector<RowTarget> seg_targets;
    std::vector<float> seg_accum;
    std::vector<float> seg_tmp;
    if(stream_seg) {
        const bool flip_span=(orient>=5) ? (orient==7 || orient==8) : false;
        build_area_spans(w,448,flip_span,seg_spans);
        build_row_targets(h,448,seg_targets);
        seg_accum.assign(448u*448u*3u,0.f);
        seg_tmp.resize(448u*3u);
    }
    auto accum_seg_rows=[&](const uint8_t* base,size_t stride,int first,int count,bool transposed,bool reverse_src_y) {
        for(int i=0;i<count;++i) {
            const int src_y=first+i;
            const int mapped_y=reverse_src_y ? (h-1-src_y) : src_y;
            const RowTarget& rt=seg_targets[size_t(mapped_y)];
            if(rt.count==0) continue;
            decimate_row_rgb(base+size_t(i)*stride,seg_spans.data(),448,seg_tmp.data());
            if(!transposed) {
                for(int k=0;k<rt.count;++k) {
                    float* dst=seg_accum.data()+size_t(rt.d[k])*448u*3u;
                    const float beta=rt.w[k];
                    for(int j=0;j<448*3;++j) dst[j]+=seg_tmp[j]*beta;
                }
            } else {
                for(int k=0;k<rt.count;++k) {
                    const int dx=rt.d[k];
                    const float beta=rt.w[k];
                    for(int dy=0;dy<448;++dy) {
                        float* dst=seg_accum.data()+(size_t(dy)*448u+size_t(dx))*3u;
                        dst[0]+=seg_tmp[dy*3+0]*beta;
                        dst[1]+=seg_tmp[dy*3+1]*beta;
                        dst[2]+=seg_tmp[dy*3+2]*beta;
                    }
                }
            }
        }
    };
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
                    if(stream_seg) accum_seg_rows(tiles[idx].data(),src_row_bytes,f,cnt,true,reverse_x);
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
                if(stream_seg) accum_seg_rows(tiles[0].data(),src_row_bytes,first,count,true,reverse_x);
            }
        }
    } else if(!cmyk && (orient==1 || orient==4)) {
        JSAMPROW ptrs[tile_rows];
        const bool flip_y=(orient==4);
        if(stream_seg && h>tile_rows) {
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
                    if(!flip_y) {
                        accum_seg_rows(result.pixels.data()+size_t(f)*dst_row_bytes,dst_row_bytes,f,cnt,false,false);
                    } else {
                        for(int i=0;i<cnt;++i) {
                            const int src_y=f+i;
                            const uint8_t* row_ptr=result.pixels.data()+size_t(h-1-src_y)*dst_row_bytes;
                            accum_seg_rows(row_ptr,dst_row_bytes,src_y,1,false,true);
                        }
                    }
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
                for(int y=0;y<count;++y) ptrs[y]=result.pixels.data()+size_t(flip_y ? (h-1-(first+y)) : (first+y))*dst_row_bytes;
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
                for(int y=0;y<count;++y) ptrs[y]=result.pixels.data()+size_t(flip_y ? (h-1-(first+y)) : (first+y))*dst_row_bytes;
                int read=0;
                while(read<count) read+=jpeg_read_scanlines(&decoder,ptrs+read,count-read);
            }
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
    if(stream_seg && !seg_accum.empty()) {
        result.seg448.resize(448u*448u*3u);
        for(size_t i=0;i<448u*448u*3u;++i) result.seg448[i]=sat_u8(int(std::lrintf(seg_accum[i])));
    }
    return result;
}
void encode_jpeg_region(const Image& image,int x,int y,int width,int height,const std::string& path,bool subsample) {
    if(!image.valid())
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
    std::vector<uint8_t> yuv_row_buf;
    if(image.is_yuv420()) yuv_row_buf.resize(size_t(width)*3u);
    while(encoder.next_scanline<encoder.image_height) {
        JSAMPROW row=nullptr;
        if(image.is_yuv420()) {
            yuv420_row_to_rgb(image,int(encoder.next_scanline)+y,x,width,yuv_row_buf.data());
            row=yuv_row_buf.data();
        } else {
            row=const_cast<uint8_t*>(image.data()+size_t(encoder.next_scanline+y)*size_t(image.stride())+size_t(x)*3);
        }
        jpeg_write_scanlines(&encoder,&row,1);
    }
    jpeg_finish_compress(&encoder);jpeg_destroy_compress(&encoder);
    if(std::fclose(file)) throw std::runtime_error("output_write_failed");
}

void encode_jpeg(const Image& image,const std::string& path,bool subsample) {
    encode_jpeg_region(image,0,0,image.width,image.height,path,subsample);
}

std::vector<uint8_t> encode_jpeg_memory(const Image& image) {
    if(!image.valid())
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
        JSAMPROW row=const_cast<uint8_t*>(image.data()+size_t(encoder.next_scanline)*size_t(image.stride()));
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
