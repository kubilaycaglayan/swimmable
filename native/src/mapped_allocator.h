#pragma once
#include <allocator.h>
#include <sys/mman.h>
#include <unistd.h>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <vector>

// Linux host adapter: bounded mmap pool that recycles activation/workspace
// buffers within a memory budget and releases all pages on clear().
class MappedAllocator : public ncnn::Allocator {
    struct Block { void* base; size_t length; };
    std::mutex mutex_;
    std::vector<Block> free_blocks_;
    size_t cached_bytes_=0;
    size_t max_cached_bytes_=0;
    size_t page_size_=4096;

    void evict_until(size_t target_bytes) {
        while(cached_bytes_>target_bytes && !free_blocks_.empty()) {
            // Evict largest cached block first to keep peak RSS tight.
            size_t victim=0;
            for(size_t i=1;i<free_blocks_.size();++i)
                if(free_blocks_[i].length>free_blocks_[victim].length) victim=i;
            Block b=free_blocks_[victim];
            free_blocks_[victim]=free_blocks_.back();
            free_blocks_.pop_back();
            cached_bytes_-=b.length;
            munmap(b.base,b.length);
        }
    }

public:
    explicit MappedAllocator(size_t max_cached_bytes=48ULL*1024*1024)
        : max_cached_bytes_(max_cached_bytes),
          page_size_(static_cast<size_t>(sysconf(_SC_PAGESIZE))) {}
    ~MappedAllocator() override { clear(); }

    void clear() {
        std::lock_guard<std::mutex> lock(mutex_);
        for(const auto& b:free_blocks_) munmap(b.base,b.length);
        free_blocks_.clear();
        cached_bytes_=0;
    }

    void* fastMalloc(size_t size) override {
        const size_t page=page_size_;
        if(size>std::numeric_limits<size_t>::max()-128-page) return nullptr;
        const size_t length=(size+128+page-1)/page*page;
        if(max_cached_bytes_>0) {
            std::lock_guard<std::mutex> lock(mutex_);
            size_t best=free_blocks_.size();
            const size_t max_fit=(length<=262144) ? length*4 : length*2;
            for(size_t i=0;i<free_blocks_.size();++i) {
                const size_t bl=free_blocks_[i].length;
                if(bl>=length && bl<=max_fit && (best==free_blocks_.size() || bl<free_blocks_[best].length))
                    best=i;
            }
            if(best<free_blocks_.size()) {
                Block b=free_blocks_[best];
                free_blocks_[best]=free_blocks_.back();
                free_blocks_.pop_back();
                cached_bytes_-=b.length;
                return static_cast<uint8_t*>(b.base)+64;
            }
            // Before mapping a new block, evict excess cached blocks so live+cached stays bounded.
            if(cached_bytes_+length>max_cached_bytes_) {
                evict_until(length>=max_cached_bytes_ ? 0 : max_cached_bytes_-length);
            }
        }
        auto* base=static_cast<uint8_t*>(mmap(nullptr,length,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
        if(base==MAP_FAILED) return nullptr;
        *reinterpret_cast<size_t*>(base)=length;
        return base+64;
    }

    void fastFree(void* pointer) override {
        if(!pointer) return;
        auto* base=static_cast<uint8_t*>(pointer)-64;
        const size_t length=*reinterpret_cast<size_t*>(base);
        if(max_cached_bytes_>0 && length<=max_cached_bytes_) {
            std::lock_guard<std::mutex> lock(mutex_);
            if(cached_bytes_+length>max_cached_bytes_) {
                evict_until(max_cached_bytes_-length);
            }
            free_blocks_.push_back(Block{base,length});
            cached_bytes_+=length;
            return;
        }
        munmap(base,length);
    }
};
