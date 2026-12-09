#pragma once
#include <allocator.h>
#include <sys/mman.h>
#include <unistd.h>
#include <cstdint>
#include <limits>

// Linux experiment: release resident activation/workspace pages immediately.
// The allocator is a host adapter; model and preprocessing semantics are unchanged.
class MappedAllocator : public ncnn::Allocator {
public:
    void* fastMalloc(size_t size) override {
        const size_t page=static_cast<size_t>(sysconf(_SC_PAGESIZE));
        if(size>std::numeric_limits<size_t>::max()-128-page) return nullptr;
        const size_t length=(size+128+page-1)/page*page;
        auto* base=static_cast<uint8_t*>(mmap(nullptr,length,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
        if(base==MAP_FAILED)return nullptr;
        *reinterpret_cast<size_t*>(base)=length;
        return base+64;
    }
    void fastFree(void* pointer) override {
        if(!pointer)return;
        auto* base=static_cast<uint8_t*>(pointer)-64;
        munmap(base,*reinterpret_cast<size_t*>(base));
    }
};
