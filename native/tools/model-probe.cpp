#include <net.h>
#include "../src/mapped_allocator.h"
#include "../src/mask_layers.h"
#include <fstream>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <sys/resource.h>

// Input/output are contiguous little-endian FP32, batch one, NCHW.
int main(int argc, char** argv) {
    try {
        if (argc != 10) throw std::runtime_error("usage: model-probe param bin input-name output-name width height channels input.f32 output.f32");
        int w = std::stoi(argv[5]), h = std::stoi(argv[6]), c = std::stoi(argv[7]);
        if (w <= 0 || h <= 0 || c <= 0 || w > 4096 || h > 4096 || c > 4096)
            throw std::runtime_error("invalid dimensions");
        MappedAllocator mapped;
        ncnn::Net net;
        if (std::getenv("SWIMMABLE_PROBE_MMAP")) {
            net.opt.blob_allocator = &mapped;
            net.opt.workspace_allocator = &mapped;
        }
        net.register_custom_layer("ArgMax", ClassArgMax_layer_creator);
        net.register_custom_layer("Tensor.to", MaskCast_layer_creator);
        net.opt.num_threads = 4;
        // Experimental memory profile; parity must be rerun for this setting.
        if (std::getenv("SWIMMABLE_PROBE_NO_WINOGRAD")) {
            net.opt.use_winograd_convolution = false;
        }
        net.opt.use_vulkan_compute = false;
        net.opt.use_fp16_packed = false;
        net.opt.use_fp16_storage = false;
        net.opt.use_fp16_arithmetic = false;
        net.opt.use_bf16_storage = false;
        net.opt.use_int8_inference = false;
        if (net.load_param(argv[1]) || net.load_model(argv[2])) throw std::runtime_error("model load failed");
        ncnn::Mat input(w, h, c);
        std::ifstream source(argv[8], std::ios::binary);
        for (int q = 0; q < c; ++q) {
            if (!source.read(reinterpret_cast<char*>(input.channel(q).data), static_cast<std::streamsize>(w)*h*4))
                throw std::runtime_error("short input");
        }
        if (source.peek() != EOF) throw std::runtime_error("oversized input");
        auto extractor = net.create_extractor();
        ncnn::Mat output;
        if (extractor.input(argv[3], input) || extractor.extract(argv[4], output)) throw std::runtime_error("inference failed");
        if (output.elemsize != 4 || output.elempack != 1) throw std::runtime_error("unexpected output packing");
        std::ofstream destination(argv[9], std::ios::binary);
        for (int q = 0; q < output.c; ++q)
            destination.write(reinterpret_cast<const char*>(output.channel(q).data), static_cast<std::streamsize>(output.w)*output.h*output.d*4);
        if (!destination) throw std::runtime_error("output write failed");
        rusage usage{}; getrusage(RUSAGE_SELF, &usage);
        std::cout << "{\"w\":" << output.w << ",\"h\":" << output.h << ",\"d\":" << output.d << ",\"c\":" << output.c << ",\"peak_rss_kib\":" << usage.ru_maxrss << "}\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n'; return 1;
    }
}
