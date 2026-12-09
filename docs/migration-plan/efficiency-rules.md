## 1. Memory & RAM Efficiency Rules

- **The "Pre-Allocate Everything" Rule:** Never call `new`, `malloc`, or instantiate `ncnn::Mat` dynamically inside your frame-processing loop. Pre-allocate input/output buffers and intermediate tensors during worker initialization.
- **The "Zero-Copy" Rule (`from_pixels` / `from_pixels_resize`):** Do not convert raw camera buffers (e.g., `cv::Mat`, `uint8_t*`, YUV/NV21) into intermediate float arrays manually. Feed raw pointers directly into `ncnn::Mat::from_pixels_resize()` so NCNN handles resizing, color conversion (e.g., BGR to RGB), and packing in a single fused SIMD pass.
- **The "Workspace Allocator" Rule:** By default, NCNN allocates and frees intermediate feature maps on every `ex.extract()` call. Attach a persistent `ncnn::PoolAllocator` (or `UnlockedPoolAllocator` if thread-local) to `net.opt.blob_allocator` and `net.opt.workspace_allocator`. This drops dynamic RAM churn to zero after the first frame.
- **The "FP16 Storage & Arithmetic" Rule:** Enable `opt.use_fp16_packed = true`, `opt.use_fp16_storage = true`, and `opt.use_fp16_arithmetic = true` (on ARMv8.2+ CPUs). This cuts model weight RAM usage in half and doubles SIMD throughput.

## 2. CPU & Threading Rules

- **The "Single Extractor Per Frame, Persistent Net" Rule:** Load `ncnn::Net` once at startup (it is read-only and thread-safe). Create `ncnn::Extractor ex = net.create_extractor();` per inference call—creating an Extractor is a lightweight stack operation, whereas reloading Net is expensive.
- **The "Big-Core Affinity" Rule:** On mobile/edge SoCs (big.LITTLE architecture), letting OS threads drift onto efficiency (LITTLE) cores destroys latency. Set `ncnn::set_cpu_powersave(2)` to bind worker threads strictly to high-performance big cores.
- **The "No Oversubscription" Rule:** Match `opt.num_threads` to the exact number of physical big cores (typically 2 to 4 on mobile/ARM), not total logical cores. If you run multiple parallel worker threads, divide core counts so total active threads never exceed physical big cores—otherwise, OpenMP thread contention will spike CPU usage and latency.
- **The "No-Work / Skip-Frame" Rule:** If the worker cannot keep up with the producer (e.g., camera feed), drop stale frames using a single-slot overwrite buffer (ring buffer of size 1) rather than queuing frames. Never waste CPU cycles running inference on outdated data.

## 3. Execution & Pipeline Rules

- **The "Fused Pre/Post-Processing" Rule:** Use `in.substract_mean_normalize(mean_vals, norm_vals)` directly on the `ncnn::Mat` instead of writing manual C++ loops for normalization. NCNN executes this using vectorized NEON/AVX instructions.
- **The "In-Place & Light Mode" Rule:** Keep `opt.lightmode = true` (enabled by default). This allows NCNN to recycle memory blobs between sequential layers as soon as a layer finishes reading its input, drastically lowering peak RAM footprint.
- **The "Warm-Up" Rule:** Run 2–3 dummy inferences during worker initialization. The first pass populates the PoolAllocator buckets, warms CPU instruction caches, and triggers CPU frequency scaling governors before real traffic hits.
- **The "Offline Graph Optimization" Rule:** Never deploy raw ONNX/PyTorch conversions directly. Always run `ncnnoptimize` beforehand to fuse Conv+BatchNorm+ReLU, eliminate dead layers, and quantize weights to FP16/INT8.

## Summary Checklist

| Principle | Target Bottleneck | Implementation |
| --- | --- | --- |
| Pool Allocators | RAM & Latency Spikes | Attach `PoolAllocator` to `net.opt` once |
| Big-Core Binding | CPU Jitter & Latency | `ncnn::set_cpu_powersave(2)` |
| Fused Pixel Ops | CPU & Memory Bandwidth | `ncnn::Mat::from_pixels_resize()` |
| FP16 Execution | RAM & Compute Speed | `opt.use_fp16_* = true` |
| Overwrite Queue | CPU Waste | Drop stale frames; process only the latest |

## Improvement Workframe

- Use historic data inputs.
- Make sure the predictions won't change before/after and improvement.
- Include in profiling, CPU, MEMORY, LATENCY, PEAKS, ACCUMULATIONS, and report with the results. Compare before/after for each branch.
