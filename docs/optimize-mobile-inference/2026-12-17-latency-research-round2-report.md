# Inference Latency Reduction Research — Round 2 (Post-P1..P9, `563ae68`)

> [!IMPORTANT]
> **Scope & Guardrails:** Identify **new, previously untried** latency optimizations on top of the adopted P1–P5 baseline ([2026-12-17-latency-research-report.md](2026-12-17-latency-research-report.md)) for **both** the local x86 CPU server (`Intel Core i7-8750H`, 6C/12T, AVX2+FMA+F16C) and the **Wasm / iOS Safari PWA** target. All tracks preserve **zero RAM regression** (`≤ 88 MiB` Wasm JPEG / `≤ 51 MiB` Live JIT / `≤ 180 MiB` iOS WebContent / `≤ 200 MiB` server RSS) and **strict prediction parity** (`|ΔScore| ≤ 0.01`, `100% no_water`). Nothing already rejected in [phase-4-experiment-log.md](phase-4-experiment-log.md) (4.5a–d, 4.7a, 4.8, 4.11, 4.12) or P6–P9 is repeated.

---

## 1. Where Every Millisecond Currently Goes (Fresh Measurements)

### A. Fresh Live Stage Profile of `swimmable-server` (`563ae68`, 4T, `MALLOC_ARENA_MAX=1`)
Measured directly on this `i7-8750H` host using `SWIMMABLE_PROFILE_LATENCY=1` on `.private/native-build/swimmable-server` (`IMG_8033.jpg` warm run 2, `IMG_7792.HEIC`):

| Stage | 12MP JPEG Wall (CPU) | % JPEG | 12MP HEIC Wall (CPU) | % HEIC | Key Bottleneck Finding |
| --- | ---: | ---: | ---: | ---: | --- |
| **`decode_image`** | **51.5 ms** (`79.9 ms`) | **40.2%** | **189.0 ms** (`466.2 ms`) | **68.2%** | JPEG: only **1.55 cores** busy! HEIC: `heif_decode_pixels` **149.5 ms** + **`heif_copy_rgb` 16.6 ms** (+36 MiB!) + `release+trim` **8.5 ms** |
| **`segment_model`** | **44.9 ms** (`176.1 ms`) | **35.1%** | **47.0 ms** (`184.8 ms`) | **16.9%** | `MultiHeadAttention` still materializes **9.83 MiB** `qk_cross` matrix instead of tiled `sdpa_prefill` |
| **`segmentation_tensor`** | **11.2 ms** (`33.1 ms`) | **8.8%** | **19.3 ms** (`49.4 ms`) | **7.0%** | OpenCV `INTER_AREA` reads cold 36 MB RGB buffer *after* decode finishes |
| **`regress_model`** | **8.8 ms** (`35.8 ms`) | **6.9%** | **9.0 ms** (`36.0 ms`) | **3.2%** | Fast on AVX2 (`8.8 ms`), yet **5.6× slower** (`49.9 ms`) in Wasm MT! |
| **`prepare_crop`** | **6.1 ms** (`27.1 ms`) | **4.8%** | **6.5 ms** (`27.5 ms`) | **2.4%** | `crop_select` `2.0 ms` + `crop_lanczos_resize` `4.0 ms` |
| **`server_malloc_trim`** | **2.8 ms** (`11.8 ms`) | **2.2%** | **3.1 ms** (`12.1 ms`) | **1.1%** | Runs **synchronously before** `std::cout << response.dump()` in [server.cpp](../../native/src/server.cpp#L121-L123)! |
| **`release_source` + I/O** | **2.6 ms** (`8.6 ms`) | **2.0%** | **3.1 ms** (`12.1 ms`) | **1.1%** | `munmap` 36 MB `source` (`1.9 ms`) before `regress_model` |
| **Total (`request_core` + trim)** | **127.9 ms** | **100%** | **277.3 ms** | **100%** | — |

### B. Current Wasm MT 4T / ST 1T (`rsimd`) Breakdown (`563ae68`)
- **12MP JPEG (MT 4T: `316.3 ms` avg / `298.3 ms` med; ST 1T: `571.0 ms`):**
  - `decode`: **`87.5 ms`** (MT) — dominated by scalar `jdhuff.c` Huffman decoding on `wasm32` after P3b vectorized IDCT.
  - `segResize`: **`11.0 ms`** (MT) — separate 4T pass reading cold 36 MB buffer.
  - `segformer`: **`157.3 ms`** (MT) / **`352 ms`** (ST) — `2.8×–3.5×` slower than native AVX2.
  - `regressor`: **`49.9 ms`** (MT) / **`~100 ms`** (ST) — **`5.6×` slower than native AVX2 (`8.8 ms`)!**
- **Live JIT 12f (MT 4T: `105.6 ms` / `9.47 FPS`):** Keyframe `~210 ms`, Tracked `54.3 ms`.

---

## 2. High-Impact Codebase & `ncnn` Discoveries (Zero Retraining)

### P11 — Unlock `ncnn` 64-bit Wide Register-Blocked Microkernels on Wasm32 (**Highest-ROI Wasm Discovery**)
- **Root cause found in `ncnn`:** Inspecting `.private/native-tools/ncnn/src/layer/x86/` revealed that `ncnn` gates its wide SSE2 register-blocked microkernels (`jj += 8`, `jj += 12`, `jj += 16`) behind `#if defined(__x86_64__) || defined(_M_X64)` in:
  - `convolution_im2col_gemm.h` (lines `370, 1196, 2002, 2608` — all FP32 convolutions in SegFormer + Regressor)
  - `convolution_im2col_gemm_bf16s.h` (lines `550, 1579, 2494` — all 14 deep BF16 `1×1` convolutions in `regressor_fast_v2.2`!)
  - `gemm_bf16s.h`, `sdpa_prefill.h`, `sdpa_prefill_bf16s.h`
- **Why this hurts Wasm32:** Emscripten targeting `wasm32` does **not** define `__x86_64__`, so every `im2col_gemm` convolution silently falls back to the tiny **32-bit x86 `jj += 4` microkernel** (designed for 8 XMM registers), reloading matrix A **2×–3× more times from memory**! Yet Wasm32 has unlimited virtual `v128` registers, lowering to **16 XMM registers** on x86-64 (this machine) and **32 NEON Q-registers** on Apple Silicon (iPhone)!
- **Fix:** Patch those `#if defined(__x86_64__) || defined(_M_X64)` guards to `#if defined(__x86_64__) || defined(_M_X64) || defined(__wasm_simd128__)` (~10 lines in a new `scripts/patches/ncnn-wasm-wide-microkernels.patch`).
- **Expected impact:** **−10% to −25%** on `regressor` (`49.9 → ~38–44 ms` MT, `100 → ~78–88 ms` ST) and SegFormer convolutions; **`0 B` RAM**; bit-for-bit exact parity.

### P12 — Native Wasm SIMD128 `float2bfloat_sse` + `exp_ps` (`wasm_f32x4_floor` & Relaxed `min/max`)
- **Root cause found in `ncnn`:**
  1. In `.private/native-tools/ncnn/src/layer/x86/x86_usability.h` (`L452-490`), because Wasm builds do not define `__SSE4_1__`, `float2bfloat_sse` falls back to **3 shuffles** (`_mm_shufflelo_epi16` + `_mm_shufflehi_epi16` + `_mm_shuffle_ps`) on every 4-element output write in all 14 BF16 convolutions of `regressor_fast_v2.2`. On Wasm SIMD128, `wasm_i16x8_shuffle(a, b, 1, 3, 5, 7, 9, 11, 13, 15)` does this in **1 instruction**!
  2. In `.private/native-tools/ncnn/src/layer/x86/sse_mathfun.h` (`L234-255`), `exp_ps` (executed on every activation of all 33 fused `Swish` convs + every `Softmax` element) emulates `floor(fx)` with 5 SSE2 instructions (`cvttps` + `cvtepi32` + `cmpgt` + `and` + `sub`) instead of a single native **`wasm_f32x4_floor(fx)`**, and uses NaN-propagating `_mm_min_ps`/`_mm_max_ps` instead of **`wasm_f32x4_relaxed_min`/`max`** in `rsimd` builds.
- **Expected impact:** **−4 to −12 ms** Wasm MT / **−8 to −20 ms** Wasm ST; **`0 B` RAM**; exact parity.

### P13 — Wire `MultiHeadAttention_x86` to `ncnn`'s Built-in Tiled FlashAttention (`sdpa_prefill.h`) (**Wasm + Server**)
- **Root cause found in `ncnn`:** Our pinned `ncnn` (`71c7b46a`, 2026) **already compiles and links** `sdpa_x86.cpp` + `sdpa_prefill.h` (L1/L2-tiled online-softmax FlashAttention with SSE2/Wasm + AVX2 + FMA support!), yet `MultiHeadAttention_x86` does **not** use it. Instead, `attention_77..78` (`12544 × 196`) allocate a **9.83 MiB** `qk_cross` matrix in RAM and stream it to/from memory 3 times (`qk_gemm` → `Softmax` → `qkv_gemm`), and `attention_79..80` do the same for **4.92 MiB**.
- **Fix:** Route `MultiHeadAttention_x86`'s `Q @ K^T → Softmax → @ V` section (or `attention_77..80` in `segformer_b0_step1_448.ncnn.param`) through `sdpa_prefill` (with P11's wide Wasm tile alignment enabled).
- **Expected impact:** **−10 to −25 ms** Wasm MT (`seg` `157 → ~135–145 ms`) · **−5 to −12 ms** Native Server (`seg` `45 → ~35–40 ms`) · **−6 to −10 MiB** peak workspace RAM! Exact mathematical parity.

### P14 — Native Server Zero-Copy `heif_image` + Planar YUV→RGB (`libyuv`) + Thread Tuning (**Server HEIC**)
- **Measured proof:** In [heif.cpp](../../native/src/heif.cpp#L38-L54), our fresh profile showed:
  - `heif_copy_rgb`: **16.6 ms** copying 36 MB into a duplicate `Image::pixels` buffer (adding **+36 MiB Peak RSS** while `heif_image` is still live!).
  - `heif_release_decoder` + `heif_malloc_trim`: **8.5 ms**.
  - `heif_context_set_max_decoding_threads(..., 8)` oversubscribes the 6 physical cores on `i7-8750H`, and `heif_chroma_interleaved_RGB` runs scalar YUV→RGB inside `libheif`.
- **Fix:**
  1. Allow `Image` to optionally hold a zero-copy `std::shared_ptr<heif_image>` view (eliminating `heif_copy_rgb` **16.6 ms** and **−36 MiB Peak RSS**!).
  2. Sweep `max_decoding_threads` = `4` vs `6` vs `8` on `i7-8750H`.
  3. Test decoding to native `heif_chroma_420` + AVX2 `libyuv::I420ToRGB24` (and/or direct YUV→448×448 downscale for segmentation).
  4. Once Peak RSS drops `206 → ~170 MiB`, re-test `SWIMMABLE_HEIF_DECODER=ffmpeg` (which was `−7.5 ms` faster in P7a and only failed the `≤ 200 MiB` RSS cap!).
- **Expected impact:** **−20 to −45 ms** Server HEIC (`277 → ~230–255 ms`) and **−36 MiB Peak RSS**.

### P15 — Native Server Pipelined `decode_jpeg` + Streaming `AreaSpan` Resize + Post-Response Cleanup (**Server JPEG**)
- **Measured proof:** Our fresh profile showed `jpeg_scanlines_rgb` (`51.5 ms`, only **1.55 cores** active out of 6) followed sequentially by `segmentation_resize` (`9.9–17.5 ms` reading 36 MB from cold RAM), `release_source` (`1.9 ms`), and `server_malloc_trim` (`2.8 ms` **before** writing the JSON response in [server.cpp](../../native/src/server.cpp#L121-L123)).
- **Fix:**
  1. Extend [image.cpp](../../native/src/image.cpp)'s existing background `TransposeWorker` (for **all** orientations, not just `orient >= 5`) to accumulate the `448×448` `AreaSpan` segmentation buffer on core 2 **concurrently** while `libjpeg-turbo` decodes scanlines on core 1 — completely hiding `segmentation_resize` (`10–17 ms`) inside `decode_image`!
  2. Move `allocator.clear(); malloc_trim(0);` **after** `std::cout << response.dump() << std::endl;` so the client never waits `2.8–3.1 ms` for allocator trimming.
  3. Optionally overlap `release_source` (`1.9 ms`) with `regress_model` (or post-response).
- **Expected impact:** **−13 to −20 ms** Server JPEG (`128 → ~108–115 ms`), **`0 B` RAM**, exact parity.

### P16 — Wasm MT Pipelined `decode_jpeg` + Worker-Thread Streaming `AreaSpan` Resize (**Wasm MT JPEG**)
- **Why P3c left this on the table:** P3c's streaming resize ran single-threaded on the decode thread (great for ST: `−35 ms`, `−2 MiB`), which regressed MT because it lost parallelism. So MT still pays `11.0 ms` for a separate 4T pass over cold 36 MB RAM.
- **Fix:** Double-buffer 32-row decode tiles in [jpeg_lean.cpp](../../native/src/jpeg_lean.cpp) and dispatch `AreaSpan` 448×448 accumulation (and EXIF transpose) to 1 worker pthread from the existing 4T pool while thread 0 runs `jpeg_read_scanlines` (`87.5 ms`).
- **Expected impact:** **−10 to −15 ms** Wasm MT 12MP JPEG (`316 → ~301–306 ms`), **`0 B` RAM** (saves transient resize working set), exact parity.

### P17 — Attack Remaining Wasm JPEG Huffman Bottleneck (`87.5 ms`): 64-bit `bit_buf`, `RST` Audit & `zune-jpeg`
- **Community & codebase findings:** After P3b vectorized IDCT, ~55–65% of remaining `87.5 ms` Wasm JPEG decode is scalar `jdhuff.c` Huffman entropy decoding:
  1. **64-bit bit-buffer on `wasm32`:** `libjpeg-turbo` sizes `BIT_BUF_SIZE` from `sizeof(size_t)` (32-bit on `wasm32`!), causing **2× more bit-buffer refills** even though WebAssembly has native 64-bit `i64` registers and shifts (`i64.shl`/`i64.shr_u`) on both x86-64 and ARM64! Forcing 64-bit `bit_buf_type` (`uint64_t`) in `jdhuff.h` is a tiny, bit-exact patch.
  2. **Restart-marker (`RST0–RST7`) slow-path check:** `libjpeg-turbo`'s fast Huffman decoder falls back to a ~20% slower scalar path when JPEGs contain restart markers (common in iPhone/Photoshop JPEGs). Worth auditing our 13 fixtures; if present, restart markers also enable **multi-threaded parallel JPEG decode** across 2–4 threads!
  3. **`zune-jpeg` (Rust Wasm SIMD128) benchmark:** Community Wasm benchmarks show `zune-jpeg`'s table-driven Huffman + SIMD128 IDCT/YCbCr frequently rivals or beats `libjpeg-turbo` in Wasm. Prototype in isolation against our strict `≤ 0.01` score parity gate (since `zune-jpeg` is not bit-exact with `libjpeg`).
- **Expected impact:** **−10 to −25 ms** on Wasm 12MP JPEG (`87.5 → ~65–75 ms`), `0 B` RAM.

### P18 — Replace `-fwasm-exceptions` with `-fno-exceptions` + Explicit `wasm-opt -O3` Pass (**Wasm All**)
- **Codebase proof:** [build-wasm-ncnn.sh](../../scripts/build-wasm-ncnn.sh#L163) currently uses `-fwasm-exceptions`. Only fatal init/invalid-arg checks in `models.cpp` and `wasm_api.cpp` use `throw`. Converting those to `int` error codes allows compiling with **`-fno-exceptions`** (removing EH landing pads and unlocking tighter LLVM/Binaryen inlining) plus verifying `wasm-opt -O3 --enable-simd --enable-relaxed-simd --enable-threads --enable-bulk-memory`.
- **Expected impact:** **−2 to −6 ms** + smaller `.wasm` / faster cold compile, slightly lower RAM.

---

## 3. iOS Safari PWA-Specific Findings (2025–2026)

1. **P19a — Apple Silicon `big.LITTLE` Straggler Problem (`2 P-cores + 4 E-cores`):**
   - iPhone 12–16 chips have only **2 Performance (P) cores + 4 Efficiency (E) cores**. With `ncnn`'s static 4T OpenMP scheduling, each thread gets 25% of rows; the 2 P-cores finish in `T` and **spin-wait** at the P5 barrier while the 2 E-cores take `2T–3T`!
   - **Actionable fix (testable locally on x86 first, huge win on iPhone):**
     - Add **dynamic chunk work-stealing (`std::atomic<int>` next-tile counter)** to `simpleomp.cpp` (or large custom loops) so P-cores naturally execute 2–3× more tiles than E-cores with zero straggler stalls.
     - Expose a **2-thread (`2T`) Wasm mode** for iOS Safari (keeps all compute on the 2 P-cores, halves pthread stack/arena RAM, reduces thermal throttling).
2. **P19b — `VideoFrame.copyTo(reusableBuffer)` vs `OffscreenCanvas.getImageData()`:**
   - [ncnn-inference.ts](../../frontend/src/lib/ncnn-inference.ts#L954-L955) still calls `ctx.drawImage(video, 0, 0, 448, 448)` + `ctx.getImageData()`, which forces a synchronous **GPU-to-CPU readback** (`10–25 ms` on iOS Safari) and allocates a fresh `Uint8ClampedArray` every frame (JSC GC / Jetsam pressure), while also causing the `448×448` aspect-ratio bug logged in [worker-audit-report.md](worker-audit-report.md).
   - **Fix:** Feature-detect WebCodecs `new VideoFrame(video)` + `frame.copyTo(preAllocatedUint8Array)` inside the Worker (supported in iOS Safari 16.4+ / 26+ with `IOSurface`/`CVPixelBuffer` handoff), paired with aspect-preserving crop/resize. Prototype locally in Headless Chromium first.
3. **Relaxed SIMD Confirmed on iOS Safari 18.4+:** WebKit shipped Relaxed SIMD in Safari 18.4 (early 2025), so our existing `rsimd` dual-binary setup (and P11/P12) runs natively on modern iPhones while falling back cleanly on older iOS.

---

## 4. Optional Hardware & Long-Term Model Tracks

- **P20a — Optional Server Hardware Offload (Host-Specific, Non-Portable):** This machine has an Intel Coffee Lake iGPU (**VA-API** hardware HEVC decode can drop 12MP HEIC decode from `150 ms → ~15–25 ms`) and optional discrete GPU (**`ncnn` Vulkan**). Keep separate from the portable CPU-only server baseline.
- **P10 — Next-Gen CNN Model Redesign ([model-pipeline-redesign-brief.md](model-pipeline-redesign-brief.md)):** After P11–P18 squeeze another ~40–70 ms out of Wasm and ~20–45 ms out of the CPU server, replacing `SegFormer-B0 + EfficientNet-B0` with a single `MobileOne-S0` / `MobileNetV4-Conv-S` / `RepViT` multi-task CNN remains the only path to **5–10×** (`15–35 ms` Wasm / `3–8 ms` server) and `−50–70%` RAM.

---

## 5. Prioritized Local Experiment Ladder (Testable Now on This Machine)

Ordered by **speedup per unit effort** under strict zero-RAM-regression and `|ΔScore| ≤ 0.01` gates:

| Priority | Track | Target | Est. Latency Gain | RAM Impact | Effort |
| :---: | --- | --- | --- | --- | --- |
| **P11** | **Enable `ncnn` 64-bit wide SSE2 microkernels on Wasm32 (`\|\| defined(__wasm_simd128__)`)** | Wasm MT + ST (All) | **−10 to −25%** Reg + Seg convs (`−8 to −20 ms` MT) | `0 B` | Very Low |
| **P12** | **Native Wasm SIMD128 `float2bfloat_sse` + `wasm_f32x4_floor` / relaxed `min/max` in `exp_ps`** | Wasm MT + ST (All) | **−4 to −12 ms** MT · **−8 to −20 ms** ST | `0 B` | Low |
| **P13** | **Wire `MultiHeadAttention_x86` to `ncnn`'s built-in tiled FlashAttention (`sdpa_prefill.h`)** | Wasm + Server (Seg) | **−10 to −25 ms** Wasm MT · **−5 to −12 ms** Server | **−6 to −10 MiB** ws | Medium |
| **P15** | **Server pipelined `decode_jpeg` + `AreaSpan` 448×448 resize + post-response `malloc_trim`** | CPU Server (JPEG) | **−13 to −20 ms** (`128 → ~108–115 ms`) | `0 B` | Low–Med |
| **P14** | **Server zero-copy `heif_image` + `libyuv` YUV→RGB + thread sweep (+ re-test `ffmpeg`)** | CPU Server (HEIC) | **−20 to −45 ms** (`277 → ~230–255 ms`) | **−36 MiB** Peak RSS | Medium |
| **P16** | **Wasm MT pipelined 32-row tile `decode_jpeg` + worker-thread `AreaSpan` resize** | Wasm MT (JPEG) | **−10 to −15 ms** (`316 → ~301–306 ms`) | `0 B` (or lower) | Medium |
| **P17** | **Wasm JPEG Huffman: 64-bit `bit_buf` on `wasm32` + `RST` audit + `zune-jpeg` benchmark** | Wasm MT + ST (JPEG) | **−10 to −25 ms** (`87.5 → ~65–75 ms`) | `0 B` | Medium |
| **P18** | **Switch Wasm from `-fwasm-exceptions` to `-fno-exceptions` + explicit `wasm-opt -O3`** | Wasm MT + ST (All) | **−2 to −6 ms** + smaller `.wasm` | Slightly lower | Low |
| **P19** | **iOS PWA prep: `simpleomp` dynamic work-stealing / `2T` mode + `VideoFrame.copyTo()`** | iOS Safari PWA (Live) | **−15 to −40 ms** on iPhone big.LITTLE + zero readback | Lower (2T + no GC) | Medium |
| **P10** | **Next-Gen CNN (`MobileOne-S0` / `MobileNetV4-Conv-S` / `RepViT`) in training repo** | Wasm + Server (All) | **5–10× faster** (`15–35 ms` Wasm / `3–8 ms` Server) | **−50% to −70%** RAM | High |
