# Inference Latency Reduction Research — Round 3 (Post-P11..P19, `04351a9`)

> [!IMPORTANT]
> **Scope & Guardrails:** Identify **brand-new, previously untried** latency optimizations on top of the adopted Round 1 (`P1–P5`) and Round 2 (`P11–P12`, `P14a–c`, `P15a–b`, `P16`, `P17a`, `P19a–b`) baselines for **both** the local x86 CPU server (`Intel Core i7-8750H`, 6C/12T, AVX2+FMA+F16C) and the **Wasm / iOS Safari PWA** target. All tracks preserve **zero RAM regression** (`≤ 86 MiB` Wasm JPEG / `≤ 51 MiB` Live JIT / `≤ 180 MiB` iOS WebContent / `≤ 200 MiB` server RSS) and **strict prediction parity** (`|ΔScore| ≤ 0.01`, `100% no_water`). Nothing already adopted or rejected in [phase-4-experiment-log.md](phase-4-experiment-log.md) (`4.5a–d`, `4.7a`, `4.8`, `4.11`, `4.12`, `P6`, `P7a–c`, `P8`, `P9`, `P13`, `P14d`, `P17c`, `P18`) is repeated.

---

## 1. Fresh Measurements on This Machine (Where Every Remaining Millisecond Goes)

### A. Fresh Stage Profile of `swimmable-server` (Post-Round 2, 4T, `MALLOC_ARENA_MAX=1`)
Measured directly on this `i7-8750H` host using `SWIMMABLE_PROFILE_LATENCY=1` on `.private/native-build/swimmable-server` (warm run 2 on `IMG_8033.jpg` and `IMG_7792.HEIC`):

| Stage | 12MP JPEG (`118.1 ms`) | % JPEG | 12MP HEIC (`200.7 ms`) | % HEIC | New Bottleneck Discovery |
| --- | ---: | ---: | ---: | ---: | --- |
| **`decode_image`** | **53.8 ms** | **45.5%** | **119.1 ms** | **59.4%** | JPEG: single-threaded Huffman (6/13 iPhone JPEGs have `DRI=252`!). HEIC: `heif_decode_pixels` `99.4 ms` + **`heif_yuv_to_rgb` `8.8–13.4 ms` (scalar, no `-mavx2`, +36 MB alloc)** + **`heif_malloc_trim` `2.9–4.8 ms` mid-request!** |
| **`segmentation_tensor`** | **0.39 ms** | **0.3%** | **18.96 ms** | **9.4%** | JPEG already pipelined (P15b), **but HEIC still runs `17.15 ms` OpenCV `INTER_AREA` on cold 36 MB RGB!** |
| **`segment_model`** | **45.3 ms** | **38.4%** | **43.9 ms** | **21.9%** | `MultiHeadAttention` (`32.6%`) + `Gemm` (`34.5%`) + `ConvDW3x3GELU_HWC` (`19.1%`) |
| **`regress_model`** | **9.5 ms** | **8.0%** | **8.8 ms** | **4.4%** | `conv_85` (`1×1` + fused `Swish`) alone is **22%** of Regressor; BF16 is `8.43 ms` vs `8.89 ms` FP32 |
| **`prepare_crop`** | **6.0 ms** | **5.1%** | **6.3 ms** | **3.2%** | `crop_select` `1.9–2.2 ms` + `crop_lanczos_resize` `4.0 ms` |
| **`release_source`** | **2.14 ms** | **1.8%** | **2.66 ms** | **1.3%** | Synchronous 36 MB `munmap` + TLB shootdown **before** `regress_model` (on critical path!) |

### B. Fresh Per-Layer `ncnn` Profile (Native AVX2, 4T & 1T)
Measured with a custom per-layer `ncnn::Extractor` profiler against `.private/native-conversion/pinned-002-fp16/`:

| Model & Layer Type | 4T Wall (ms) | % Total | 1T Wall (ms) | % Total | Top Individual Hot Layers |
| --- | ---: | ---: | ---: | ---: | --- |
| **SegFormer-B0 (`43.17 ms` 4T / `118.20 ms` 1T)** | | | | | |
| ↳ `Gemm` (`×16`) | **14.89 ms** | 34.5% | **32.44 ms** | 27.4% | `gemm_0` (`2.19 ms`), `gemm_2` (`1.63 ms`), `gemm_1` (`1.31 ms`), `gemm_3` (`1.29 ms`) |
| ↳ `MultiHeadAttention` (`×8`) | **14.09 ms** | 32.6% | **42.23 ms** | 35.7% | `attention_77` (`3.42 ms`), `attention_78` (`3.28 ms`), `attention_79` (`1.66 ms`), `attention_80` (`1.65 ms`), `attention_81..82` (`1.35 ms` ea, **5 heads on 4T!**) |
| ↳ `ConvDW3x3GELU_HWC` (`×8`) | **8.23 ms** | 19.1% | **17.40 ms** | 14.7% | `convdw_171` (`2.46 ms`), `convdw_172` (`1.98 ms`), `convdw_173` (`1.07 ms`) |
| ↳ `Convolution` (`×7`) | **5.79 ms** | 13.4% | **13.85 ms** | 11.7% | `conv_33` (`1.85 ms`, 7×7 s=4) |
| ↳ `FusedTiledDecodeHead` (`×1`) | **2.46 ms** | 5.7% | **8.72 ms** | 7.4% | `fused_head` (`2.46 ms` 4T / `8.72 ms` 1T) |
| **Regressor-v2.2 (`8.89 ms` FP32 / `8.43 ms` BF16 4T)** | | | | | |
| ↳ `Convolution` (`×32`) | **8.01 ms** | ~65% | **19.43 ms** | ~65% | **`conv_85` (`1.92 ms` 4T / `3.74 ms` 1T — 22% of Regressor!)**, `conv_83` (`0.72 ms`), `conv_87` (`0.53 ms`) |
| ↳ `ConvolutionDepthWise` (`×16`) | **3.67 ms** | ~28% | **8.35 ms** | ~28% | `convdw_151` (`0.91 ms`), `convdw_152` (`0.57 ms`), `convdw_150` (`0.51 ms`) |
| ↳ `SEBlockSwish` (`×16`) | **1.20 ms** | ~7% | **1.69 ms** | ~6% | `se_0` (`0.23 ms`) |

> [!NOTE]
> **Ruled Out Immediately via Quick Probe:** Enabling `use_bf16_storage/packed` on **SegFormer-B0** regressed native 4T latency from **`43.17 → 55.14 ms` (+27.7%)** because `ConvDW3x3GELU_HWC`, `SRConvLN_HWC`, and `FusedTiledDecodeHead` force BF16↔FP32 boundary casts. Keep SegFormer FP32; use BF16 only on `Regressor-v2.2` (`8.89 → 8.43 ms`).

---

## 2. New High-Impact Codebase, Kernel & Systems Discoveries (Round 3: `P21`–`P29`)

### P21 — Direct L1-Tiled `MultiHeadAttention` (No `SDPA_x86` Bloat) + Fix 5-Head/4-Thread Load Imbalance (**Wasm MT/ST + Server**)
- **Missed roadmap item + fresh proof:** Original [phase-4b-speed-plan.md](phase-4b-speed-plan.md#L49) (Track 4.15) planned a custom SIMD128 L1-tiled `MultiHeadAttention`, but only the 4T low-head dispatch (`ncnn-mha-low-heads-mt.patch`) was implemented, and Round 2's P13 tried `ncnn`'s generic `SDPA_x86` (which failed with `+7 MiB` RAM and `+0.7/+4.2 ms` due to Q/K/V/O transposes and per-thread L2 packing buffers).
- **Two concrete bugs in [multiheadattention_x86.cpp](../../.private/native-tools/ncnn/src/layer/x86/multiheadattention_x86.cpp#L988-L1085):**
  1. `attention_77..78` (`src_seqlen=12,544`, `dst_seqlen=196`, `d=32`) still allocate a **`9.83 MiB` `qk_cross`** matrix and stream it through DRAM 3× (`qk_gemm` → `Softmax` → `qkv_gemm`), even though `K` and `V` are only **`25 KB` each (L1-resident!)**.
  2. `attention_81..82` have **`num_heads = 5` on `4` threads** (`L1017`): static OpenMP gives Thread 0 two heads while Threads 1–3 finish 1 head and **sit idle 50% of the time**!
- **Fix:** Add a direct, zero-transpose tiled path inside `MultiHeadAttention_x86::forward` (when `!kv_cache && !attn_mask && dst_seqlen <= 256 && src_seqlen >= 512 && embed_dim_per_head == 32`):
  - Parallelize `#pragma omp parallel for` over `(head, q_tile)` with `B = 32` query rows per tile (`5 × 25 = 125` tiles in Stage 3 → **100% 4-core load balance!**).
  - Each thread uses a **stack/L1-resident `float scores[32 * 196]` (`25 KB`)**: compute `Q_tile @ K^T` (4×4/8×4 SIMD FMA) → in-L1 `Softmax` → `@ V` directly into `qkv_cross`.
  - **Eliminates the `9.83 MiB` `qk_cross` allocation completely!**
- **Expected impact:** **−12 to −25 ms** Wasm MT · **−25 to −45 ms** Wasm ST · **−4 to −9 ms** Native Server · **−6 to −10 MiB** peak RAM · exact parity.

### P22 — Native Server Zero-Copy Planar YUV420 `Image` + Fused Direct YUV420→`448×448` `AreaSpan` + ROI-Only YUV→RGB + Remove Mid-Request `heif_malloc_trim` (**Server HEIC**)
- **Fresh proof from [heif.cpp](../../native/src/heif.cpp#L48-L137) & [CMakeLists.txt](../../native/CMakeLists.txt#L40):**
  1. `heif.cpp` still allocates a **36 MB** `result.pixels`, runs scalar 6T `heif_yuv_to_rgb` (`8.8–13.4 ms`, compiled **without `-mavx2`**!), calls a redundant synchronous `malloc_trim(0)` (`2.9–4.8 ms` mid-request, even though `server.cpp` already trims post-response!), and then `preprocess.cpp` runs `17.15 ms` of OpenCV `INTER_AREA` over the cold 36 MB RGB buffer!
  2. Yet `SegFormer-B0` only needs `448×448` (`0.6 MB`), and `prepare_crop` only needs the **selected crop ROI** (`~10–25%` of the image)!
- **Fix:**
  1. Extend `Image` to hold a zero-copy `std::shared_ptr<heif_image>` planar YUV420 view (`18 MB` instead of `36 MB` — zero `result.pixels.resize(36 MB)`!).
  2. Fuse 6T AVX2 **YUV420 → `448×448` `AreaSpan` RGB** directly into `image.seg448` (`~2–3 ms`, replacing both `heif_yuv_to_rgb` `8.8–13.4 ms` and `segmentation_resize` `17.15 ms`!).
  3. Convert **only the selected crop bounding box `[x0..x1, y0..y1]`** from YUV420 → RGB24 inside `prepare_crop` (`~1–2 ms`).
  4. Remove the redundant mid-request `heif_malloc_trim` (`2.9–4.8 ms`) and add `-mavx2 -mfma` to `swimmable_image` in `native/CMakeLists.txt`.
- **Expected impact:** **−24 to −35 ms** Server HEIC (`200.7 → ~165–176 ms`) · **−18 to −36 MiB** Peak RSS (`189 → ~153–171 MiB`) · exact parity.

### P23 — `mask_layers.h` Relaxed-SIMD FMA + Unrolled Interior 9-Tap `ConvDW3x3GELU_HWC` + Vertical Pre-Interp in `FusedTiledDecodeHead` (**Wasm MT/ST + Server**)
- **Codebase proof from [mask_layers.h](../../native/src/mask_layers.h#L470-L756):**
  1. **Zero Relaxed-SIMD FMA in `mask_layers.h`:** All 4 custom layers (`FusedTiledDecodeHead`, `ConvDW3x3GELU_HWC`, `SRConvLN_HWC`, `SEBlockSwish`) use explicit `wasm_f32x4_add(a, wasm_f32x4_mul(b, c))` intrinsics. Clang's `-ffp-contract=fast` **does not contract explicit SIMD intrinsics** into `wasm_f32x4_relaxed_madd`! Adding a `swm_fmadd_f32x4` helper cuts vector math ops by ~30–40% across all custom layers in `rsimd` builds.
  2. **`ConvDW3x3GELU_HWC` (`8.23 ms` 4T / `17.40 ms` 1T Server; ~22–28 ms Wasm MT):**
     - Currently rebuilds `srcs[9]`/`wks[9]` with nested branches on every pixel and runs an indirect `for (k=0..ntaps)` loop. Splitting interior pixels (`1..S-2`, 96.5% of image) into an unrolled 9-tap loop removes per-pixel branch & indirection overhead.
     - Replaces 1-vector serial Horner polynomials (11 serial FMAs!) + 14-cycle FP32 `div` (`t = 1/(1+0.3275911*z)`) with **Estrin's scheme** (parallel tree evaluation for ILP) + **2× vector unrolling** + **`_mm256_rcp_ps` + 1 NR step** on AVX2 (23-bit exact) + **`wasm_i32x4_relaxed_trunc_f32x4` / `relaxed_max`** on Wasm `rsimd`.
  3. **`FusedTiledDecodeHead` (`2.46 ms` 4T / `8.72 ms` 1T Server):** Pre-interpolate the 14-wide `f0` row (`14 KB`) and 28-wide `f1` row (`28 KB`) vertically **once per `dy`** instead of recomputing vertical bilinear blending 8× / 4× per row inside `for (dx = 0..111)`.
- **Expected impact:** **−8 to −18 ms** Wasm MT · **−15 to −30 ms** Wasm ST · **−3 to −6 ms** Native Server · `0 B` RAM · exact parity.

### P24 — Estrin-Scheme `exp_ps` + `wasm_f32x4_nearest` + `wasm_i32x4_relaxed_trunc_f32x4` + Division-Reduced `swish_sse`/`swish_avx` (**Wasm MT/ST + Server**)
- **Codebase proof from [sse_mathfun.h](../../.private/native-tools/ncnn/src/layer/x86/sse_mathfun.h#L238-L299) & [x86_activation.h](../../.private/native-tools/ncnn/src/layer/x86/x86_activation.h#L15-L152):**
  1. `exp_ps` (executed millions of times in `Regressor-v2.2` `Swish` + `SegFormer` `Softmax`) uses a 6-step serial Horner chain (`y = y * x + p_i`) → **Estrin's scheme** halves critical-path FMA latency (`6 → 3` levels).
  2. `exp_ps` on Wasm uses `add(0.5) + wasm_f32x4_floor` → single **`wasm_f32x4_nearest(x * LOG2EF)`**; and `_mm_cvttps_epi32` emits saturating `i32x4.trunc_sat_f32x4_s` (3–4 x86 ops) → single-op **`wasm_i32x4_relaxed_trunc_f32x4`** on `rsimd` (safe because `fx` is already clamped to `[-127, 127]`).
  3. `swish_sse` computes `x * (1 / (1 + exp(-x)))` (dependent `div` + `mul`) → **`x / (1 + exp(-x))`** eliminates the extra `mul`; `swish_avx` replaces 14-cycle `_mm256_div_ps` with **`_mm256_rcp_ps` + 1 Newton-Raphson step** (23-bit exact, ~3× higher throughput on Coffee Lake!).
- **Expected impact:** **−4 to −10 ms** Wasm MT (biggest relative win on Live JIT tracked frames!) · **−8 to −16 ms** Wasm ST · **−1.5 to −3 ms** Native Server · `0 B` RAM · exact parity.

### P25 — Parallel `DRI`/`RST0–RST7` Multi-Threaded JPEG Decode for iPhone Photos (**Native Server + Wasm MT**)
- **Community & fixture proof:** P17b confirmed **6/13 fixtures (100% of original iPhone JPEGs)** contain `DRI=252` (restart markers every 1 MCU row). Because `libjpeg-turbo` entropy decoding is single-threaded, `decode_image` is still **45.5% of Server JPEG** (`53.8 ms`) and **31% of Wasm MT JPEG** (`81.9 ms`).
- **Fix (matching community parallel-RST decoders like `zenjpeg` / multi-camera `libjpeg-turbo` wrappers):**
  1. Perform a fast `~0.3 ms` SIMD/memchr scan of the entropy stream for `0xFFD0..0xFFD7` restart markers when `decoder.restart_interval > 0`.
  2. Partition MCU rows into `T` bands (`4T` Wasm MT, `6T` Server) and decode each band concurrently with a lightweight `jpeg_decompress_struct` (~20 KB each) writing directly into non-overlapping slices of `result.pixels` + per-band `AreaSpan` `seg448` accumulation.
  3. Automatically fall back to the existing single-stream path when `DRI == 0` (e.g., `hf-sea-wave-photos`).
- **Expected impact:** **−30 to −35 ms** Server iPhone JPEG (`118 → ~83–88 ms`) · **−35 to −50 ms** Wasm MT iPhone JPEG (`266 → ~215–230 ms`) · `~0.1 MiB` RAM · **bit-for-bit exact parity**.

### P26 — Native Server Post-Response `release_source` + `Regressor-v2.2` BF16 + `-mavx2` on All Image/Preprocess Targets (**Native Server**)
- **Fresh proof:**
  1. [inference.cpp](../../native/src/inference.cpp#L54) frees the 36 MB `source` buffer (`release_source`: **`2.14–2.66 ms`** `munmap` + TLB shootdown) *before* `regress_model`. Moving `source` release *after* `std::cout << response.dump()` (alongside P15a's `malloc_trim`) removes `2.1–2.7 ms` from client-visible latency on **both JPEG and HEIC** with `0 B` idle RAM growth (verify Peak RSS stays well under `200 MiB`).
  2. Enable `use_bf16_storage = true; use_bf16_packed = true;` for `regressor_` only in [models.cpp](../../native/src/models.cpp#L86-L100) (already proven **`8.89 → 8.43 ms`** and half weight RAM in our profiler; verify `|ΔScore| ≤ 0.01`).
  3. Add `SWIMMABLE_SIMD_FLAGS` (`-mavx2 -mfma`) to `swimmable_image`, `swimmable_preprocess`, and `swimmable_crop` in [CMakeLists.txt](../../native/CMakeLists.txt#L30-L53).
- **Expected impact:** **−3 to −6 ms** Server JPEG & HEIC · `0 B` (or lower) RSS · exact parity.

### P27 — Parity-Gated Two-Stage HEIC Thumbnail + Partial Grid-Tile Decode (`heif_image_handle_decode_image_tile`) (**Server HEIC — Exploratory High-Upside**)
- **Fresh probe proof:** Probing `IMG_7792.HEIC` with our installed **`libheif 1.21.2`** confirmed:
  - **`6×8 = 48` independent `512×512` HEVC grid tiles** (`3024×4032`), plus an embedded **`240×320` thumbnail** (`id=50`).
  - `libheif 1.21.2` natively supports `heif_image_handle_get_thumbnail()` (~2 ms) and `heif_image_handle_decode_image_tile()` (decode **only** the ~6–16 grid tiles intersecting `crop->source_box`!).
- **Strict Parity Gate:** First test in isolation on all 6 HEIC fixtures whether running `SegFormer-B0` on the `240×320` thumbnail produces `|ΔScore| ≤ 0.01` and `100% no_water` vs full 12MP decode.
  - **If parity passes:** Cuts Server HEIC decode from `99.4 ms → ~15–25 ms` (**−65 to −80 ms**, total **`200 → ~120–135 ms`**) and Peak RSS from `189 → ~110 MiB` (**−80 MiB**)!
  - **If `240×320` drifts > 0.01:** Reject cleanly and keep **P22** (`−24 to −35 ms`, exact parity), while adding HEIC thumbnail augmentation to [model-pipeline-redesign-brief.md](model-pipeline-redesign-brief.md).

### P28 — Wasm ST Explicit ISA Flags (`-mbulk-memory -mnontrapping-fptoint -msign-ext`) + `gemm_fp32.h` 4×12 Microkernel A/B (**Wasm ST + MT**)
- **Codebase proof:**
  1. [build-wasm-ncnn.sh](../../scripts/build-wasm-ncnn.sh#L86-L92) passes `-mbulk-memory` only to `mt`, not `st`, and does not explicitly pass `-mnontrapping-fptoint -msign-ext`. Explicitly enabling them for `st` (all supported since Safari 15 / Chrome 91) removes software float-to-int trap guards and loop `memcpy`s.
  2. In [gemm_fp32.h](../../.private/native-tools/ncnn/src/layer/x86/gemm_fp32.h#L2150-L2343) (`34.5%` of SegFormer!), the `jj += 12` (4×12) SSE2 microkernel is gated behind `#if __AVX512F__`, forcing Wasm to use `jj += 8` (4×8). Unlike BF16 (which spilled in P11a), FP32 4×12 uses `12 accum + 1 pA + 1 splat = 14` registers — fitting inside **16 XMM** on x86-64 V8 and **32 NEON** on Apple Silicon JSC! A/B test unlocking `jj += 12` on `__wasm_simd128__`.
- **Expected impact:** **−3 to −10 ms** Wasm MT/ST · `0 B` RAM · exact parity.

---

## 3. iOS Safari PWA & Apple Silicon Notes (2025–2026)

1. **Apple Silicon 32 NEON Registers vs x86-64 16 XMM Registers:**
   - P11a rejected BF16 `jj += 8` on x86-64 because V8 spilled on 16 XMM registers. On iPhone ARM64 (32 NEON Q-registers), JSC's OMG JIT has 2× the vector register file — worth re-benchmarking P11a BF16 wide kernels *only* when on-device iPhone testing resumes.
2. **JSC IPInt + SIMD Startup:** WebKit's IPInt interpreter now executes Wasm SIMD without synchronous BBQ stalls, so keeping a lightweight warmup on worker init lets OMG tier-up hot loops cleanly without blocking UI.
3. **Live JIT Aspect-Ratio Health Fix (From [worker-audit-report.md](worker-audit-report.md)):**
   - Before iOS camera deployment, resolve the `448×448` aspect-ratio stretch in `frontend/src/lib/ncnn-inference.ts` (which caused a `no_water` false positive in Chromium) by testing `448 px` short-edge or aspect-preserving letterbox, and benchmark `createImageBitmap(video, { resizeWidth: 448 })` vs P19b `VideoFrame(ctx.canvas).copyTo()`.
4. **Long-Term Ceiling (`P10`):** After `P21–P28` push Wasm MT toward **~185–215 ms** (iPhone JPEG) / **~65–72 ms (14–15 FPS)** Live JIT and Native Server toward **~80–110 ms** (JPEG) / **~120–170 ms** (HEIC), further 3–10× speedups strictly require the single-backbone CNN redesign in [model-pipeline-redesign-brief.md](model-pipeline-redesign-brief.md) (`MobileOne-S0` / `MobileNetV4-Conv-S` + `1/2`-DCT JPEG + HEIC thumbnail augmentation).

---

## 4. Prioritized Local Experiment Ladder (Round 3 — Testable Now on This Machine)

Ordered by **speedup per unit effort** under strict zero-RAM-regression and `|ΔScore| ≤ 0.01` gates:

| Priority | Track | Target | Est. Latency Gain | RAM Impact | Effort |
| :---: | --- | --- | --- | --- | --- |
| **P23** | **`mask_layers.h` Relaxed-SIMD FMA + unrolled 9-tap `ConvDW3x3GELU_HWC` (Estrin + `rcp+NR`) + `FusedTiledDecodeHead` vertical pre-interp** | Wasm MT/ST + Server | **−8 to −18 ms** Wasm MT · **−15 to −30 ms** ST · **−3 to −6 ms** Server | `0 B` | Low–Med |
| **P24** | **Estrin `exp_ps` + `wasm_f32x4_nearest` + `relaxed_trunc` + div-reduced `swish_sse`/`swish_avx` (`rcp+NR`)** | Wasm MT/ST + Server | **−4 to −10 ms** Wasm MT · **−8 to −16 ms** ST · **−1.5 to −3 ms** Server | `0 B` | Low |
| **P21** | **Direct L1-tiled `MultiHeadAttention` (`B=32`, no `SDPA_x86` bloat) + fix 5-head/4T imbalance (`attention_81..82`)** | Wasm MT/ST + Server | **−12 to −25 ms** Wasm MT · **−25 to −45 ms** ST · **−4 to −9 ms** Server | **−6 to −10 MiB** | Medium |
| **P22** | **Server zero-copy YUV420 `heif_image` + fused 6T AVX2 YUV420→`448×448` `AreaSpan` + ROI-only YUV→RGB + remove mid-req `heif_malloc_trim`** | CPU Server (HEIC) | **−24 to −35 ms** (`200.7 → ~165–176 ms`) | **−18 to −36 MiB** RSS | Medium |
| **P26** | **Server post-response `release_source` + `Regressor-v2.2` BF16 + `-mavx2` on `swimmable_image`/`preprocess`/`crop`** | CPU Server (All) | **−3 to −6 ms** JPEG & HEIC | `0 B` (or lower) | Very Low |
| **P25** | **Parallel `DRI`/`RST0–RST7` multi-threaded JPEG decode (auto-fallback when `DRI=0`)** | Server + Wasm MT (iPhone JPEG) | **−30 to −35 ms** Server · **−35 to −50 ms** Wasm MT (iPhone JPEGs) | `+0.1 MiB` | Medium |
| **P28** | **Wasm ST `-mbulk-memory -mnontrapping-fptoint -msign-ext` + `gemm_fp32.h` 4×12 microkernel A/B** | Wasm ST + MT | **−3 to −10 ms** Wasm | `0 B` | Low |
| **P27** | **Parity-gated HEIC `240×320` thumbnail + partial `heif_image_handle_decode_image_tile` (exploratory)** | CPU Server (HEIC) | **−65 to −80 ms** (if `|ΔScore| ≤ 0.01` passes!) | **−60 to −80 MiB** RSS | Medium |
| **P29** | **iOS PWA prep: Live JIT aspect-ratio fix + `createImageBitmap(resizeWidth)` A/B + ARM64 32-NEON note** | iOS Safari PWA | Prediction health + zero-stretch Live JIT | `0 B` | Low |
