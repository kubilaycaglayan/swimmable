# Inference Latency Reduction Research — Round 4 (Post-P21..P29, `74785a7`)

> [!IMPORTANT]
> **Scope & Guardrails:** Identify **brand-new, previously untried** latency optimizations on top of all adopted Round 1–3 wins (`P1–P5`, `P11–P12`, `P14a–c`, `P15a–b`, `P16`, `P17a`, `P19a–b`, `P21–P26`, `P29`) for **both** this x86 CPU server (`Intel Core i7-8750H`, 6C/12T, AVX2+FMA+F16C) and the **Wasm / iOS Safari PWA** target. All tracks preserve **zero RAM regression** (several **reduce** RAM further) and **strict prediction parity** (`|ΔScore| ≤ 0.01` photo, `100% no_water`). Everything below is locally benchmarkable on this machine before mobile testing. Nothing already adopted or rejected in [phase-4-experiment-log.md](phase-4-experiment-log.md) is repeated.

---

## 1. Fresh Post-Round-3 Measurements on This Machine (`74785a7`)

Measured directly on `HEAD` (`74785a7`) with `node scripts/test-wasm-ncnn-parity.mjs --rsimd --no-heic` and `SWIMMABLE_PROFILE_LATENCY=1 MALLOC_ARENA_MAX=1 .private/native-build/swimmable-infer`:

| Target & Workload | Current Latency | Current Memory | Stage Breakdown (Where Every Remaining ms Goes) |
| --- | ---: | ---: | --- |
| **Wasm MT 4T (`rsimd`) · 13 JPEGs** | **210.9 ms** avg (`227.6` med) | `83.7 MiB` heap (`0 B` growth) | **`seg` 109.2 ms (51.8%)** · **`decode` 65.5 ms (31.1%)** · **`reg` 26.2 ms (12.4%)** · `crop+RT` 9.6 ms · `segResize` 0.4 ms |
| **Wasm ST 1T (`rsimd`) · 13 JPEGs** | **406.7 ms** avg (`394.3` med) | `80.9 MiB` heap (`0 B` growth) | **`seg` 237.4 ms (58.4%)** · **`decode` 115.9 ms (28.5%)** · **`reg` 44.6 ms (11.0%)** · `crop+RT` 8.4 ms · `segResize` 0.4 ms |
| **Wasm MT 4T (`rsimd`) · Live JIT** | **67.8 ms** (`14.76 FPS`) | `48.0 MiB` heap | Keyframe (~170 ms) + Tracked (~35 ms) at 1:2 cadence |
| **Native Server (4T) · 12MP Non-DRI JPEG (`IMG_8033.jpg`)** | **123.5 ms** (`114.7` server clean) | `113.1 MiB` RSS | **`decode_image` 62.6 ms (50.7%)** · **`segment_model` 43.2 ms (35.0%)** · **`regress_model` 8.8 ms (7.1%)** · `prepare_crop` 5.8 ms (`crop_select` 1.7 + `lanczos` 4.0) |
| **Native Server (4T) · 12MP iPhone DRI JPEG** | **91.7 ms** | `113.1 MiB` RSS | **`segment_model` ~41 ms (45%)** · **`decode_image` 29.1 ms (32%)** · `regress_model` 8.8 ms · `prepare_crop` 5.8 ms |
| **Native Server (4T) · 12MP HEIC (`IMG_7792.HEIC`)** | **185.9 ms** (`181.9` server clean) | `179.7 MiB` RSS | **`heif_decode_pixels` 95.4 ms (51.3%)** · `segment_model` 40.2 ms (21.6%) · **`crop_yuv_roi_to_rgb` 8.0 ms (71.4 ms CPU!)** · `regress_model` 8.8 ms · `heif_yuv_to_seg448` 5.8 ms · `heif_release_decoder` 4.4 ms · `crop_lanczos` 3.9 ms |

---

## 2. Brand-New High-Impact Discoveries (Round 4: `P30`–`P38`)

### P30 — Server HEIC `ignore_transformations = 1` + On-the-Fly `irot` Mapping + AVX2 `crop_yuv_roi_to_rgb` + Deferred `heif_release_decoder` (**Biggest Single Win on Server HEIC**)
- **Live measured proof on `IMG_7792.HEIC`:**
  1. Probing `IMG_7792.HEIC` with `libheif 1.21.2` revealed `display = 3024×4032` vs `ispe (pre-transform) = 4032×3024` — portrait iPhone HEICs carry a 90° `irot` container transform.
  2. Benchmarking `heif_decode_image(..., YCbCr, 420)` directly on this machine showed:
     - `ignore_transformations = 0` (current): **`[92.4, 92.1, 85.6] ms`** (min **`85.6 ms`**)
     - `ignore_transformations = 1`: **`[44.3, 40.0, 41.3] ms`** (min **`40.0 ms`**)
     - **`libheif` was spending ~50 ms single-threaded AND allocating a second 18 MB YUV420 buffer just to 90°-transpose the decoded pixels!**
  3. Three more unoptimized paths in [heif.cpp](../../native/src/heif.cpp):
     - `convert_yuv420_row_span` (`L106–L152`) used by `yuv420_roi_to_rgb` is **100% scalar** and spawns 5 OS `std::thread`s every request (`crop_yuv_roi_to_rgb = 8.02 ms` wall, **`71.4 ms` CPU**!). Vectorizing with 16-bit AVX2 (`_mm256_mulhi_epi16` / `_mm256_madd_epi16`) drops it to `~1.0 ms`.
     - `heif_yuv_to_seg448` (`L267–L289`, `5.76 ms`) runs a scalar inner horizontal accumulation loop after AVX2 YUV→RGB.
     - `heif_release_decoder` (`L312`, **`4.44 ms`**) frees `handle` and `context` synchronously before segmentation; attaching them to `result.external_owner` defers cleanup post-response (matching P26).
- **Fix:** Set `options->ignore_transformations = 1` when `heif_item_get_transformation_properties` only contains `irot`/`imir` (no complex `clap`), store the `irot` orientation on `Image`, and apply coordinate mapping on-the-fly inside 6T AVX2 `heif_yuv_to_seg448` (`0.6 MB`) and `yuv420_roi_to_rgb` (crop ROI only).
- **Expected impact:** **−58 to −65 ms** Server HEIC (`185 → ~120–125 ms`) · **−18 to −25 MiB** Peak RSS (`180 → ~155 MiB`) · **exact parity**.

### P31 — Strip-Tiled Fused `MixFFN_HWC` (`Gemm_up + ConvDW3x3GELU + Gemm_down + ResidualAdd`) (**Biggest Compute + RAM Win Across Wasm MT/ST & Server**)
- **Codebase & memory-wall proof:**
  - In [segformer_b0_step1_448.ncnn.param](../../.private/native-conversion/pinned-002-fp16/segformer_b0_step1_448.ncnn.param#L17-L129), `Gemm` (`×16`) + `ConvDW3x3GELU_HWC` (`×8`) now account for **>55% of `SegFormer-B0`** (`~60 ms` Wasm MT / `~130 ms` Wasm ST / `~22 ms` Server).
  - Each Stage-1 MixFFN block materializes TWO **`6.42 MiB`** expanded `[12544, 128]` tensors (`blob 23` and `blob 29`), streaming **`~30.5 MiB`** through DRAM per block (**~92 MiB DRAM traffic/frame** across Stages 1–2!) and forcing **`segBlobPeakMiB = 16 MiB`**.
- **Fix (FlashAttention-style vertical fusion for SegFormer MixFFN):**
  - Replace the 4-layer sequence `Gemm_up → ConvDW3x3GELU_HWC → Gemm_down → BinaryOp(Add)` with a single custom `MixFFN_HWC` layer (`137 → 113` layers, single output `[S*S, C]`, `.bin` unchanged — reads the existing 3 weight blobs sequentially).
  - Partition `y` into `T` horizontal row bands across OpenMP threads (zero inter-thread barriers inside the entire block!). Each thread keeps a **3-row rolling L2-resident ring buffer** (`3 × 112 × 128 × 4 B = 172 KB` in Stage 1; `3 × 56 × 256 × 4 B = 172 KB` in Stage 2):
    1. Compute `Gemm_up` for row `y+1` into `ring[(y+1)%3]` (`W_up` is `16 KB` in Stage 1 — 100% L1-resident!).
    2. Compute unrolled 9-tap `ConvDW3x3GELU` on `(ring[(y-1)%3], ring[y%3], ring[(y+1)%3])` in 4-pixel tiles into a `2 KB` L1 stack buffer `mid[4 × 4C]`.
    3. Immediately run `Gemm_down + ResidualAdd` from L1-resident `mid` into output `[S*S, C]`.
  - Eliminates **24 OpenMP barriers**, **all `pack_A_tile` copies**, **~92 MiB DRAM traffic**, and **both `6.42 MiB` intermediate blobs**!
- **Expected impact:** **−15 to −30 ms** Wasm MT · **−35 to −65 ms** Wasm ST · **−6 to −12 ms** Server · **−10 to −13 MiB** peak Wasm/Server RAM (`83.7 → ~71 MiB`, Live JIT `48 → ~36 MiB`) · exact parity (`|ΔScore| < 0.0005`).

### P32 — Fix `ncnn` Wasm `get_cpu_level2_cachesize()` (`64 KB → 256 KB`) (**1-Line Wasm Win**)
- **Codebase proof:** In [.private/native-tools/ncnn/src/cpu.cpp](../../.private/native-tools/ncnn/src/cpu.cpp#L1326-L1345), `#if defined(__x86_64__) ... #elif __aarch64__ ... #else size = 64 * 1024;` causes `__EMSCRIPTEN__` (`wasm32`) to report **L2 = 64 KB** (4× smaller than x86-64 AVX2's 256 KB and 64× smaller than Apple Silicon's 4–16 MB P-core L2!).
- In [gemm_x86.cpp](../../.private/native-tools/ncnn/src/layer/x86/gemm_x86.cpp#L2844-L2900), `l2 = 64 KB` produces `TILE_K = 72`, splitting `K = 128..1024` into **2–15 tiny K-tiles**, forcing `topT` temporary allocations and repeated `AT`/`BT` reloads across all 16 SegFormer `Gemm`s and `im2col_gemm` convolutions!
- **Fix:** Add `#elif defined(__EMSCRIPTEN__) size = 256 * 1024;` (A/B sweep `256 KB` vs `512 KB`).
- **Expected impact:** **−4 to −12 ms** Wasm MT · **−8 to −20 ms** Wasm ST · `0 B` RAM · **bit-exact**.

### P33 — L1-Packed Contiguous `Q_tile` (`2 KB`) + Wider Blocking in P21 `MultiHeadAttention_x86` (**Wasm MT/ST + Server**)
- **Codebase proof:** In [ncnn-mha-low-heads-mt.patch](../../scripts/patches/ncnn-mha-low-heads-mt.patch#L234-L264), P21's `Q @ K^T` inner loop (`for k += 2; for d = 0..31`) reads `q_ptrs[0..31]` across **32 disjoint 50 KB-strided rows** (`12544 × 4 B = 49 KB = 12.25` 4KB pages per row!) — thrashing the 64-entry L1 dTLB and doing 64 pointer dereferences per `k` pair.
- **Fix:** Pack the `16 × D` `Q` tile (`2 KB`, 1 TLB page!) into a contiguous stack buffer `float q_tile[D * 16]` once per `(head, q0)` tile, and pack `K` (`25 KB`) per head; widen blocking to `k += 4` / `d += 4` (with `B = 12` or `B = 8` to stay inside 16 XMM registers without spilling).
- **Expected impact:** **−4 to −10 ms** Wasm MT · **−8 to −18 ms** Wasm ST · **−2 to −4 ms** Server · `0 B` RAM (`2 KB` stack) · **bit-exact**.

### P34 — Weight-Only FP16/BF16 Storage for SegFormer `Gemm` / `MixFFN` Weights (**Wasm MT/ST + Server**)
- **Why Round 3's BF16 probe failed and how to bypass it:** Round 3 rejected global `use_bf16_storage` on SegFormer (+27.7%) solely because converting *activations* to BF16 triggered FP32↔BF16 boundary casts around custom layers.
- **Fix:** Keep **activations 100% FP32**, and store **only the weight matrices** of `MixFFN_HWC` / `Gemm` in FP16 (server: 1-cycle F16C `_mm256_cvtph_ps`) or BF16 (Wasm: 2-op `wasm_i32x4_shl(wasm_u32x4_extend_low_u16x8(w), 16)`). Cuts SegFormer weight memory traffic in half (`~14 MB → ~7 MB`) with zero activation casts.
- **Expected impact:** **−3 to −8 ms** Wasm MT/ST · **−2 to −5 ms** Server · **−6 to −7 MiB** resident weight RAM · `|ΔScore| ≤ 0.002`.

### P35 — Server `libjpeg-turbo 3.1.0` Upgrade + `HUFF_LOOKAHEAD = 10` A/B on Non-DRI JPEGs (**Server + Wasm Non-DRI JPEG**)
- **Codebase & environment proof:**
  - Non-DRI JPEGs (`hf-sea-wave-photos`, 7/13 fixtures) cannot use P25's parallel RST decoder and still take **`60.1 ms`** on Server (`50.7%` of total!) and **`~82 ms` MT / `116 ms` ST** on Wasm.
  - Server currently links Ubuntu's older **`libjpeg-turbo 2.1.5`**, whereas Wasm builds **`3.1.0`** (which includes newer Huffman/AVX2 improvements).
  - Both use `HUFF_LOOKAHEAD = 8` (256-entry table). Community/mozjpeg benchmarks show raising `HUFF_LOOKAHEAD` to **`10`** (1,024 entries = 2 KB per table, still L1-resident; `12` thrashes L1) cuts slow-path `jpeg_huff_decode` calls on high-entropy 12MP photos by 2–4× (`~2–5%` decode gain).
- **Fix:** Link Server against statically built `libjpeg-turbo 3.1.0` (matching Wasm), and A/B test `HUFF_LOOKAHEAD = 10` on both Wasm and Server.
- **Expected impact:** **−3 to −10 ms** on non-DRI 12MP JPEGs · `+12 KB` L1 (`0 MiB` RAM) · **bit-exact**.

### P36 — `crop_selector.cpp` Algebraic Simplification & Early Pruning (**Wasm MT/ST + Server**)
- **Codebase proof:** In [crop_selector.cpp](../../native/src/crop_selector.cpp#L65-L95), `lt = table(water, lower)` is identically zero for all rows `y < lower`. Therefore, for every `top <= lower`, `rect(lt, left, top, right, b) == lower_pixels` (`retention == 1.0`, `tier == 3`), yet the triple nested loop (~215,000 iterations) recomputes `rect(lt)`, `1.0 / double(area)`, `std::nearbyint`, and `std::abs(log_cw - log_tab[ch])` on every candidate (`1.7–2.2 ms` Server, `~3–5 ms` Wasm).
- **Fix:** Remove the redundant `lt` query inside `for (top)`, precompute `inv_ch[225]` and `scale_h[225]` outside the loop, and prune candidates whose maximum possible `tier`/`-bucket`/`wp` cannot beat `*best`.
- **Expected impact:** **−1.5 to −2.0 ms** Server · **−2.5 to −4.0 ms** Wasm · `0 B` RAM · **bit-exact**.

### P37 — Regressor `conv_85` (`1×1` + Swish, 22% of Regressor) Strip-Tiled Fusion with `convdw_151` (**Wasm MT/ST + Server**)
- **Codebase proof:** In [regressor_fast_v2.2.ncnn.param](../../.private/native-conversion/pinned-002-fp16/regressor_fast_v2.2.ncnn.param#L8-L9), `conv_85` (`16→96`, `1×1`, `112×112`, FP32 + Swish) alone takes **`1.92 ms` (22% of Regressor!)** on Server 4T and `~6 ms` on Wasm MT, writing a **`4.82 MiB`** tensor (`blob 14`) that `convdw_151` (`3×3` stride-2 DW + Swish → `56×56×96`) immediately consumes and discards.
- **Fix:** Fuse `conv_85 + convdw_151` (same pattern as `MixFFN_HWC`: 3-row rolling strip of `112 × 96 × 4 B = 129 KB`, skipping `im2col` packing for `1×1` conv and eliminating the `4.82 MiB` intermediate blob!).
- **Expected impact:** **−3 to −6 ms** Wasm MT · **−6 to −10 ms** Wasm ST · **−1 to −2 ms** Server · **−4.8 MiB** Regressor peak blob RAM · exact parity.

### P38 — iOS Safari PWA: Dynamic `PTHREAD_POOL_SIZE` (`2T` on iOS) + Atomic Tile Work-Stealing (**iOS Safari PWA**)
- **Codebase proof:** [build-wasm-ncnn.sh](../../scripts/build-wasm-ncnn.sh#L88) hardcodes `-sPTHREAD_POOL_SIZE=4`. Even though P19a defaults iOS Safari to `2T` (2 Apple Silicon P-cores), Emscripten still pre-spawns **4 Web Workers** at init — wasting 2 idle workers, 2×256 KB Wasm stacks, and ~4–8 MiB of WebContent RAM (plus slower cold start).
- **Fix:** Size `PTHREAD_POOL_SIZE` dynamically (`2` on iOS/iPadOS, `4` on desktop/Android) and use an atomic tile counter (`std::atomic<int> next_tile`) inside our custom layers (`MixFFN_HWC`, `FusedTiledDecodeHead`, `MHA`) so any `>2T` run on Apple Silicon `big.LITTLE` (2P+4E) never stalls on E-core stragglers.
- **Expected impact:** Faster iOS cold init + **−4 to −8 MiB** iOS WebContent RAM + eliminates big.LITTLE tail stalls.

---

## 3. iOS Safari PWA & Hardware Notes (2026 Landscape)

1. **WebKit JSC Tiering (`IPInt → BBQ → OMG`) + 32 NEON Registers:**
   - Modern iOS Safari runs Wasm SIMD128 and Relaxed SIMD on ARM64 NEON via JSC's OMG JIT with **32 128-bit Q-registers** (2× x86-64's 16 XMM registers). Thus `P31` (`MixFFN_HWC`), `P32` (`L2=256 KB`), `P33` (packed `MHA`), and `P34` (BF16 weights) will scale even better on iPhone than on this `i7-8750H`.
2. **WebGPU / WebNN on iOS Safari:**
   - Still not viable for sustained multi-capture loops on iOS PWA due to `WebKit.GPU` Jetsam risk (WebGPU) and CoreML WebNN sandboxing. Keep `ncnn` Wasm (`rsimd` MT `2T` on iOS + ST fallback) as the primary PWA engine.
3. **Hard Architectural Ceiling (`P10`):**
   - After `P30–P38` push this two-stage pipeline to **~170–185 ms** Wasm MT JPEG (`~70 MiB`), **~52–58 ms (17–19 FPS)** Wasm Live JIT (`~36 MiB`), **~82–85 ms** Server iPhone JPEG, and **~118–125 ms** Server HEIC (`~155 MiB`), the next **3–5× leap** strictly requires the single-backbone CNN redesign in [model-pipeline-redesign-brief.md](model-pipeline-redesign-brief.md) (`MobileOne-S0` / `MobileNetV4-Conv-S` + `1/2`-DCT JPEG + HEIC thumbnail augmentation).

---

## 4. Prioritized Local Experiment Ladder (Round 4 — Testable Now on This Machine)

Ordered by **speedup per unit effort** under strict zero-RAM-regression and `|ΔScore| ≤ 0.01` gates (always cap C++/Wasm builds to `-j2`):

| Priority | Track | Target | Est. Latency Gain | RAM Impact | Effort |
| :---: | --- | --- | --- | --- | --- |
| **1** | **P30 — Server HEIC `ignore_transformations=1` + `irot` mapping + AVX2 `crop_yuv_roi_to_rgb` + deferred `heif_release_decoder`** | CPU Server (HEIC) | **−58 to −65 ms** (`185 → ~120 ms`) | **−18 to −25 MiB** RSS | Low–Med |
| **2** | **P32 — Fix `ncnn` Wasm `get_cpu_level2_cachesize()` (`64 KB → 256 KB`)** | Wasm MT/ST (All) | **−4 to −12 ms** MT · **−8 to −20 ms** ST | `0 B` | Very Low |
| **3** | **P36 — `crop_selector.cpp` redundant `lt` removal + precompute + pruning** | Wasm + Server | **−1.5 to −2 ms** Server · **−2.5 to −4 ms** Wasm | `0 B` | Very Low |
| **4** | **P33 — L1-packed `Q_tile` (`2 KB`) + wider blocking in P21 `MultiHeadAttention_x86`** | Wasm + Server (Seg) | **−4 to −10 ms** MT · **−8 to −18 ms** ST · **−2 to −4 ms** Server | `0 B` | Low–Med |
| **5** | **P31 — Strip-tiled fused `MixFFN_HWC` (`Gemm_up + ConvDW3x3GELU + Gemm_down + Add`)** | Wasm + Server (Seg) | **−15 to −30 ms** MT · **−35 to −65 ms** ST · **−6 to −12 ms** Server | **−10 to −13 MiB** peak RAM | Medium |
| **6** | **P34 — Weight-only FP16/BF16 storage (`F16C` / Wasm shift) inside `MixFFN_HWC` / `Gemm`** | Wasm + Server (Seg) | **−3 to −8 ms** Wasm · **−2 to −5 ms** Server | **−6 to −7 MiB** weight RAM | Medium |
| **7** | **P37 — Strip-tiled `conv_85 + convdw_151` fusion in Regressor-v2.2** | Wasm + Server (Reg) | **−3 to −6 ms** MT · **−6 to −10 ms** ST · **−1 to −2 ms** Server | **−4.8 MiB** Reg peak RAM | Medium |
| **8** | **P35 — Server `libjpeg-turbo 3.1.0` + `HUFF_LOOKAHEAD=10` A/B (non-DRI JPEGs)** | Server + Wasm (JPEG) | **−3 to −10 ms** non-DRI JPEG | `0 B` (`+12 KB` L1) | Low |
| **9** | **P38 — iOS Safari dynamic `PTHREAD_POOL_SIZE` (`2T`) + atomic work-stealing** | iOS Safari PWA | Faster cold init + big.LITTLE safety | **−4 to −8 MiB** iOS RAM | Low |
