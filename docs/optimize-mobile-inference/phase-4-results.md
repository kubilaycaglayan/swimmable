# Phase 4 Results — Speed & Background JIT Camera Pipeline

**Status:** Complete (local Wasm 3-run verification, parity suite, frontend unit tests, and production build all passed).
**Artifacts:** [phase-4-baseline.md](phase-4-baseline.md) | [phase-4-experiment-log.md](phase-4-experiment-log.md)

---

## 1. Before vs After (3-Run Independent Averages, Exact Parity Path)

| Workload | Baseline MT (4T) | Final MT (4T) | Delta MT | Baseline ST (1T) | Final ST (1T) | Delta ST | Wasm Heap MT / ST |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Live `720×1280` RGBA** | 328.4 ms (3.05 FPS) | **236.4 ms (4.23 FPS)** | **−28.0%** | 469.5 ms (2.13 FPS) | **417.0 ms (2.40 FPS)** | **−11.2%** | 53.31 / 50.44 MiB |
| **HEIC Capped 640px (8 imgs)** | 401.5 ms (2.49 FPS) | **284.3 ms (3.52 FPS)** | **−29.2%** | 599.2 ms (1.67 FPS) | **524.2 ms (1.91 FPS)** | **−12.5%** | 53.31 / 50.44 MiB |
| **HEIC Full 12MP (8 imgs)** | 434.9 ms (2.30 FPS) | **290.3 ms (3.44 FPS)** | **−33.2%** | 628.6 ms (1.59 FPS) | **542.2 ms (1.84 FPS)** | **−13.7%** | 97.81 / 94.94 MiB |
| **JPEG 12MP (13 imgs)** | 576.3 ms (1.74 FPS) | **425.8 ms (2.35 FPS)** | **−26.1%** | 767.7 ms (1.30 FPS) | **681.2 ms (1.47 FPS)** | **−11.3%** | 88.19 / 85.31 MiB |
| **All Photos Combined (29 imgs)** | 489.1 ms (873.0 ms CPU) | **349.4 ms (819.2 ms CPU)** | **−28.6% wall / −6.2% CPU** | 682.9 ms (693.7 ms CPU) | **599.5 ms (610.1 ms CPU)** | **−12.2% wall / −12.1% CPU** | 81.22 / 78.35 MiB avg |
| **Max ΔScore (13 JPEGs + `IMG_7792`)** | `0.003513` | **`0.003513`** | **0.000000 drift** | `0.003513` | **`0.003513`** | **0.000000 drift** | `0 B` growth, `100%` `no_water` |

---

## 2. Live JIT `448×448` Pipeline (3-Run Independent Averages, 8 HEIC Fixtures)

| Mode | MT (4T) Wall | MT FPS | ST (1T) Wall | ST FPS | Wasm Heap MT / ST | Max ΔScore vs Full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Keyframe (`flags=2`, skip JPEG RT)** | 273.9 ms | 3.65 FPS | 507.9 ms | 1.97 FPS | 51.31 / 48.44 MiB (−2.0 MiB) | `0.012125` (`≤ 0.02–0.03`) |
| **Tracked Frame (`flags=6`, cached mask)** | **65.8 ms** | **15.21 FPS** | **112.2 ms** | **8.92 FPS** | 51.31 / 48.44 MiB | `0.012125` |
| **1:2 Cadence (default live loop)** | **135.1 ms** | **7.40 FPS** | **244.1 ms** | **4.10 FPS** | 51.31 / 48.44 MiB | `0.012125` |
| **1:3 Cadence** | **117.8 ms** | **8.49 FPS** | **211.1 ms** | **4.74 FPS** | 51.31 / 48.44 MiB | `0.012125` |

---

## 3. Adopted Changes & Verification

- **C++ / Wasm:**
  - `ConvDW3x3GELU_HWC` SIMD128 register-accumulated 3×3 + exact FP32 Abramowitz-Stegun `erfc` GELU + contiguous row `memcpy` (`native/src/mask_layers.h`).
  - `FusedTiledDecodeHead` explicit SIMD128 vectorization (`native/src/mask_layers.h`).
  - Enabled `-fopenmp` for MT custom layers & preprocessing (`scripts/build-wasm-ncnn.sh`).
  - Barrier-free OpenMP + SIMD128 `resize_area_u8` (`native/src/resize_lean.cpp`) and precomputed `log_tab`/all-zero-black/int32 `crop_selector` (`native/src/crop_selector.cpp`).
  - Live JIT Wasm fast path (`native/wasm/wasm_api.cpp`): `448×448` zero-copy RGBA input, `flags&2` skip 224×224 Q95 JPEG RT, `flags&4` cached-mask reuse (`50 KB`).
- **Frontend JIT Camera Pipeline:**
  - Ping-pong `ArrayBuffer` transfer (`returnBuffer`) and `liveJit`/`reuseCachedMask` flags in `frontend/src/lib/ncnn-worker.ts`.
  - JPEG file uploads remain on Wasm `predictJpeg` (`max Δ=0.003513`, `100% no_water`, `88.2 / 85.3 MiB`); Exp 4.8 (`createImageBitmap` + `OffscreenCanvas` JPEG decode) was benchmarked in 3-run Headless Chromium and **rejected & reverted** (+84–95 ms slower, +9.6 MiB Wasm RAM, `max Δ=0.0192`, `no-water` false positive).
  - `startNcnnLiveJitLoop` in `frontend/src/lib/ncnn-inference.ts`: `requestVideoFrameCallback` + `OffscreenCanvas` (with graceful fallbacks), 1 frame in-flight, 16×16 RGB global (`>12`) + 4×4 local-patch (`>24`) motion-aware 1:2 keyframe/tracked cadence (3-run Chromium: `0/3 → 3/3` local-shift catch rate, +0.8–1.1 ms grab cost, `0 B` heap growth), `≤ 10 FPS` cap, zero per-frame uploads, auto-pause on `document.hidden`.
  - Auto-run live HUD with Pause/Resume, Stop Camera, and Capture & Predict in `frontend/src/routes/admin.tsx`.
- **Verification:** `scripts/test-wasm-ncnn-parity.mjs` passed (ST & MT, `max Δ=0.003513`, `0 B` heap growth), `vitest` 5/5 files (18/18 tests), `tsc --noEmit` + `vite build` clean.

---

## 4. Phase 4B Speedups (Tracks 4.10–4.19, Zero-RAM-Regression)

3-run independent averages comparing Track 4.10 fair baseline vs Final Phase 4B (`rsimd` auto-selected on Chrome/FF/Safari 18.4+, with standard SIMD128 fallback also passing all gates):

| Workload | Track 4.10 MT (4T) | Final 4B MT (`rsimd`) | Delta MT | Track 4.10 ST (1T) | Final 4B ST (`rsimd`) | Delta ST | Wasm Heap MT / ST |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Live Real Water `720×1280`** | 274.5 ms (3.64 FPS) | **243.3 ms (4.11 FPS)** | **−11.4%** | 518.7 ms (1.93 FPS) | **463.8 ms (2.16 FPS)** | **−10.6%** | 53.1 / 50.3 MiB |
| **Live Synth `720×1280` (`no_water`)** | 209.5 ms (4.77 FPS) | **171.9 ms (5.82 FPS)** | **−17.9%** | 398.7 ms (2.51 FPS) | **368.7 ms (2.71 FPS)** | **−7.5%** | 53.1 / 50.3 MiB |
| **HEIC Capped 640px (`IMG_7792`)** | 283.5 ms (3.53 FPS) | **236.9 ms (4.22 FPS)** | **−16.4%** | 523.2 ms (1.91 FPS) | **469.7 ms (2.13 FPS)** | **−10.2%** | 53.1 / 50.3 MiB |
| **HEIC Full 12MP (`IMG_7792`)** | 289.8 ms (3.45 FPS) | **257.4 ms (3.89 FPS)** | **−11.2%** | 543.5 ms (1.84 FPS) | **496.6 ms (2.01 FPS)** | **−8.6%** | 97.6 / 94.9 MiB |
| **JPEG 12MP (13 imgs)** | 423.4 ms (dec 131.6 / seg 202.1 / reg 63.4) | **357.9 ms** (dec **105.8** / seg **167.9** / reg **58.1**) | **−15.5%** | 677.5 ms (dec 130.7 / seg 390.6 / reg 107.8) | **602.5 ms** (dec **104.7** / seg **349.1** / reg **99.7**) | **−11.1%** | 88.0 / 85.3 MiB |
| **Live JIT `448×448` (Node 1:2)** | 136.0 ms (7.35 FPS) | **117.4 ms (8.52 FPS)** | **−13.7%** | 243.4 ms (4.11 FPS) | **223.6 ms (4.47 FPS)** | **−8.1%** | 51.1 / 48.3 MiB |
| **Live JIT (Headless Chromium)** | 172.5 ms (5.80 FPS, 1:2) | **138.3 ms (7.23 FPS)** (single-sync `rVFC` + adaptive 1:4 static) | **+24.7% FPS** | 246.5 ms (4.06 FPS, 1:2) | **204.2 ms (4.90 FPS)** | **+20.7% FPS** | 53.1 / 50.3 MiB |
| **Max ΔScore (13 JPEGs + `IMG_7792`)** | `0.003513` | **`0.003004`** (`rsimd`) / `0.004022` (`simd`) | **Pass (`≤ 0.01`)** | `0.003513` | **`0.003004`** (`rsimd`) / `0.004022` (`simd`) | **Pass (`≤ 0.01`)** | `0 B` growth, `100%` `no_water` |

**Adopted Phase 4B Tracks:**
- **4.13:** `SRConvLN_HWC` (`native/src/mask_layers.h`, `167→137` SegFormer layers, `.bin` unchanged)
- **4.14:** `SEBlockSwish` (`native/src/mask_layers.h`, `200→120` Regressor layers, `.bin` unchanged)
- **4.15:** `scripts/patches/ncnn-mha-low-heads-mt.patch` (4T `qk_gemm`/`qkv_gemm` when `num_heads < opt.num_threads`)
- **4.16:** `scripts/patches/ncnn-wasm-relaxed-simd-fma.patch` (2,238 `_mm_comp_fmadd_ps`/`fnmadd_ps` → `wasm_f32x4_relaxed_madd`/`nmadd`) + dual binaries & runtime `WebAssembly.validate` fallback (`frontend/src/lib/ncnn-worker.ts`)
- **4.17:** `scripts/patches/jpeg-wasm-simd128.patch` (bit-for-bit exact SIMD128 `ycc_rgb_convert` + `h2v2_fancy_upsample`)
- **4.18:** Single-sync `rVFC` + adaptive 1:2→1:4 static-scene cadence (`frontend/src/lib/ncnn-inference.ts`; A/B/C aspect-ratio benchmarked and deferred pending on-device camera test)

**Rejected & Reverted Tracks:** **4.11** (`TrackingAllocator` bypass — noise/no win), **4.12** (`DecodeLogitDiff + Interp` — 0 ms gain).

---

## 5. Updated Artifact Checksums (Phase 4B Final)

| Artifact | Size | SHA-256 |
| --- | --- | --- |
| `ncnn-worker-st.js` | 25 KB | `4476190e54fa8381dcd8ef5fd95f0209f757e30f0050ca4401b356b1fd0bf61c` |
| `ncnn-worker-st.wasm` | 2.5 MB | `c03f9d5c38721ea4919505a2b423dc6e8de458ec797f2500e254734ff5ffa8b4` |
| `ncnn-worker-st-rsimd.js` | 25 KB | `6d760c01be691b67b1c6896c704d562e3bf92be5dc61ca04974d459e0090e7de` |
| `ncnn-worker-st-rsimd.wasm` | 2.5 MB | `0768c8508ae18d010b8b9056e457882d8d4149398bfe453a12150ef38574aece` |
| `ncnn-worker-mt.js` | 40 KB | `d729ca7c5a2826592dbd42e29ce69ac5099d3c1f00e0714f9d41a66c1855cea7` |
| `ncnn-worker-mt.wasm` | 2.6 MB | `70f75c283e42f121c1e22a478a9fc05425de3ef221d799842e6839f9d4f366d7` |
| `ncnn-worker-mt-rsimd.js` | 40 KB | `785c3cbd19f3876eff98556a6cc16984d49bfe5bf860167bf717c088698c406d` |
| `ncnn-worker-mt-rsimd.wasm` | 2.6 MB | `0589cc9b9840187490c3b0dbdb19377c3de768e8ba11342ea0e648bdf2b5b8c0` |
| `segformer_b0_step1_448.ncnn.param` | 11 KB | `f63928da1745278619f5a8c35429e8ee95f1a6a3c42b3f2074c806990b60e928` |
| `segformer_b0_step1_448.ncnn.bin` | 6.7 MB | `0a00a08b8888f889947a1707fa1ebeaf520132a850b8ebc7a448f764683ca54e` |
| `regressor_fast_v2.2.ncnn.param` | 10 KB | `2d40619c5a04c58b2be24b843a0f722823f1c5fd8eea2c2d06e388848fbf723c` |
| `regressor_fast_v2.2.ncnn.bin` | 7.7 MB | `61fad07b19d648acfc8278c2b9d02ad68ebb5b6ab9f7313ae1d1fa768d659a8b` |
