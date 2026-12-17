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

## 4. Updated Wasm Artifact Checksums

| Artifact | Size | SHA-256 |
| --- | --- | --- |
| `ncnn-worker-st.js` | 25 KB | `786b503cb349bc5d429d72db6dede8f6aea54160dd17b0d36e2db11b69e99e62` |
| `ncnn-worker-st.wasm` | 2.5 MB | `9a8069b74c469c6fe55d08a7ff695b2472eddafe9ab133d2146a56dcd90c02f8` |
| `ncnn-worker-mt.js` | 40 KB | `2b28c65e3dddd2c6884561cd1613c1d47577f3e506817584a72134b4f116ffa0` |
| `ncnn-worker-mt.wasm` | 2.6 MB | `88fee9a032938b49c5392a917f0986b61b22c45a2bf909db237674aef2e5bf0e` |
