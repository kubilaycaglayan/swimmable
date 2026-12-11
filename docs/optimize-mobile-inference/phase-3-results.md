# Phase 3 Results — RAM Reduction (Local Verification)

**Status:** All Phase 3 optimizations, conditional fallbacks, and HEIC + JPEG baselines/experiments have been implemented, benchmarked in isolation, and verified locally.

---

## 1. Before vs After Summary (Local Node Wasm Benchmarks, Pre-Phase 3 `0fe90e2` + `pinned-001` vs Final Phase 3 + `pinned-002-fp16`)

| Metric | Baseline ST (1T) | Phase 3 + Fox ST (1T) | Delta ST | Baseline MT (4T) | Phase 3 + Fox MT (4T) | Delta MT |
| --- | --- | --- | --- | --- | --- | --- |
| **Model Download Payload** | 30.8 MB | **14.4 MB** | **−53.2%** | 30.8 MB | **14.4 MB** | **−53.2%** |
| **Ready Wasm Heap (`malloc` used)** | 92.2 (59.2) MiB | **48.0 (23.8) MiB** | **−47.9%** | 132.8 (81.3) MiB | **48.0 (29.3) MiB** | **−63.9%** |
| **Live Camera (`720×1280` RGBA) Heap** | 288.7 MiB | **88.2 MiB** | **−69.4%** | 330.5 MiB | **93.7 MiB** | **−71.6%** |
| **HEIC Full (`3024×4032` RGBA) Heap** | 428.8 MiB | **134.7 MiB** | **−68.6%** | 402.9 MiB | **140.2 MiB** | **−65.2%** |
| **HEIC Capped (`640×853` RGBA) Heap** | 284.0 MiB | **88.2 MiB** | **−68.9%** | 330.5 MiB | **93.7 MiB** | **−71.6%** |
| **12 MP JPEG (`sample-converted.jpg`) Heap** | 375.7 MiB | **123.1 MiB** | **−67.2%** | 396.6 MiB | **128.6 MiB** | **−67.6%** |
| **SegFormer Peak Blob / Workspace** | 98.8 / 49.0 MiB | **39.9 / 12.3 MiB** | **−59.6% / −74.9%** | 98.8 / 49.0 MiB | **39.9 / 12.3 MiB** | **−59.6% / −74.9%** |
| **Live Camera (`720×1280` RGBA) Latency** | 889.2 ms | **476.9 ms** | **−46.4% (faster)** | 496.5 ms | **316.4 ms** | **−36.3% (faster)** |
| **HEIC Full (`3024×4032` RGBA) Latency** | 1160.1 ms | **719.9 ms** | **−37.9% (faster)** | 789.8 ms | **475.5 ms** | **−39.8% (faster)** |
| **HEIC Capped (`640×853` RGBA) Latency** | 1113.9 ms | **622.9 ms** | **−44.1% (faster)** | 660.1 ms | **396.0 ms** | **−40.0% (faster)** |
| **12 MP JPEG (`sample-converted.jpg`) Latency** | 1161.8 ms | **766.6 ms** | **−34.0% (faster)** | 748.9 ms | **565.4 ms** | **−24.5% (faster)** |
| **Heap Growth (Iter 1 → 10)** | 0 B | **0 B** | Flat | 0 B | **0 B** | Flat |
| **Max Score Drift (13 JPEGs + HEIC Full)** | 0.000004 | **0.003513** | Pass (`≤ 0.01`) | 0.000004 | **0.003513** | Pass (`≤ 0.01`) |
| **`no_water` Agreement** | 100% | **100%** | Pass | 100% | **100%** | Pass |

---

## 2. Per-Image Verification Metrics (Final Phase 3 MT 4T, `pinned-002-fp16`)

| Fixture | Format / Resolution | Reference Score | Wasm Score | Δ Correctness | Latency (ms) | Wasm Heap (MiB) |
| --- | --- | --- | --- | --- | --- | --- |
| `sample-converted.jpg` | JPEG `3024×4032` | `0.581000` | `0.581987` | `0.000987` | 601.5 | 151.6 |
| `low-0.078` (`a86019f9…img`) | JPEG `4032×3024` | `0.077584` | `0.078577` | `0.000993` | 636.3 | 151.6 |
| `mid-0.369` (`82a9383a…img`) | JPEG `4032×3024` | `0.369494` | `0.368381` | `0.001113` | 620.6 | 151.6 |
| `mid-0.539` (`11d607f1…img`) | JPEG `4032×3024` | `0.538913` | `0.538690` | `0.000223` | 628.7 | 151.6 |
| `high-0.729` (`87085cc2…img`) | JPEG `4032×3024` | `0.729494` | `0.729900` | `0.000405` | 623.6 | 151.6 |
| `high-0.948` (`9d0ea88d…img`) | JPEG `4032×3024` | `0.947985` | `0.947890` | `0.000095` | 637.2 | 151.6 |
| `no-water` (`69e881f7…jpg`) | JPEG `4032×3024` | `no_water` | `no_water` | 100% match | 568.8 | 151.6 |
| `IMG_7792.HEIC` (full decoded RGBA) | HEIC→RGBA `3024×4032` | `0.572122` | `0.572998` | `0.000875` | 503.0 (excl. HEIC decode) | 163.2 |
| `IMG_7792.HEIC` (capped RGBA) | HEIC→RGBA `640×853` | `0.572122` | `0.580242` | `0.008119` | 443.7 (excl. HEIC decode) | 104.4 |
| Synthetic live camera | RGBA `720×1280` | `no_water` | `no_water` | 100% match | 371.0 | 116.7 |

---

## 3. Adopted vs Rejected Optimizations (Tested One-by-One in Isolation)

| Optimization | Outcome | Impact |
| --- | --- | --- |
| **Init `BufferDataReader` streaming** (`native/src/models.cpp`, `wasm_api.cpp`) | **Adopted** | −48 MiB MT live heap, −80 MiB MT JPEG heap; eliminates `seg_bin_`/`reg_bin_` duplication |
| **Offline `ncnnoptimize 65536` FP16 weights** (`.private/native-conversion/pinned-002-fp16/`) | **Adopted** | −51.6% download (30.8 → 14.9 MB), −15 MiB init heap, `max ΔScore = 0.001113` |
| **Bypass `PoolAllocator` → direct coalescing Wasm `dlmalloc`** (`wasm_api.cpp`) | **Adopted** | −79 MiB MT live heap, −83 MiB ST live heap, −113 MiB ST JPEG heap |
| **Emscripten heap flags (`32MB` init, `512KB` stack, `8MB` linear step)** (`scripts/build-wasm-ncnn.sh`) | **Adopted** | −18 MiB MT live heap, −25 MiB MT JPEG heap, −21 MiB MT ready heap |
| **Algebraic SegFormer decode-head decomposition** (`Concat + Conv1x1` → 4× `Conv1x1` before `Interp` + `Add` + `ReLU`) | **Adopted** | −68 MiB MT & ST live heap (`segBlobPeak 98.8→39.9 MiB`, `segWsPeak 49.0→12.3 MiB`), 11–25% faster, `0.000000` extra score drift |
| **Zero-copy direct RGBA `resize_area_u8(cn=4)` → `PIXEL_RGBA2RGB` + 4-ch Lanczos4 ROI** (`wasm_api.cpp`) | **Adopted** | HEIC full heap `192.6→141.2 MiB` ST (−51 MiB), `181.6→163.2 MiB` MT (−18 MiB); HEIC 640 `116.7→104.4 MiB` MT; faster with exact parity (`Δ=0.000875`) |
| **Persistent Wasm input buffer + 640 px camera short-edge cap** (`ncnn-worker.ts`, `ncnn-inference.ts`) | **Adopted** | Eliminates per-frame `malloc`/`free` churn and caps mobile camera canvas memory |
| Shared `PoolAllocator` (`size_compare_ratio=0.75`) | **Rejected** | Regressed live heap (+49 to +62 MiB) due to uncoalesced pool fragmentation |
| `-sMALLOC=emmalloc` | **Rejected** | Regressed MT heap (+5.7 MiB) and latency (+32 ms) vs `dlmalloc` |
| Skip 224×224 Q95 JPEG round-trip | **Rejected** | Failed parity gate (`max ΔScore = 0.0277 > 0.01`), 0 MiB RAM saved |
| Fused `ncnn::Mat::from_pixels_resize(PIXEL_RGBA2RGB)` (bilinear) | **Rejected** | Bilinear aliasing drifted `heic640Diff` to `0.03295 > 0.01` (superseded by zero-copy `resize_area_u8`) |
| `use_packing_layout = false` | **Rejected** | Regressed MT RAM (+3.5 to +16 MiB) and latency (+200 ms) |
| `use_winograd_convolution = false` | **Rejected** | 0.0 MiB RAM gain, slower JPEG inference |
| `use_sgemm_convolution = false` | **Rejected** | 0.0 MiB RAM gain, slower inference |
| SegFormer `384×384` / `320×320` input | **Rejected** | Failed parity (`ΔScore = 0.0895 / 0.1978`) and `no_water` agreement (`false`) |
| INT8 PTQ Regressor / SegFormer (`ncnn2table` KL + `ncnn2int8`) | **Rejected** | Failed parity (`ΔScore = 0.1959 / 0.0694`); INT8 SegFormer also 25–35% slower on Wasm SIMD128 |

---

## 4. Pinned Artifact Checksums (`pinned-002-fp16` & Wasm Bundles)

| Artifact | Size | SHA-256 |
| --- | --- | --- |
| `segformer_b0_step1_448.ncnn.param` | 16 KB | `5a96b785cab2aa61e74df801d4dacbef52293d6c12bdea263a9ff9598154875f` |
| `segformer_b0_step1_448.ncnn.bin` | 6.7 MB | `b032686446fdf66f7bba495df713eca1692f7c16e623d092faae4f77a2cf71fe` |
| `regressor_fast_v2.2.ncnn.param` | 16 KB | `6693ef2cb5ebcb157860ac15cf7970996e29c2412165d48ee09f6dc3f7f4fcd5` |
| `regressor_fast_v2.2.ncnn.bin` | 7.7 MB | `61fad07b19d648acfc8278c2b9d02ad68ebb5b6ab9f7313ae1d1fa768d659a8b` |
| `ncnn-worker-st.js` | 25 KB | `1c380889f4d5da0b55922b41969e717ebb9a996623599c28072768b3a95af7eb` |
| `ncnn-worker-st.wasm` | 3.8 MB | `63998858fd4ea48f02aaefe5a02a3e4cee62e86ea104f6860750555339031423` |
| `ncnn-worker-mt.js` | 40 KB | `ab7436883ba156379e34c937e140d200b81e41133cb7e7aca22e3b929faa337b` |
| `ncnn-worker-mt.wasm` | 4.1 MB | `2a49876f3418a5819c633bc955f555c2eae3068c0cb7bcb31c8d72b71f8f289b` |
