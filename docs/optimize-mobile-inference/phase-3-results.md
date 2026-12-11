# Phase 3 Results — RAM Reduction (Local Verification)

**Status:** All Phase 3 optimizations, conditional fallbacks, and HEIC + JPEG baselines/experiments have been implemented, benchmarked in isolation, and verified locally.

---

## 1. Before vs After Summary (Local Node Wasm Benchmarks, Pre-Phase 3 `0fe90e2` + `pinned-001` vs Final Phase 3 + `pinned-002-fp16`)

| Metric | Baseline ST (1T) | Final Phase 3 + Fox ST (1T) | Delta ST | Baseline MT (4T) | Final Phase 3 + Fox MT (4T) | Delta MT |
| --- | --- | --- | --- | --- | --- | --- |
| **Model Download Payload** | 30.8 MB | **14.4 MB** | **−53.2%** | 30.8 MB | **14.4 MB** | **−53.2%** |
| **Ready Wasm Heap (`malloc` used)** | 92.2 (59.2) MiB | **42.0 (23.8) MiB** | **−54.4%** | 132.8 (81.3) MiB | **46.0 (26.6) MiB** | **−65.4%** |
| **Live Camera (`720×1280` RGBA) Heap** | 288.7 MiB | **63.4 MiB** | **−78.0%** | 330.5 MiB | **66.2 MiB** | **−80.0%** |
| **HEIC Full (`3024×4032` RGBA) Heap** | 428.8 MiB | **97.9 MiB** | **−77.2%** | 402.9 MiB | **100.8 MiB** | **−75.0%** |
| **HEIC Capped (`640×853` RGBA) Heap** | 284.0 MiB | **59.6 MiB** | **−79.0%** | 330.5 MiB | **62.3 MiB** | **−81.1%** |
| **12 MP JPEG (`sample` / `13-img` max) Heap** | 375.7 MiB | **86.3 / 92.7 MiB** | **−77.0% / −75.3%** | 396.6 MiB | **89.1 / 95.4 MiB** | **−77.5% / −75.9%** |
| **SegFormer Peak Blob / Workspace** | 98.8 / 49.0 MiB | **16.4 / 9.5 MiB** | **−83.4% / −80.6%** | 98.8 / 49.0 MiB | **16.4 / 9.5 MiB** | **−83.4% / −80.6%** |
| **Wasm Binary Size (`.wasm`)** | 3.8 MB | **2.5 MB** | **−34.2%** | 4.0 MB | **2.6 MB** | **−35.0%** |
| **Live Camera (`720×1280` RGBA) Latency** | 889.2 ms | **479.9 ms** | **−46.0% (faster)** | 496.5 ms | **327.1 ms** | **−34.1% (faster)** |
| **HEIC Full (`3024×4032` RGBA) Latency** | 1160.1 ms | **730–832 ms** | **−28–37% (faster)** | 789.8 ms | **488.6 ms** | **−38.1% (faster)** |
| **HEIC Capped (`640×853` RGBA) Latency** | 1113.9 ms | **605.4 ms** | **−45.6% (faster)** | 660.1 ms | **400.6 ms** | **−39.3% (faster)** |
| **13-JPEG Avg Wall Latency / CPU Time** | 1161.8 ms *(sample)* | **774.2 ms / 782 ms CPU** | **−33.4% (faster)** | 748.9 ms *(sample)* | **583.3 ms / 992 ms CPU** | **−22.1% (faster)** |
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
| `segformer_b0_step1_448.ncnn.param` | 16 KB | `fadb9ba59ac0ac6962fe58189664e602024fbb947891bd4bfdd8fda71f340d41` |
| `segformer_b0_step1_448.ncnn.bin` | 6.7 MB | `0a00a08b8888f889947a1707fa1ebeaf520132a850b8ebc7a448f764683ca54e` |
| `regressor_fast_v2.2.ncnn.param` | 16 KB | `6693ef2cb5ebcb157860ac15cf7970996e29c2412165d48ee09f6dc3f7f4fcd5` |
| `regressor_fast_v2.2.ncnn.bin` | 7.7 MB | `61fad07b19d648acfc8278c2b9d02ad68ebb5b6ab9f7313ae1d1fa768d659a8b` |
| `ncnn-worker-st.js` | 25 KB | `84d7dce8d11870b3ab2a731a96cd17972aa37716571eaab493b29bc536997ed0` |
| `ncnn-worker-st.wasm` | 2.5 MB | `e451b5aba4912a7a048ab5e6bdc137a2fdb763913322da799d23609f43e2c651` |
| `ncnn-worker-mt.js` | 40 KB | `af482491065e124956bec17bd3ccad304de69fd09ca50988053a496355bb20c1` |
| `ncnn-worker-mt.wasm` | 2.6 MB | `6544b5c2907eba9c3132953a1989fa01d2703645cf112acdf2c56c4303de2bf2` |
