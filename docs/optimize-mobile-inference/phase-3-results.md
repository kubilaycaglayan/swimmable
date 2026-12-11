# Phase 3 Results — RAM Reduction (Local Verification)

**Status:** Local parity, heap-stability, and RAM benchmarks complete and passing. Awaiting user approval before deployment and iPhone Safari Web Inspector re-test.

---

## 1. Before vs After Summary (Local Node Wasm Benchmarks)

| Metric | Baseline ST (1T) | Phase 3 ST (1T) | Delta ST | Baseline MT (4T) | Phase 3 MT (4T) | Delta MT |
| --- | --- | --- | --- | --- | --- | --- |
| **Model Download Payload** | 30.8 MB | **14.9 MB** | **−51.6%** | 30.8 MB | **14.9 MB** | **−51.6%** |
| **Ready Wasm Heap** | 92.2 MiB | **56.0 MiB** | **−36.2 MiB** | 132.8 MiB | **56.0 MiB** | **−76.8 MiB** |
| **Ready `malloc` Used** | 59.2 MiB | **30.1 MiB** | **−29.1 MiB** | 81.3 MiB | **35.6 MiB** | **−45.7 MiB** |
| **Live Camera (720×1280 RGBA) Heap** | 288.7 MiB | **123.4 MiB** | **−165.3 MiB (−57.3%)** | 330.5 MiB | **116.7 MiB** | **−213.8 MiB (−64.7%)** |
| **12 MP JPEG (`sample-converted.jpg`) Heap** | 375.7 MiB | **129.6 MiB** | **−246.1 MiB (−65.5%)** | 396.6 MiB | **151.6 MiB** | **−245.0 MiB (−61.8%)** |
| **SegFormer Peak Blob / Workspace** | 98.8 / 49.0 MiB | **39.9 / 12.3 MiB** | **−58.9 / −36.7 MiB** | 98.8 / 49.0 MiB | **39.9 / 12.3 MiB** | **−58.9 / −36.7 MiB** |
| **Live Camera Median Latency** | 782.2 ms | **583.3 ms** | **−25.4% (faster)** | 405.5 ms | **362.4 ms** | **−10.6% (faster)** |
| **12 MP JPEG Median Latency** | 1063.7 ms | **862.8 ms** | **−18.9% (faster)** | 706.1 ms | **615.4 ms** | **−12.8% (faster)** |
| **Heap Growth (Iter 1 → 10)** | 0 B | **0 B** | Flat | 0 B | **0 B** | Flat |
| **Max Score Drift (7 Historic Fixtures)** | 0.000004 | **0.001113** | Pass (`≤ 0.01`) | 0.000004 | **0.001113** | Pass (`≤ 0.01`) |
| **`no_water` Agreement** | 100% | **100%** | Pass | 100% | **100%** | Pass |

---

## 2. Per-Image Verification Metrics (MT 4T, `pinned-002-fp16`)

| Fixture | Format / Resolution | Reference Score | Wasm Score | Δ Correctness | Latency (ms) | Wasm Heap (MiB) |
| --- | --- | --- | --- | --- | --- | --- |
| `sample-converted.jpg` | JPEG `3024×4032` | `0.581000` | `0.581987` | `0.000987` | 615.4 (warm) / 821.0 (cold) | 151.6 |
| `low-0.078` (`a86019f9…img`) | JPEG `4032×3024` | `0.077584` | `0.078577` | `0.000993` | 636.3 | 151.6 |
| `mid-0.369` (`82a9383a…img`) | JPEG `4032×3024` | `0.369494` | `0.368381` | `0.001113` | 620.6 | 151.6 |
| `mid-0.539` (`11d607f1…img`) | JPEG `4032×3024` | `0.538913` | `0.538690` | `0.000223` | 628.7 | 151.6 |
| `high-0.729` (`87085cc2…img`) | JPEG `4032×3024` | `0.729494` | `0.729900` | `0.000405` | 623.6 | 151.6 |
| `high-0.948` (`9d0ea88d…img`) | JPEG `4032×3024` | `0.947985` | `0.947890` | `0.000095` | 637.2 | 151.6 |
| `no-water` (`69e881f7…jpg`) | JPEG `4032×3024` | `no_water` | `no_water` | 100% match | 568.8 | 151.6 |
| `IMG_7792.HEIC` (full decoded RGBA) | HEIC→RGBA `3024×4032` | `0.572122` | `0.572998` | `0.000876` | 503.8 (excl. HEIC decode) | 178.1 |
| `IMG_7792.HEIC` (capped RGBA) | HEIC→RGBA `640×853` | `0.572122` | `0.580242` | `0.008120` | 438.0 (excl. HEIC decode) | 116.8 |
| Synthetic live camera | RGBA `720×1280` | `no_water` | `no_water` | 100% match | 362.4 | 116.7 |

---

## 3. Adopted vs Rejected Optimizations (Tested One-by-One in Isolation)

| Optimization | Outcome | Impact |
| --- | --- | --- |
| **Init `BufferDataReader` streaming** (`native/src/models.cpp`, `wasm_api.cpp`) | **Adopted** | −48 MiB MT live heap, −80 MiB MT JPEG heap; eliminates `seg_bin_`/`reg_bin_` duplication |
| **Offline `ncnnoptimize 65536` FP16 weights** (`.private/native-conversion/pinned-002-fp16/`) | **Adopted** | −51.6% download (30.8 → 14.9 MB), −15 MiB init heap, `max ΔScore = 0.001113` |
| **Bypass `PoolAllocator` → direct coalescing Wasm `dlmalloc`** (`wasm_api.cpp`) | **Adopted** | −79 MiB MT live heap, −83 MiB ST live heap, −113 MiB ST JPEG heap |
| **Emscripten heap flags (`32MB` init, `512KB` stack, `8MB` linear step)** (`scripts/build-wasm-ncnn.sh`) | **Adopted** | −18 MiB MT live heap, −25 MiB MT JPEG heap, −21 MiB MT ready heap |
| **Algebraic SegFormer decode-head decomposition** (`Concat + Conv1x1` → 4× `Conv1x1` before `Interp` + `Add` + `ReLU`) | **Adopted** | −68 MiB MT & ST live heap (`segBlobPeak 98.8→39.9 MiB`, `segWsPeak 49.0→12.3 MiB`), 11–25% faster, `0.000000` extra score drift |
| **Persistent Wasm input buffer + 640 px camera short-edge cap** (`ncnn-worker.ts`, `ncnn-inference.ts`) | **Adopted** | Eliminates per-frame `malloc`/`free` churn and caps mobile camera canvas memory |
| Shared `PoolAllocator` (`size_compare_ratio=0.75`) | **Rejected** | Regressed live heap (+49 to +62 MiB) due to uncoalesced pool fragmentation |
| `-sMALLOC=emmalloc` | **Rejected** | Regressed MT heap (+5.7 MiB) and latency (+32 ms) vs `dlmalloc` |
| Skip 224×224 Q95 JPEG round-trip | **Rejected** | Failed quality gate (`max ΔScore = 0.0277 > 0.01`), 0 MiB RAM saved |

---

## 4. Acceptance Criteria Status
- **Automated parity suite (`|Δscore| ≤ 0.01`, 100% `no_water`, 0 B growth iter 1→10):** **PASS** (`0.001113` max drift across 7 fixtures, `0 B` heap growth).
- **Wasm heap target (`≤ 110–130 MiB`):** **PASS** (**116.7 MiB** MT 4T, **123.4 MiB** ST 1T; both models remain resident).
- **Model download payload (~50% drop):** **PASS** (**30.8 MB → 14.9 MB**, −51.6%).
- **Next step (pending user approval):** Deploy updated `api` (`pinned-002-fp16` manifest) + `frontend` (`ncnn-worker-{st,mt}.{js,wasm}`, `ncnn-worker.ts`, `ncnn-inference.ts`) and run iPhone Safari Web Inspector verification (10 captures + 30 s idle + 60 s background/foreground).

---

## 5. Pinned Artifact Checksums (`pinned-002-fp16` & Wasm Bundles)

| Artifact | Size | SHA-256 |
| --- | --- | --- |
| `segformer_b0_step1_448.ncnn.param` | 18 KB | `183923ad207fd8cf9a2969239889e6cc2be4c883ef0363c85122291859e7c68c` |
| `segformer_b0_step1_448.ncnn.bin` | 7.2 MB | `f8516c0f87f7bea0db69206ac2687ca6dd20c71a3aa0ac1e7a43a6988fc3565a` |
| `regressor_fast_v2.2.ncnn.param` | 15 KB | `e7b3985dafaf5672173486ea0645ab179d57fe3f06d260837aa3e0806a4410c3` |
| `regressor_fast_v2.2.ncnn.bin` | 7.7 MB | `61fad07b19d648acfc8278c2b9d02ad68ebb5b6ab9f7313ae1d1fa768d659a8b` |
| `ncnn-worker-st.js` | 25 KB | `e2e3f2cc476f0dfcf1ceb4006cc0ae2d7e87eae4c568312debbe69c575304154` |
| `ncnn-worker-st.wasm` | 3.8 MB | `7016c3fe6ceae8317569fc484266897deb4391e524d8e8299facc6b258234eca` |
| `ncnn-worker-mt.js` | 40 KB | `d62b122923f8f1c6dba7b642e57caca05b3f7e5b954a6a8a13308c129e2ef873` |
| `ncnn-worker-mt.wasm` | 4.0 MB | `32d18998d8e6f4828f4ba5a11931f446d7053d5b61ff2925e20262d3296ae3d5` |
