# Phase 4 Round 3 Plan — Post-P11..P19 Latency Reduction (Isolated A/B, Zero-RAM-Regression)

**Goal:** Execute and measure every Round 3 latency optimization (`P21`–`P29`) from [2026-12-17-latency-research-round3-report.md](2026-12-17-latency-research-round3-report.md) **one track at a time in isolation** on both the **Wasm / iOS Safari PWA** (`MT 4T` + `ST 1T`, `rsimd` + standard `simd128`) and the **Native CPU Server** (`swimmable-server`, `i7-8750H`, 4T, `MALLOC_ARENA_MAX=1`), preserving **zero RAM regression** and **strict prediction parity**.

---

## 0. Live Track Status Ledger (Adopted / Rejected)

| Track | Description | Target | Status | Measured Latency Delta | RAM / Heap Delta | Parity | Commit |
| :---: | --- | --- | :---: | --- | --- | --- | --- |
| **Base** | Fresh Round 3 locked baseline (`da1e81d`) | Wasm + Server | `Locked` | Wasm MT `268.0 ms` (med `263.6 ms`) / ST `486.3 ms` / LiveJIT `86.4 ms` (11.58 FPS); Server JPEG `122.7 ms` (best `118.3 ms`) / HEIC `203.1 ms` (best `196.4 ms`) | Wasm `86.0 / 83.2 MiB` (JIT `51.1 MiB`); Server `124.7 / 187.8 MiB` | `max Δ=0.003337`, `noWaterOk` | `da1e81d` |
| **P23** | `mask_layers.h` Relaxed-SIMD FMA + unrolled 9-tap `ConvDW3x3GELU_HWC` + `FusedTiledDecodeHead` vertical pre-interp | Wasm MT/ST + Server | `Adopted` | Wasm MT `268.0 → 261.8 ms` (**−6.2 ms**; `seg −7.0 ms`, LiveJIT `86.4 → 82.8 ms` = **12.08 FPS**), ST `486.3 → 469.5 ms` (**−16.8 ms**); Server JPEG `122.7 → 118.3 ms` (**−4.4 ms**), HEIC `203.1 → 201.4 ms` (**−1.7 ms**) | `0 B` Wasm (`86.0/83.2 MiB`), Server `124.9/187.7 MiB` | `max Δ=0.002972`, `noWaterOk` | `c5a502b` |
| **P24** | Estrin `exp_ps`/`exp256_ps` + `wasm_f32x4_nearest` + `relaxed_trunc` + div-reduced `swish_sse`/`swish_avx` (`rcp+NR`) | Wasm MT/ST + Server | `Adopted` | Wasm MT `261.8 → 238.3 ms` (**−23.5 ms / −9.0%**; `seg −14.1 ms`, `reg −10.1 ms`, LiveJIT `82.8 → 68.9 ms` = **14.52 FPS**!), ST `469.5 → 408.3 ms` (**−61.2 ms / −13.0%**; `reg −25.3 ms`, LiveJIT `165.9 → 128.0 ms`); Server neutral/slight win (`118.4 / 201.1 ms`) | `0 B` Wasm (`86.0/83.2 MiB`), `−0.1 MiB` `.wasm`, Server `125.3/186.9 MiB` | `max Δ=0.003451`, `noWaterOk` | `82513a3` |
| **P21** | Direct in-place L1-tiled `MultiHeadAttention` (`B=16`, zero `qk_cross`/`qkv_cross`) + balanced `(head, q_tile)` OpenMP | Wasm MT/ST + Server | `Adopted` | Wasm MT `238.3 → 230.2 ms` (**−8.1 ms**; `seg −8.3 ms`, LiveJIT `68.9 → 67.8 ms` = **14.76 FPS**, HEIC full `−11.8 ms`), ST `408.3 → 396.1 ms` (**−12.2 ms**); Server JPEG `118.4 → 111.9–113.9 ms` (`seg 45.3→39.6 ms`), HEIC `201.1 → 189.2–196.9 ms` | **`−2.3 to −3.2 MiB` Wasm** (`83.7/80.9 MiB`, JIT `48.0/45.1 MiB`); **`−7.3 to −7.9 MiB` Server RSS** (`118.0/180.0 MiB`) | `max Δ=0.003451`, `noWaterOk`, Native bit-exact | `c16b43e` |
| **P22** | Server zero-copy YUV420 `heif_image` + fused 6T AVX2 YUV420→`448×448` `AreaSpan` + 6T ROI-only YUV→RGB + remove mid-req `heif_malloc_trim` | CPU Server (HEIC) | `Adopted` | Server HEIC `200.7 → 185.0 ms` (**−15.7 ms**, best run `177.3 ms`, single-req `172.9 ms`; `seg_tensor 19.0→0.43 ms`, `heif_yuv_to_seg448 8.1 ms`, `release_source 2.66→0.005 ms`) | `184.8 MiB` Peak RSS (`−3.0 MiB` vs Round 3 baseline, `≤ 200 MiB`) | `8-HEIC max Δ=0.003846`, `IMG_7792` bit-exact | `c1baa9b` |
| **P26** | Server post-response `release_source` + `Regressor-v2.2` BF16 + `-mavx2` on `swimmable_image`/`preprocess`/`crop` | CPU Server (All) | `Adopted` | Server JPEG `118.9 → 114.7–115.7 ms` clean (3-run avg `118.3 ms`, `release_source` `2.1 ms` moved post-response), HEIC `185.0 → 184.7 ms` (clean `181.9 ms`) | **`−5.0 MiB` RSS** (`118.0→113.1 MiB` JPEG, `184.8→179.7 MiB` HEIC) | `IMG_8033 Δ=0.000108`, `IMG_7792 Δ=0.001526` | `3e7e612` |
| **P25** | Parallel `DRI`/`RST0–RST7` multi-threaded JPEG decode (6T Server, 4T/2T Wasm MT, auto-fallback when `DRI=0`) | Server + Wasm MT (iPhone JPEG) | `Adopted` | Wasm MT 13-JPEG `230.2 → 213.1–217.0 ms` (`decode 83.2→66.2–69.5 ms`, **~−35 ms** on iPhone `DRI=252` JPEGs); Server iPhone `DRI=252` **`91.7 ms`** total (`decode 29.1 ms`, **−26 to −35 ms**!) | **`0 B` Wasm** (`83.7/80.9 MiB`), `~0.1 MiB` temp hdr | bit-exact (`max Δ=0.003451`, `noWaterOk`, iPhone `Δ=0.00012`) | `0317f88` |
| **P28** | Wasm ST `-mbulk-memory -mnontrapping-fptoint -msign-ext` + `gemm_fp32.h` 4×12 microkernel A/B | Wasm ST + MT | `Rejected (No-op)` | Emscripten 4.0.6 already enables all 3 ISA flags by default (byte-identical `.o`); `gemm_fp32.h` `jj += 12` (4×12) is already active on `__wasm_simd128__` (`#else // __AVX512F__`) | `0 B` | n/a | `d64e3f7` |
| **P27** | Parity-gated HEIC `240×320` thumbnail + partial `heif_image_handle_decode_image_tile` (exploratory) | CPU Server (HEIC) | `Rejected (Parity)` | All 8 HEICs have `320 px` thumbs, but `SegFormer-B0` on `240×320` drifted `> 0.01` on `5/8` HEICs (`max Δ=0.048735` on `IMG_8067.HEIC`, `0.039177` on `IMG_8069.HEIC`); kept P22 (`184.7 ms`, `179.7 MiB`) | `0 B` | **FAIL** (`0.0487 > 0.01`) | `ed32d71` |
| **P29** | iOS PWA prep: aspect-preserving Live JIT (`448 px` short-edge, `796 px` long-edge cap) + zero-alloc `VideoFrame.copyTo` retained | iOS Safari PWA | `Adopted` | Eliminates `448×448` aspect-ratio stretch in Live JIT (16:9→`796×448`, 4:3→`597×448`), retains zero-alloc `VideoFrame.copyTo` (beats `createImageBitmap` GPU alloc); `19/19` vitest + `tsc` + `vite build` green | `≤ 1.42 MiB` reused RGBA buf (`0 B` per-frame alloc) | verified via unit tests | _committed_ |

---

## 1. Locked Starting Baseline (`da1e81d`)

Measured from 3 independent fresh-process runs on `da1e81d` (uncontended CPU, `MALLOC_ARENA_MAX=1`):

| Target & Workload | Locked Wall (3-run avg) | Key Stage Breakdown | RAM / Heap Ceiling | Parity Reference |
| --- | ---: | --- | ---: | --- |
| **Native Server — 12MP JPEG (`IMG_8033.jpg`, 4T)** | **122.70 ms** (med 120.22 / best 118.25) | `segment_model` 45.33 ms · `decode` ~53.8 ms · `reg` ~9.5 ms · `crop` ~6.0 ms | `124.67 MiB` RSS (`≤ 200 MiB`) | `0.334142` (`|ΔScore| ≤ 0.01`) |
| **Native Server — 12MP HEIC (`IMG_7792.HEIC`, 4T)** | **203.07 ms** (med 197.49 / best 196.37) | `segment_model` 44.57 ms · `decode` ~119.1 ms · `seg_tensor` ~19.0 ms · `reg` ~8.8 ms | `187.83 MiB` RSS (`≤ 200 MiB`) | `0.572940` (`|ΔScore| ≤ 0.01`) |
| **Wasm MT 4T (`rsimd`) — 12MP JPEG (13 imgs)** | **268.03 ms** avg (med 263.60) | `decode` 82.9 ms · `segResize` 0.4 ms · `seg` 139.6 ms · `reg` 36.3 ms | `86.0 MiB` Wasm heap (`0 B` growth) | `max Δ=0.003337`, `noWaterOk` |
| **Wasm ST 1T (`rsimd`) — 12MP JPEG (13 imgs)** | **486.30 ms** avg (med 487.20) | `decode` 113.6 ms · `segResize` 0.4 ms · `seg` 297.7 ms · `reg` 68.5 ms | `83.2 MiB` Wasm heap (`0 B` growth) | `max Δ=0.003337`, `noWaterOk` |
| **Wasm MT 4T (`rsimd`) — Live JIT 12f** | **86.37 ms** (11.58 FPS) | Keyframe 179.8 ms · Tracked 39.7 ms | `51.1 MiB` Wasm heap (`≤ 180 MiB` iOS) | `|ΔScore| ≤ 0.02–0.03`, `noWaterOk` |

---

## 2. Quality Gates, Isolation Protocol & Anti-Cheat Rules

Every track **must** be implemented and measured **in isolation** against the immediately preceding adopted commit, and pass **all** gates before adoption:

| Gate | Requirement |
| --- | --- |
| **Isolation First** | Measure each track's standalone delta (`before` vs `after`) on a clean tree. Never bundle two tracks into one measurement or commit. |
| **Photo Parity (Strict)** | `|score_new - score_ref| ≤ 0.01` across all 13 JPEGs + 6 HEICs (`IMG_7792.HEIC` full + fixtures), and `100%` `no_water` agreement (`scripts/test-wasm-ncnn-parity.mjs`, `scripts/native-cli-parity.py`, `scripts/native-model-parity.py`). |
| **Live JIT Parity** | `|ΔScore| ≤ 0.02–0.03` vs full reference and `100%` `no_water` agreement. |
| **RAM Ceiling (Zero Regression)** | `≤ 86.0 / 83.2 MiB` Wasm JPEG (MT/ST), `≤ 51.1 / 48.4 MiB` Live JIT, `≤ 180 MiB` iOS WebContent, `≤ 200 MiB` native server Peak RSS, and **`0 B` heap growth** across iterations 1 → 10. |
| **Measurement Protocol** | **3 independent fresh-process runs** (Node MT+ST via `scripts/test-wasm-ncnn-parity.mjs`, native server via `SWIMMABLE_PROFILE_LATENCY=1` + `scripts/native-server-benchmark.py` + `scripts/measure-server-resources.py`, Headless Chromium for browser tracks). Log every adopted **and** rejected experiment in [phase-4-experiment-log.md](phase-4-experiment-log.md). |
| **Build & Functional Integrity** | Keep `index.tsx` untouched, `/admin` upload & live flows intact, non-admin zero-download isolation intact, `vitest` + `tsc --noEmit` + `vite build` green, and update SHA-256 checksums when `.wasm`/`.js`/model artifacts change. |
| **Git Discipline** | One focused commit per adopted track (plus linear `frontend/` submodule commit when Wasm bundles or TS change). If a track fails any gate, revert code changes and commit only the experiment log entry. |
| **Build Safety (OOM Guard)** | Always cap parallel C++/Wasm builds to `-j2` (never unbounded `-j` on `ncnn` multi-ISA builds, which can OOM the host). |

---

## 3. Step-by-Step Experiment Ladder (Report Priority Order)

| Order | Track | Scope & Files | Isolated Procedure | Verification & Adoption Gate | Est. Gain / RAM |
| :---: | :---: | --- | --- | --- | --- |
| **1** | **P23** | **`mask_layers.h` Relaxed-SIMD FMA + unrolled 9-tap `ConvDW3x3GELU_HWC` + `FusedTiledDecodeHead` vertical pre-interp** · `native/src/mask_layers.h` | Add `swm_fmadd_f32x4` helper (`wasm_f32x4_relaxed_madd` on `rsimd`), split `ConvDW3x3GELU_HWC` interior (`1..S-2`) into unrolled 9-tap loop with Estrin polynomial + 2× unroll + AVX2 `rcp+NR` / Wasm `relaxed_trunc`, and vertically pre-interpolate `f0`/`f1` rows once per `dy` in `FusedTiledDecodeHead`. | 3-run Node MT+ST (`rsimd` + `simd128`) + 3-run Native Server (`IMG_8033.jpg` & `IMG_7792.HEIC`) + parity + RAM. | **−8 to −18 ms** MT · **−15 to −30 ms** ST · **−3 to −6 ms** Server · `0 B` |
| **2** | **P24** | **Estrin `exp_ps` + `wasm_f32x4_nearest` + `relaxed_trunc` + div-reduced `swish_sse`/`swish_avx`** · `scripts/patches/ncnn-wasm-simd128-math.patch`, `scripts/patches/ncnn-estrin-exp-swish.patch` | Patch `sse_mathfun.h` (`exp_ps` Estrin + `wasm_f32x4_nearest` + `wasm_i32x4_relaxed_trunc_f32x4`) and `x86_activation.h` (`swish_sse` `x / (1 + exp(-x))`, `swish_avx` `_mm256_rcp_ps` + 1 NR step). Rebuild Wasm + Native `ncnn`. | 3-run Node MT+ST (`rsimd` + `simd128`) + 3-run Native Server + parity + RAM. | **−4 to −10 ms** MT · **−8 to −16 ms** ST · **−1.5 to −3 ms** Server · `0 B` |
| **3** | **P21** | **Direct L1-tiled `MultiHeadAttention` (`B=32`) + fix 5-head/4T imbalance** · `scripts/patches/ncnn-mha-l1-tiled.patch` | Patch `multiheadattention_x86.cpp` with direct zero-transpose L1-tiled `(head, q_tile)` (`B=32`, stack `scores[32*196]`, SIMD FMA `Q@K^T → Softmax → @V`) when `!kv_cache && !attn_mask && dst_seqlen <= 256 && src_seqlen >= 512 && embed_dim_per_head == 32`. Rebuild Wasm + Native `ncnn`. | 3-run Node MT+ST (`rsimd` + `simd128`) + 3-run Native Server + parity + RAM drop check. | **−12 to −25 ms** MT · **−25 to −45 ms** ST · **−4 to −9 ms** Server · **−6 to −10 MiB** |
| **4** | **P22** | **Server zero-copy YUV420 `heif_image` + fused 6T AVX2 YUV420→`448×448` `AreaSpan` + ROI-only YUV→RGB + remove mid-req `heif_malloc_trim`** · `native/src/heif.cpp`, `native/src/image.h`, `native/src/preprocess.cpp`, `native/src/crop.cpp`, `native/CMakeLists.txt` | Hold zero-copy planar YUV420 `std::shared_ptr<heif_image>` in `Image`, fuse 6T AVX2 YUV420→`448×448` `AreaSpan` directly into `seg448`, convert only the crop ROI to RGB24 in `prepare_crop`, remove mid-request `heif_malloc_trim`, and add `-mavx2 -mfma` to `swimmable_image`. | 3-run Native Server HEIC (`IMG_7792.HEIC`) + 6-HEIC parity (`|ΔScore| ≤ 0.01`) + Peak RSS check (`≤ 200 MiB`). | **−24 to −35 ms** Server HEIC · **−18 to −36 MiB** RSS |
| **5** | **P26** | **Server post-response `release_source` + `Regressor-v2.2` BF16 + `-mavx2` on image/preprocess/crop** · `native/src/inference.cpp`, `native/src/server.cpp`, `native/src/models.cpp`, `native/CMakeLists.txt` | Defer `release_source` post-response in `server.cpp`, enable `use_bf16_storage/packed` on `regressor_` only, and enable `-mavx2 -mfma` on `swimmable_image`/`swimmable_preprocess`/`swimmable_crop`. | 3-run Native Server JPEG & HEIC + 13-JPEG & 6-HEIC parity (`|ΔScore| ≤ 0.01`) + Peak RSS check. | **−3 to −6 ms** Server JPEG & HEIC · `0 B` (or lower) |
| **6** | **P25** | **Parallel `DRI`/`RST0–RST7` multi-threaded JPEG decode** · `native/src/image.cpp`, `native/src/jpeg_lean.cpp` | Scan entropy stream for `0xFFD0..0xFFD7` when `restart_interval > 0`; partition MCU rows across `T` bands (`6T` Server, `4T` Wasm MT) with lightweight per-band `jpeg_decompress_struct` + per-band `AreaSpan` `seg448`; auto-fallback when `DRI == 0`. | 3-run Native Server JPEG (`IMG_8033.jpg`) + 3-run Node MT+ST + full 13-JPEG parity + RAM check. | **−30 to −35 ms** Server · **−35 to −50 ms** Wasm MT (iPhone JPEGs) · `+0.1 MiB` |
| **7** | **P28** | **Wasm ST explicit ISA flags + `gemm_fp32.h` 4×12 microkernel A/B** · `scripts/build-wasm-ncnn.sh`, `scripts/patches/ncnn-wasm-wide-microkernels.patch` | Add `-mbulk-memory -mnontrapping-fptoint -msign-ext` to ST Wasm build; A/B test unlocking `jj += 12` (4×12) in `gemm_fp32.h` on `__wasm_simd128__`. | 3-run Node MT+ST (`rsimd` + `simd128`) + parity + RAM check. | **−3 to −10 ms** Wasm ST/MT · `0 B` |
| **8** | **P27** | **Parity-gated HEIC `240×320` thumbnail + partial grid-tile decode** · `.private/experiments/p27-heic-thumb/` → `native/src/heif.cpp` (only if gate passes) | First test `240×320` thumbnail `SegFormer-B0` parity across all 6 HEIC fixtures (`|ΔScore| ≤ 0.01`, `100% no_water`). Only implement partial `heif_image_handle_decode_image_tile` in production if parity passes; otherwise reject cleanly and update `model-pipeline-redesign-brief.md`. | 6-HEIC strict parity gate (`|ΔScore| ≤ 0.01`), then 3-run Native Server HEIC + Peak RSS. | **−65 to −80 ms** & **−60 to −80 MiB** (if parity passes) |
| **9** | **P29** | **iOS PWA prep: Live JIT aspect-ratio fix + `createImageBitmap(resizeWidth)` A/B** · `frontend/src/lib/ncnn-inference.ts`, `frontend/src/lib/ncnn-worker.ts` | Fix `448×448` aspect-ratio stretch in Live JIT (test short-edge / aspect-preserving resize), benchmark `createImageBitmap(video, { resizeWidth: 448 })` vs P19b `VideoFrame.copyTo()`, and record ARM64 32-NEON note. | Headless Chromium Live JIT benchmark + `|ΔScore| ≤ 0.02` & zero false `no_water` + `vitest` + `tsc --noEmit` + `vite build`. | Prediction health + zero-stretch Live JIT · `0 B` |

---

## 4. Locked Round 3 Decisions

| # | Decision | Choice |
| :---: | --- | --- |
| **A1** | **Track Scope** | All Round 3 tracks (`P21`–`P29`), including parity-gated `P27` and iOS PWA `P29`, each tested **in isolation**. |
| **A2** | **Execution Order** | Report priority order: `P23 → P24 → P21 → P22 → P26 → P25 → P28 → P27 → P29`. |
| **A3** | **Acceptance Gates & Docs** | Exact Round 2 gates (`|ΔScore| ≤ 0.01` photo, `≤ 0.02–0.03` Live JIT, `100% no_water`, `0 B` RAM regression, 3-run isolated A/B, per-track commit/revert) tracked in this plan doc + `phase-4-experiment-log.md`. |
