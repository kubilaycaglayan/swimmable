# Phase 4 Round 4 Plan — Post-P21..P29 Latency Reduction (Isolated A/B, Zero-RAM-Regression)

**Goal:** Execute and measure every Round 4 latency optimization (`P30`–`P38`) from [2026-12-17-latency-research-round4-report.md](2026-12-17-latency-research-round4-report.md) **one track at a time in isolation** on both the **Wasm / iOS Safari PWA** (`MT 4T` + `ST 1T`, `rsimd` + standard `simd128`) and the **Native CPU Server** (`swimmable-server`, `i7-8750H`, 4T, `MALLOC_ARENA_MAX=1`), preserving **zero RAM regression** and **strict prediction parity**.

---

## 0. Live Track Status Ledger (Adopted / Rejected)

| Track | Description | Target | Status | Measured Latency Delta | RAM / Heap Delta | Parity | Commit |
| :---: | --- | --- | :---: | --- | --- | --- | --- |
| **Base** | Fresh Round 4 locked baseline (`74785a7`) | Wasm + Server | `Locked` | Wasm MT `214.0 ms` (med `226.8 ms`) / ST `394.2 ms` / LiveJIT `66.3 ms` (15.08 FPS); Server non-DRI JPEG `119.7 ms` (med `114.0 ms`) / DRI JPEG `91.1 ms` / HEIC `189.1 ms` (med `188.3 ms`) | Wasm `83.7 / 80.9 MiB` (JIT `48.0 MiB`); Server `113.0 / 113.4 / 178.6 MiB` | `max Δ=0.003451`, `noWaterOk` | `74785a7` |
| **P30** | Server HEIC `ignore_transformations=1` + on-the-fly `irot` mapping + AVX2 `crop_yuv_roi_to_rgb` + deferred `heif_release_decoder` | CPU Server (HEIC) | `Adopted` | Server HEIC `189.1 → 136.2 ms` avg (`188.3 → 132.9 ms` med, **−52.9 to −55.5 ms / −28%**, `heif_decode_pixels 91.3→41.7 ms`) | **`−15.1 MiB` RSS** (`178.6 → 163.5 MiB`) | `7-HEIC max Δ=0.003159` (`IMG_7792 Δ=0.000727`) | `a3789a5` |
| **P32** | Fix `ncnn` Wasm `get_cpu_level2_cachesize()` (`64 KB → 256 KB` / `512 KB` A/B) | Wasm MT/ST (All) | `Rejected (No Gain)` | Wasm MT `214.0 → 215.2 ms` (`+1.2 ms`, live `110.0 → 113.5 ms`), ST `394.2 → 395.1 ms` (`+0.9 ms`, live `235.2 → 239.8 ms`) | `−0.3 MiB` (`83.4/80.7 MiB`) | bit-exact (`0.003451`) | `e157cd7` |
| **P36** | `crop_selector.cpp` redundant `lt` removal + precompute + early pruning | Wasm + Server | `Adopted` | Wasm MT `214.0 → 211.4 ms` (**−2.6 ms**, `crop+RT −2.3 ms`), ST `394.2 → 393.7 ms` (`crop+RT −2.6 ms`); Server `crop_select 1.72→0.13 ms` (JPEG `119.7→113.5 ms`, HEIC `136.2→127.2 ms`) | `0 B` (`83.7/80.9 MiB`, `113.0/163.5 MiB`) | bit-exact (`0.003451`) | `9d4860d` |
| **P33** | L1-packed contiguous `Q_tile` (`2 KB`) + wider blocking in P21 `MultiHeadAttention_x86` | Wasm + Server (Seg) | `Adopted` | Wasm MT `211.4 → 207.3 ms` (**−4.1 ms**, `seg 109.9→106.0 ms`), ST `393.7 → 388.3 ms` (**−5.4 ms**, `seg 230.1→223.5 ms`); Server JPEG `113.5 → 110.1 ms` (**−3.4 ms**) | `0 B` (`83.7/80.9 MiB`, `113.3 MiB`) | bit-exact (`0.003451`) | `f084b50` |
| **P31** | Strip-tiled fused `MixFFN_HWC` (`Gemm_up + ConvDW3x3GELU + Gemm_down + ResidualAdd`) | Wasm + Server (Seg) | `Adopted` | Wasm MT `207.3 → 196.2 ms` (**−11.1 ms**, first sub-200ms!, `seg 106.0→95.1 ms`), ST `388.3 → 366.4 ms` (**−21.9 ms**, `seg 223.5→203.0 ms`, LiveJIT `124.1→115.4 ms`); Server `seg 40.6→37.2 ms`, DRI JPEG `91.1→86.3 ms`, HEIC `127.2→125.5 ms` (med `122.9 ms`) | **`segBlobPeakMiB 16→8.4 MiB`**, LiveJIT `48→44 MiB`, HEIC Wasm `94.4→88.0 MiB` (`+1.7 MiB` Server FP32 vec, addressed by P34) | bit-exact (`0.003451`) | `b6d989e` |
| **P34** | Weight-only FP16/BF16 storage (`F16C` / Wasm shift) inside `MixFFN_HWC` / `Gemm` | Wasm + Server (Seg) | `Adopted (Server F16C only)` | Server: JPEG med `108.1→106.1 ms`, DRI `86.3→85.7 ms` (best `82.9 ms`); Wasm software BF16 rejected (`+16 ms` MT / `+34 ms` ST, `Δ=0.0084`, kept FP32) | **`−3.2 to −3.7 MiB` Server RSS** (`115.0→111.8 MiB` JPEG, `163.9→160.2 MiB` HEIC) | Native bit-exact (`0.334250`, `0.574466`) | `efc2739` |
| **P37** | Strip-tiled `conv_85 + convdw_151` fusion in Regressor-v2.2 | Wasm + Server (Reg) | `Rejected (No Gain)` | Wasm MT `reg 26.4→25.8 ms` (`−0.6 ms`), ST `43.8→44.2 ms` (`+0.4 ms`); Server `regress_model 9.0→9.96 ms` (`+0.96 ms` due to BF16→FP32 cast vs ncnn BF16 AVX2) | `−4.5 MiB` Server RSS (`111.8→107.3 MiB`), `0 B` Wasm | `max Δ=0.003451` | `c0eb8ee` |
| **P35** | Server `libjpeg-turbo 3.1.0` upgrade + `HUFF_LOOKAHEAD=10` A/B on non-DRI JPEGs | Server + Wasm (JPEG) | `Rejected (Neutral / No NASM)` | Wasm `HUFF_LOOKAHEAD=10`: ST decode `113.4→113.1 ms` (`−0.3 ms`, noise), MT decode `67.0→67.7 ms` (`+0.7 ms`); Server `3.1.0` AVX2 SIMD build blocked on missing host `nasm`/`yasm` | `0 B` | bit-exact (`0.003451`) | `ff20eac` |
| **P38** | iOS Safari dynamic `PTHREAD_POOL_SIZE` (`2T` iOS / `4T` desktop) + atomic tile work-stealing | iOS Safari PWA | `Adopted` | Dynamic `pthreadPoolSize` (`2T` on iOS vs `4T` desktop) + zero-halo atomic work-stealing in `FusedTiledDecodeHead` & `MixFFN_HWC`; Wasm MT `195.9 ms` (`LiveJIT 61.6 ms` = **16.23 FPS**), ST `366.2 ms`, Server JPEG `107.4 ms`; `19/19` vitest + `tsc` + `vite build` green | Avoids 2 idle iOS workers + 2×256 KB stacks (`~4–8 MiB` iOS WebContent RAM); `0 B` heap regression | bit-exact (`0.003451`) | `328a599` |

---

## 1. Locked Starting Baseline (`74785a7`)

Measured from 3 independent fresh-process runs on `74785a7` (uncontended CPU, `MALLOC_ARENA_MAX=1`):

| Target & Workload | Locked Wall (3-run avg) | Key Stage Breakdown | RAM / Heap Ceiling | Parity Reference |
| --- | ---: | --- | ---: | --- |
| **Native Server — 12MP Non-DRI JPEG (`IMG_8033.jpg`, 4T)** | **119.73 ms** (med `114.01` / best `112.46`) | `decode` 51.5 ms · `seg` 40.6 ms · `reg` 9.8 ms · `crop_select` 1.7 ms · `lanczos` 4.2 ms | `113.0 MiB` RSS (`≤ 200 MiB`) | `|ΔScore| ≤ 0.01` |
| **Native Server — 12MP iPhone DRI JPEG (`DRI=252`, 4T)** | **91.10 ms** (med `90.76` / best `89.70`) | `decode` 30.1 ms · `seg` 41.1 ms · `reg` 10.1 ms · `crop_select` 1.8 ms · `lanczos` 4.2 ms | `113.4 MiB` RSS (`≤ 200 MiB`) | `|ΔScore| ≤ 0.01` |
| **Native Server — 12MP HEIC (`IMG_7792.HEIC`, 4T)** | **189.13 ms** (med `188.32` / best `185.03`) | `heif_decode_pixels` 91.3 ms · `heif_yuv_to_seg448` 4.8 ms · `heif_release` 4.3 ms · `seg` 42.1 ms · `crop_select` 2.3 ms · `crop_yuv_roi_to_rgb` 8.0 ms · `reg` 9.6 ms | `178.6 MiB` RSS (`≤ 200 MiB`) | `|ΔScore| ≤ 0.01` |
| **Wasm MT 4T (`rsimd`) — 12MP JPEG (13 imgs)** | **214.0 ms** avg (med `226.8`) | `decode` 68.5 ms · `segResize` 0.4 ms · `seg` 109.0 ms · `reg` 26.3 ms | `83.7 MiB` Wasm heap (`0 B` growth) | `max Δ=0.003451`, `noWaterOk` |
| **Wasm ST 1T (`rsimd`) — 12MP JPEG (13 imgs)** | **394.2 ms** avg (med `390.4`) | `decode` 113.3 ms · `segResize` 0.4 ms · `seg` 228.7 ms · `reg` 43.7 ms | `80.9 MiB` Wasm heap (`0 B` growth) | `max Δ=0.003451`, `noWaterOk` |
| **Wasm MT 4T (`rsimd`) — Live JIT 12f** | **66.3 ms** (`15.08 FPS`) | Keyframe `142.7 ms` · Tracked `28.2 ms` | `48.0 MiB` Wasm heap (`≤ 180 MiB` iOS) | `|ΔScore| ≤ 0.02–0.03`, `noWaterOk` |

---

## 2. Quality Gates, Isolation Protocol & Anti-Cheat Rules

| Gate | Requirement |
| --- | --- |
| **Isolation First** | Measure each track's standalone delta (`before` vs `after`) on a clean tree. Never bundle two tracks into one measurement or commit. |
| **Photo Parity (Strict)** | `|score_new - score_ref| ≤ 0.01` across all 13 JPEGs + 8 HEICs (`IMG_7792.HEIC` + 7 fixtures), and `100%` `no_water` agreement. |
| **Live JIT Parity** | `|ΔScore| ≤ 0.02–0.03` vs full reference and `100%` `no_water` agreement. |
| **RAM Ceiling (Zero Regression)** | `≤ 83.7 / 80.9 MiB` Wasm JPEG (MT/ST), `≤ 48.0 / 45.1 MiB` Live JIT, `≤ 180 MiB` iOS WebContent, `≤ 113.4 / 178.6 MiB` native server Peak RSS (JPEG / HEIC), and **`0 B` heap growth** across iterations 1 → 10. |
| **Measurement Protocol** | **3 independent fresh-process runs** per target. Log every adopted **and** rejected track in [phase-4-experiment-log.md](phase-4-experiment-log.md) and update Section 0 above. |
| **Build Safety (OOM Guard)** | Always cap parallel C++/Wasm builds to `-j2` (never unbounded `-j` on `ncnn` multi-ISA builds). |
| **Git Discipline** | One focused commit per adopted track (plus `frontend/` submodule commit when Wasm bundles or TS change). Revert code on rejection and commit only the ledger/log entry. |

---

## 3. Locked Round 4 Decisions

| # | Decision | Choice |
| :---: | --- | --- |
| **A1** | **Track Scope** | All 9 Round 4 tracks (`P30`–`P38`), each tested **in isolation**. |
| **A2** | **Execution Order** | Report priority order: `P30 → P32 → P36 → P33 → P31 → P34 → P37 → P35 → P38`. |
| **A3** | **Acceptance Gates & Docs** | Exact Round 3 gates (`|ΔScore| ≤ 0.01` photo, `0 B` RAM regression, 3-run isolated A/B, per-track commit/revert) tracked in this plan doc + `phase-4-experiment-log.md`. |
