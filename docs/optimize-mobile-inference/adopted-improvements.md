# Adopted mobile inference improvements

Dates are Git commit dates. Hashes identify commits in the parent repository unless marked frontend. The series tracks 4-thread Wasm JPEG upload latency and linear heap. Live, HEIC, and cold-start gains are included where JPEG measurements do not capture the change. Heap figures are Wasm linear memory in MiB. Arrows show measured before/after values.

## One cumulative JPEG timeline

The indices start at 100 and compound the available JPEG A/B ratios. Each new value is the preceding unrounded index multiplied by the measured after/before ratio. An em dash means no comparable isolated JPEG pair was used, so the index carries forward. These are estimates of the cumulative effect of recorded changes. Early tests varied in fixture count and statistic, and the latest latency measurements use Relaxed SIMD. The indices should be read alongside the measured checkpoints below.

| Date | Experiment / commit | JPEG latency A/B (ms) | Cumulative latency index | JPEG heap A/B (MiB) | Cumulative heap index | Other measured gains and context |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 2026-12-11 | Pre-Phase 3 baseline `50471dd` | — | 100.00 | — | 100.00 | Original Wasm worker and FP32 models. Same-suite rerun: 674.9 ms and 396.6 MiB. |
| 2026-12-11 | Phase 3 DataReader `c737038` | — | 100.00 | 396.6 → 316.4 (-20.2%) | 79.78 | RAM · JPEG 396.6 → 316.4 MiB, live 330.5 → 282.4 MiB. |
| 2026-12-11 | Phase 3 FP16 `c737038` | — | 100.00 | — | 79.78 | RAM · ready 92.2 → 76.8 MiB, live 282.4 → 281.8 MiB. Model payload 30.8 → 14.9 MB. |
| 2026-12-11 | Phase 3 dlmalloc `c737038` | — | 100.00 | 324.6 → 225.4 (-30.6%) | 55.40 | RAM · JPEG 324.6 → 225.4 MiB, live 281.8 → 202.4 MiB. |
| 2026-12-11 | Phase 3 heap tuning `c737038` | — | 100.00 | 225.4 → 200.9 (-10.9%) | 49.38 | RAM · JPEG 225.4 → 200.9 MiB, live 202.4 → 184.4 MiB. Fox 2C later tightened stack and growth further. |
| 2026-12-11 | Phase 3 decode decomposition `c737038` | 648 → 611 (-5.7%) | 94.29 | 200.9 → 151.6 (-24.5%) | 37.26 | RAM + speed · JPEG 200.9 → 151.6 MiB and 648 → 611 ms. The Fox experiments further fused this head. |
| 2026-12-11 | Phase 3 input reuse / direct RGBA `c737038`, `1cb4681` | — | 94.29 | — | 37.26 | RAM · removes per-frame input allocations and bounds camera canvas size. No isolated numeric gain logged. Current JIT uses a 448 px capture path. |
| 2026-12-11 | Fox 1 `155c9a7` | 602 → 564 (-6.3%) | 88.34 | 151.6 → 137.8 (-9.1%) | 33.87 | RAM + speed · full HEIC 181.6 → 163.2 MiB and 590 → 565 ms. RAM + speed · JPEG 151.6 → 137.8 MiB and 602 → 564 ms. |
| 2026-12-11 | Fox 3G `155c9a7` | — | 88.34 | 137.8 → 128.6 (-6.7%) | 31.61 | RAM · JPEG 137.8 → 128.6 MiB. Live 344 → 316 ms. |
| 2026-12-11 | Fox 2A `ac4ce37` | — | 88.34 | 128.6 → 104.3 (-18.9%) | 25.63 | RAM · JPEG 128.6 → 104.3 MiB. |
| 2026-12-11 | Fox 2C `ac4ce37` | — | 88.34 | 104.3 → 101.1 (-3.1%) | 24.85 | RAM · JPEG 104.3 → 101.1 MiB. |
| 2026-12-11 | Fox 3A `2e46307` | — | 88.34 | 101.1 → 95.2 (-5.8%) | 23.40 | RAM · JPEG 101.1 → 95.2 MiB. The standalone head was subsequently fused into Fox 5A. |
| 2026-12-11 | Fox 5A `5721564` | 573 → 565 (-1.4%) | 87.10 | 91.9 → 88.8 (-3.4%) | 22.61 | RAM + speed · JPEG 91.9 → 88.8 MiB and 573 → 565 ms. |
| 2026-12-11 | Fox 5D `5721564` | — | 87.10 | — | 22.61 | Cold-start speed · ST compile 10 → 7 ms. MT Wasm binary 4.1 → 2.6 MB. No quantified runtime RAM delta. |
| 2026-12-11 | Fox 6 `af17476` | — | 87.10 | 95.4 → 88.2 (-7.5%) | 20.90 | RAM + speed · JPEG 95.4 → 88.2 MiB, live 327 → 313.8 ms. |
| 2026-12-17 | 4.1b `e2800b9` | 576.3 → 530 (-8.0%) | 80.11 | — | 20.90 | Speed · JPEG 576.3 → 530.0 ms. |
| 2026-12-17 | 4.2 `e2800b9` | 530 → 511 (-3.6%) | 77.24 | — | 20.90 | Speed · JPEG 530.0 → 511.0 ms. |
| 2026-12-17 | 4.3 `e2800b9` | 511 → 466 (-8.8%) | 70.43 | — | 20.90 | Speed · JPEG 511.0 → 466.0 ms. |
| 2026-12-17 | 4.4 `e2800b9` | 466 → 420.1 (-9.8%) | 63.50 | — | 20.90 | Speed · JPEG 466.0 → 420.1 ms. |
| 2026-12-17 | 4.6 `fde1423` | — | 63.50 | — | 20.90 | RAM + speed · live heap −2.0 MiB to 51.31 MiB. New 1:2 cadence measured 135.2 ms per frame. |
| 2026-12-17 | 4.13 `b9f41ac` | 423.4 → 417.2 (-1.5%) | 62.57 | 88.2 → 87.9 (-0.3%) | 20.83 | RAM + speed · JPEG 88.2 → 87.9 MiB and 423.4 → 417.2 ms. |
| 2026-12-17 | 4.14 `493b99d` | — | 62.57 | — | 20.83 | Speed · tracked live frame 66.5 → 61.1 ms, 1:2 live 133.2 → 128.6 ms. No isolated JPEG latency pair in the ledger. |
| 2026-12-17 | 4.15 `6cae523` | 418.6 → 404.1 (-3.5%) | 60.40 | — | 20.83 | Speed · JPEG 418.6 → 404.1 ms. |
| 2026-12-17 | 4.16 `ecf643d` | 404.1 → 381.5 (-5.6%) | 57.02 | — | 20.83 | Speed · JPEG 404.1 → 381.5 ms on the Relaxed SIMD build. |
| 2026-12-17 | 4.17 `e7954c6` | 381.5 → 357.9 (-6.2%) | 53.49 | — | 20.83 | Speed · JPEG 381.5 → 357.9 ms, including decode 132.0 → 105.8 ms. |
| 2026-12-17 | 4.18 `8c83780` | — | 53.49 | — | 20.83 | Speed · headless Chromium live 172.5 → 138.3 ms (5.80 → 7.23 FPS) across the Phase 4B baseline and final builds. Scheduler-only gain is not isolated by that comparison. Final JPEG rerun: 354.7 ms and 88.0 MiB. |
| 2026-12-17 | Round 2 P11 (`32edbfe`) | 313.1 → 311.0 (-0.7%) | 53.13 | 88.0 → 88.0 (0.0%) | 20.83 | Speed · FP32-only `ncnn` 64-bit wide SSE2 microkernels on Wasm32 (`ST 572.9 → 565.4 ms`, HEIC-640 `229.9 → 213.1 ms`, Live `164.0 → 154.2 ms`). |
| 2026-12-17 | Round 2 P12 (`e4c43c6`) | 311.0 → 283.4 (-8.9%) | 48.42 | 88.0 → 88.0 (0.0%) | 20.83 | Speed · Native Wasm SIMD128 `float2bfloat_sse` + `wasm_f32x4_floor` + relaxed `min/max` in `exp_ps`. Live JIT `104.2 → 82.5 ms` (12.12 FPS), ST `565.4 → 487.9 ms`. |
| 2026-12-17 | Round 2 P15a–b & P14a–c (`d6fe4ed`..`c26cf41`) | — | 48.42 | — | 20.83 | Native Server · JPEG `130.3 → 118.95 ms` (`126.1 MiB` RSS); HEIC `269.8 → 194.3 ms` (**-28.0%**) and RSS `205.8 → 187.4 MiB` (**-18.5 MiB**). |
| 2026-12-17 | Round 2 P16 (`d30aa35`) | 283.4 → 266.2 (-6.1%) | 45.48 | 88.0 → 86.0 (-2.3%) | 20.36 | RAM + speed · Wasm MT pipelined 32-row JPEG decode + OpenMP worker AreaSpan resize (`segResize 11.5 → 0.4 ms`, heap **-2.0 MiB**). |
| 2026-12-17 | Round 2 P17a (`265756c`) | 266.2 → 265.6 (-0.2%) | 45.38 | 86.0 → 86.0 (0.0%) | 20.36 | Speed · 64-bit `bit_buf` in `libjpeg-turbo` `jdhuff.h` on `wasm32` (`decode 82.8 → 81.9 ms`). Final full rerun: MT `265.6 ms` (`86.0 MiB`), Live JIT `85.0 ms` (11.76 FPS), ST `487.4 ms` (`83.2 MiB`). |
| 2026-12-17 | Round 2 P19a–b (`04351a9`) | — | 45.38 | — | 20.36 | iOS Safari PWA · Default iOS/iPadOS to `2T` P-core mode (`?wasm_threads=` override) + zero-alloc `VideoFrame.copyTo(sendBytes)` live capture. |
| 2026-12-17 | Round 3 P23 (`c5a502b`) | 268.0 → 261.8 (-2.3%) | 44.34 | 86.0 → 86.0 (0.0%) | 20.36 | Speed · `mask_layers.h` Relaxed-SIMD FMA (`wasm_f32x4_relaxed_madd`), unrolled 9-tap interior `ConvDW3x3GELU_HWC` (Estrin + AVX2 `rcp+NR`), and `FusedTiledDecodeHead` vertical pre-interp (`ST 486.3 → 469.5 ms`, Server JPEG `122.7 → 118.3 ms`). |
| 2026-12-17 | Round 3 P24 (`82513a3`) | 261.8 → 238.3 (-9.0%) | 40.36 | 86.0 → 86.0 (0.0%) | 20.36 | Speed · Estrin `exp_ps`/`exp256_ps`, `wasm_f32x4_nearest`, `relaxed_trunc`, and div-reduced `swish_sse`/`swish_avx` (`ST 469.5 → 408.3 ms` **-13.0%**, Live JIT `82.8 → 68.9 ms` = **14.52 FPS**). |
| 2026-12-17 | Round 3 P21 (`c16b43e`) | 238.3 → 230.2 (-3.4%) | 38.99 | 86.0 → 83.7 (-2.7%) | 19.82 | RAM + speed · Direct in-place L1-tiled `MultiHeadAttention` (`B=16`, zero `qk_cross`/`qkv_cross`) + balanced `(head, q_tile)` OpenMP (`Live JIT 68.9 → 67.8 ms` = **14.76 FPS**, Live JIT heap `51.1 → 48.0 MiB`, Server RSS **-7.3 to -7.9 MiB**). |
| 2026-12-17 | Round 3 P22 (`c1baa9b`) | — | 38.99 | — | 19.82 | Server HEIC speed · Zero-copy YUV420 `heif_image`, fused 6T AVX2 YUV420→`448×448` `AreaSpan`, 6T ROI-only YUV→RGB, removed mid-req `heif_malloc_trim` (`200.7 → 185.0 ms`, best `177.3 ms`, 8-HEIC max `Δ=0.003846`). |
| 2026-12-17 | Round 3 P26 (`3e7e612`) | — | 38.99 | — | 19.82 | Server RAM + speed · Post-response `release_source`, `Regressor-v2.2` BF16, and `-mavx2` on crop/preprocess (`-5.0 MiB` Server RSS: JPEG `113.1 MiB`, HEIC `179.7 MiB`; JPEG clean `114.7 ms`, HEIC `181.9 ms`). |
| 2026-12-17 | Round 3 P25 (`0317f88`) | 230.2 → 213.1 (-7.4%) | 36.09 | 83.7 → 83.7 (0.0%) | 19.82 | Speed · Parallel `DRI`/`RST0–RST7` multi-threaded JPEG decode (`6T` Server, `4T/2T` Wasm MT, auto-fallback on `DRI=0`): Wasm MT 13-JPEG `213.1–217.0 ms` (`decode 83.2 → 66.2 ms`, ~−35 ms on iPhone JPEGs); Server iPhone `DRI=252` **`91.7 ms`** total (`decode 29.1 ms`). |
| 2026-12-17 | Round 3 P29 (`4a67878`) | — | 36.09 | — | 19.82 | iOS Safari PWA · Aspect-preserving Live JIT (`448 px` short-edge, `796 px` long-edge cap) eliminating `448×448` stretch while retaining zero-alloc `VideoFrame.copyTo` (`19/19` vitest + `tsc` + `vite build` green). |
| 2026-12-17 | Round 4 P30 (`a3789a5`) | — | 36.09 | — | 19.82 | Server HEIC speed + RAM · `ignore_transformations=1` + on-the-fly `irot` mapping + AVX2 `crop_yuv_roi_to_rgb` + deferred `heif_release_decoder`: Server HEIC `189.1 → 136.2 ms` (`med 132.9 ms`, **−52.9 ms / −28%**), Peak RSS `178.6 → 163.5 MiB` (**−15.1 MiB**), 7-HEIC max `Δ=0.003159`. |
| 2026-12-17 | Round 4 P36 (`9d4860d`) | 214.0 → 211.4 (-1.2%) | 35.65 | 83.7 → 83.7 (0.0%) | 19.82 | Speed · `crop_selector.cpp` 1D `lower_col` + precomputed `scale_tab` + bucket interval pruning (`crop_select 1.72 → 0.13 ms`, **13× faster**, Server JPEG `119.7 → 113.5 ms`, HEIC `136.2 → 127.2 ms`, bit-exact). |
| 2026-12-17 | Round 4 P33 (`f084b50`) | 211.4 → 207.3 (-1.9%) | 34.96 | 83.7 → 83.7 (0.0%) | 19.82 | Speed · L1-packed `Q_tile` (`2 KB`) + contiguous `K` stride + `k+=4` blocking in `MultiHeadAttention_x86` (Wasm MT `−4.1 ms`, ST `393.7 → 388.3 ms`, Server JPEG `113.5 → 110.1 ms`, bit-exact). |
| 2026-12-17 | Round 4 P31 (`b6d989e`) | 207.3 → 196.2 (-5.4%) | 33.09 | 83.7 → 83.5 (-0.2%) | 19.77 | Speed + RAM · Strip-tiled fused `MixFFN_HWC` (`137 → 113` layers, 8 blocks): Wasm MT **196.2 ms** (first sub-200ms!, `seg 106.0 → 95.1 ms`), ST `388.3 → 366.4 ms` (**−21.9 ms**), **`segBlobPeakMiB 16.0 → 8.4 MiB`**, Live JIT heap `48.0 → 44.0 MiB`, HEIC Wasm heap `94.4 → 88.0 MiB`, Server `seg 40.6 → 37.2 ms`, bit-exact. |
| 2026-12-17 | Round 4 P34 (`efc2739`) | — | 33.09 | — | 19.77 | Server RAM + speed · Weight-only FP16 + `F16C` (`_mm256_cvtph_ps`) inside `MixFFN_HWC` on x86 Server: **−3.2 to −3.7 MiB** RSS (`111.8 MiB` JPEG, `160.2 MiB` HEIC), JPEG med `106.1 ms`, DRI JPEG `85.7 ms` (best `82.9 ms`), bit-exact. (Wasm kept FP32 after software BF16 regressed latency.) |
| 2026-12-17 | Round 4 P38 (`328a599`) | 196.2 → 195.9 (-0.2%) | 33.04 | 83.5 → 83.5 (0.0%) | 19.77 | iOS Safari PWA · Dynamic `PTHREAD_POOL_SIZE` (`2T` iOS / `4T` desktop) + zero-halo atomic tile work-stealing in `FusedTiledDecodeHead` & `MixFFN_HWC`: saves 2 idle iOS workers (`~4–8 MiB` WebContent RAM), Live JIT **`61.6 ms` (16.23 FPS)**, Server JPEG **`107.4 ms`**, `19/19` vitest + `tsc` + `vite build` green. |

### Recovered end-to-end comparison

I extracted the original frontend worker from `0f963e5` (parent `50471dd`) and paired it with the original FP32 models in `pinned-001`. I then ran the current Relaxed SIMD build with the final FP16 models, whose hashes match the Phase 4B results. Both runs used the same Node harness, all 13 JPEG fixtures, four Wasm threads, and `--no-heic`. Each endpoint was run once. Both passed score parity, no-water classification, and the heap-stability checks.

| Metric | Original rerun | Current rerun | Change |
| --- | ---: | ---: | ---: |
| Mean JPEG-13 latency | 674.9 ms | 354.7 ms | −47.4% |
| Wasm heap after the first 12 MP sample | 396.6 MiB | 88.0 MiB | −77.8% |

These endpoint measurements capture the combined effect of all changes, including gains that the historical logs could not isolate by experiment. The historical Phase 4B JPEG-13 checkpoint was **423.4 → 357.9 ms** (−15.5%).

## Gaps to settle before graphing

- **Early JPEG RAM:** DataReader ends at 316.4 MiB, while dlmalloc starts at 324.6 MiB. FP16 has a matched live/ready RAM measurement, but its JPEG delta cannot be isolated from these records. Phase 3 decomposition ends at 611 ms, while Fox 1 starts at 602 ms.
- **Fox JPEG RAM:** Fox 3A ends at 95.2 MiB, Fox 5A reports 91.9 → 88.8 MiB, and Fox 6 reports 95.4 → 88.2 MiB. The logs do not establish a common run or aggregation for these figures.
- **Phase 4 JPEG speed:** 420.1 ms in the experiment run, 425.8 ms in Phase 4 final results, and 423.4 ms in the Phase 4B baseline are separate observations. The 417.2 → 418.6 ms gap across 4.14 also lacks an isolated JPEG A/B. The documented Phase 4B overall comparison is 423.4 → 357.9 ms.
- **Original iPhone baseline:** The December 11 iPhone 13 Pro PWA measured about 812 ms median live capture and 330.5 MiB MT Wasm heap. Its timing includes camera and diagnostics overhead. The later Node JPEG timings and headless Chromium live timings need their own baselines.

Sources: [Original iPhone trial](../migration-plan/pwa-ncnn-test-results.md), [Phase 3 ledger](phase-3-research-log.md), [Fox ledger](fox-experiment-log.md), [Phase 4 baseline](phase-4-baseline.md), [Phase 4 ledger](phase-4-experiment-log.md), [Phase 4 results](phase-4-results.md).
