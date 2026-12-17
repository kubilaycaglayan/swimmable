# Phase 4B Plan — Further Speed Optimization (Zero-RAM-Regression)

**Goal:** Push `ncnn` Wasm inference, JPEG photo upload, and browser Live JIT throughput significantly faster on both **MT (4T)** and **ST (1T)** **without increasing Wasm heap or process RAM** and while passing every historic parity, stability, and anti-cheat audit gate.

---

## 1. Current Baseline & Audit Reference

From [phase-4-results.md](phase-4-results.md) and [worker-audit-report.md](worker-audit-report.md):

| Workload | MT (4T) Wall | ST (1T) Wall | Wasm Heap MT / ST | Parity / Notes |
| --- | ---: | ---: | ---: | --- |
| **Live `720×1280` (real water photo)** | 323.8 ms (3.09 FPS) | 552.2 ms (1.81 FPS) | 53.31 / 50.44 MiB | Audit fair baseline (full seg + reg) |
| **HEIC Capped 640px (8 imgs)** | 284.3 ms (3.52 FPS) | 524.2 ms (1.91 FPS) | 53.31 / 50.44 MiB | 3-run avg |
| **HEIC Full 12MP (8 imgs)** | 290.3 ms (3.44 FPS) | 542.2 ms (1.84 FPS) | 97.81 / 94.94 MiB | `IMG_7792 Δ = 0.001422` |
| **JPEG 12MP (13 imgs)** | 425.8 ms (2.35 FPS) | 681.2 ms (1.47 FPS) | 88.19 / 85.31 MiB | `max Δ = 0.003513` (`132.5 ms` decode + `60.7 ms` resize) |
| **Live JIT `448×448` (Node 1:2)** | 135.1 ms (7.40 FPS) | 244.1 ms (4.10 FPS) | 51.31 / 48.44 MiB | Keyframe `273.9 ms` / Tracked `65.8 ms` MT |
| **Live JIT `448×448` (Chromium 1:2)** | 185–219 ms (4.56–5.39 FPS) | 271–329 ms (3.04–3.69 FPS) | 51.31 / 48.44 MiB | Includes `OffscreenCanvas` + `rVFC` + `minIntervalMs` |

---

## 2. Quality Gates, Efficiency Rules & Anti-Cheat Protocol

Every experiment **must** be tested **one by one in isolation** and pass ALL gates before adoption:

| Gate | Requirement |
| --- | --- |
| **Photo Parity (Strict)** | `|score_wasm - score_ref| ≤ 0.01` across all 13 JPEGs + `IMG_7792.HEIC` full, and `100%` `no_water` agreement (`scripts/test-wasm-ncnn-parity.mjs`). |
| **Live JIT Parity** | `|Δscore| ≤ 0.02–0.03` vs full reference and `100%` `no_water` agreement (no aspect-ratio distortion false positives). |
| **RAM Ceiling (Zero Regression)** | `≤` Phase 4 Wasm heap on every workload (`46/42` ready, `53.3/50.4` live/HEIC-640, `88.2/85.3` JPEG, `97.8/94.9` HEIC-full, `51.3/48.4` Live JIT) and **`0 B` heap growth** across iterations 1 → 10. |
| **Measurement Protocol** | **3 independent fresh-process runs** (Node ST + MT; Headless Chromium for browser tracks). Record wall ms, FPS, CPU ms, Wasm heap, `malloc` peak, `max ΔScore`, and `no_water` in [phase-4-experiment-log.md](phase-4-experiment-log.md). |
| **No Cheating / Integrity** | Zero fixture caching, zero hardcoded outputs, zero skipped layers on photo path, SHA-256 checksums recorded for all `.wasm`/`.js`/model artifacts, and an **independent audit pass** (unseen/flipped inputs + Chromium E2E + OS RSS) at completion. |
| **Git Discipline** | One focused commit per adopted or reverted/logged track (plus linear commits in `frontend/` submodule when touched), keeping the working tree clean between steps. |
| **Zero Functional Regressions** | Keep `index.tsx` untouched, `/admin` layout & upload flow intact, non-admin zero-download isolation intact, `vitest` + `tsc --noEmit` + `vite build` green. |

---

## 3. Step-by-Step Experiment Ladder

Ordered from **lowest risk / zero model changes** to **higher-impact custom layers & build targets**:

| Track | Experiment | Files / Artifacts Touched | Est. Speedup | RAM Impact |
| --- | --- | --- | --- | --- |
| **4.10** | **Fairness Baseline Lock:** Add real-water `720×1280` fixture to benchmark harness (keep existing synthetic row for continuity) + record fresh 3-run baseline. | `scripts/test-wasm-ncnn-parity.mjs`, `phase-4-experiment-log.md` | Baseline only | 0 B |
| **4.11** | **Bypass `TrackingAllocator` in production:** Use direct `dlmalloc` (`nullptr`) unless diagnostics (`flags & 1`) are requested, eliminating per-alloc mutex + `std::unordered_map` overhead. | `native/wasm/wasm_api.cpp`, `scripts/build-wasm-ncnn.sh` | ~2–8 ms (esp. MT) | Slightly lower |
| **4.12** | **Fused `DecodeLogitDiff + Interp + ArgMax`:** Compute `logit1 - logit0` at `112×112` (1 ch) and fuse bilinear `> 0` directly to `224×224` (or `448×448` if diag), removing 2.4 MiB output blobs. | `native/src/mask_layers.h`, `native/wasm/wasm_api.cpp`, `segformer` param | ~3–6 ms | −2.4 MiB transient |
| **4.13** | **Fused SegFormer SR blocks (`×6`):** Custom HWC SIMD128+OpenMP layer fusing `Permute → Reshape → SR-Conv (8×8s8 / 4×4s4 / 2×2s2) → Reshape → Permute → LayerNorm` in Stages 1–3. | `native/src/mask_layers.h`, `segformer` param/bin | ~15–30 ms | Lower (no im2col/permute) |
| **4.14** | **Fused Regressor `Conv/DW + Swish` (`×48`) & `SE-Block` (`×16`):** Custom/fused layers eliminating 48 separate Swish passes and 80 SE-block intermediate reads/writes. | `native/src/mask_layers.h`, `regressor` param/bin | ~15–30% Reg (~10–35 ms) | 0 B |
| **4.15** | **SIMD128 L1-Tiled `MultiHeadAttention`:** Custom SIMD128 `exp_ps` + `4×4` microkernel for Stage 1–2 (`attention_77..80`), replacing Fox 4's slow scalar `std::exp`. | `native/src/mask_layers.h`, `segformer` param | ~15–25 ms | Saves 9.4 MiB ws |
| **4.16** | **Wasm Relaxed SIMD (`-mrelaxed-simd` FMA):** Optional `ncnn-worker-{mt,st}-rsimd.{js,wasm}` build with runtime feature detection and automatic fallback to standard SIMD128. | `scripts/build-wasm-ncnn.sh`, `frontend/src/lib/ncnn-worker.ts` | ~10–25% all models | 0 B |
| **4.17** | **SIMD128 `libjpeg-turbo` IDCT/YCbCr + Streaming `resize_area_u8`:** Vectorize scalar JPEG decode hot loops + accumulate `448×448` area-resize inside the 32-row decode tile loop. | `native/src/jpeg_lean.cpp`, `native/src/resize_lean.cpp`, `scripts/build-wasm-ncnn.sh` | ~50–90 ms on 12MP JPEG | 0 B |
| **4.18** | **Browser Live JIT Scheduler + A/B Aspect-Ratio Experiment:** Keeping frontend untouched through 4.10–4.17, benchmark single-sync `rVFC` + adaptive 1:2→1:4 cadence on static scenes (`meanDiff < 3`), and A/B test **(a) center-crop `448×448`**, **(b) aspect-preserving `448 px` short-edge**, and **(c) untouched baseline** in 3-run Headless Chromium (with fresh Chromium baselines). | `frontend/src/lib/ncnn-inference.ts` | ~4.5 → 7–10 FPS browser | 0 B (or +0.3 MiB for b) |
| **4.19** | **Final Verification & Independent Audit:** Re-run full parity suite, 3-run Node + Chromium benchmarks, update `phase-4-results.md` checksums, and re-run independent anti-cheat audit (`worker-audit-report.md`). | `docs/optimize-mobile-inference/*` | Verification | Verified |

---

## 4. Locked Phase 4B Decisions

| # | Decision | Choice |
| --- | --- | --- |
| **A1** | **Wasm Relaxed SIMD (`-mrelaxed-simd`)** | Ship dual binaries (`rsimd` + standard SIMD128 fallback) with runtime feature detection so older iOS Safari (< 18.4) falls back cleanly. |
| **A2** | **Model Graph Fusions** | Allowed: regenerate pinned `.ncnn.param`/`.ncnn.bin` and update SHA-256 manifest in `backend/api.py` when a fusion passes all parity/RAM/speed gates. |
| **A3** | **Vendored Library Patches** | Allowed: small reproducible patch files applied inside `scripts/build-wasm-ncnn.sh` (e.g., `libjpeg-turbo` SIMD128). |
| **A4** | **Audit Fairness & Live JIT Aspect Ratio** | Include real-water `720×1280` in the Track 4.10 baseline; keep frontend untouched through Tracks 4.10–4.17 for apples-to-apples Wasm benchmarks; A/B test center-crop (a) vs 448px short-edge (b) vs baseline at Track 4.18 with fresh Chromium baselines. |
