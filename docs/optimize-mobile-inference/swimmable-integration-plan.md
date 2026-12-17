# `swimmable` Integration Plan: Next-Gen Fast Model Rollout

> [!NOTE]
> **Scope:** Work owned by **this repository (`swimmable`)** once the model training pipeline repo delivers exported FP16 `ncnn` artifacts per [model-pipeline-redesign-brief.md](model-pipeline-redesign-brief.md).  
> **Target:** **15–35 ms (30–65 FPS)** live camera in iOS Safari PWA (Option A) or **35–55 ms (18–28 FPS)** (Option B), **60–125 ms** 12MP JPEG upload, **≤ 25–30 MiB** Wasm heap (`≤ 120–150 MiB` Safari WebContent RAM), and **≤ 10 ms (100+ FPS)** on CPU server.

---

## 1. Projected Impact in `swimmable`

| Workload | Phase 4B Current (`rsimd`) | Option B (Distilled 2-Stage CNN) | Option A (Single Multi-Task CNN) |
| --- | ---: | ---: | ---: |
| **Live Camera (Wasm MT 4T)** | `243 ms` key / `61 ms` track (`7.2 FPS` Chromium) | **35–55 ms (18–28 FPS, full)** | **15–35 ms (30–65 FPS, full)** |
| **Live Camera (Wasm ST 1T)** | `464 ms` key / `104 ms` track (`4.9 FPS` Chromium) | **70–110 ms (9–14 FPS)** | **30–65 ms (15–33 FPS)** |
| **12MP JPEG Upload (Wasm MT 4T)** | `358 ms` (`106` dec + `19` res + `226` model) | **90–125 ms** (`1/2`-DCT decode) | **60–95 ms** (`1/2` or `1/4`-DCT decode) |
| **CPU Server Inference (Native)** | `~50–80 ms` | **8–15 ms (65–125 FPS)** | **3–8 ms (120–300+ FPS)** |
| **Wasm Heap (Live / 12MP JPEG)** | `51–53 MiB` / `88 MiB` | **~25–30 MiB** / **~55 MiB** | **~18–25 MiB** / **~45–50 MiB** |
| **Model Download Payload (FP16)** | `14.4 MB` | **~5–7 MB** | **~2.5–4.5 MB** |

---

## 2. Repository Workstreams (Phases C–E)

### Phase C — Benchmark, Parity & `1/2`-DCT Verification
1. Place exported `.ncnn.param`/`.ncnn.bin` in `.private/native-conversion/pinned-003-fast/` (keeping `pinned-002-fp16` intact until all gates pass).
2. Run **3 independent fresh-process runs** in Node (`st`, `mt`, `st-rsimd`, `mt-rsimd`) and **3 fresh Headless Chromium launches** via `scripts/test-wasm-ncnn-parity.mjs`:
   - Verify `|score_wasm - score_python_ref| ≤ 0.01` across all evaluation fixtures.
   - Verify `100%` `no_water` agreement across **both** full JPEG uploads and browser `OffscreenCanvas` live frames (eliminating the Phase 4 Chromium `no-water` caveat).
   - Verify `0 B` Wasm heap growth across iterations 1 → 10 and zero `malloc` leaks.
3. Re-enable & benchmark `libjpeg-turbo` `scale_num=1, scale_denom=2` (or `1/4` for Option A) in `native/src/jpeg_lean.cpp` on `≥ 1600 px` JPEGs:
   - Confirm `−60 to −80 ms` decode speedup and `−25 to −30 MiB` peak JPEG RAM while holding `|Δscore| ≤ 0.01`.

### Phase D — Native C++, Backend & Frontend Integration

| Area | Option A (Single Multi-Task CNN) | Option B (Distilled 2-Stage CNN) |
| --- | --- | --- |
| **`native/src/` & `native/wasm/wasm_api.cpp`** | Single `ncnn::Net` forward pass (`256`/`320` letterbox); retire `crop_selector`, `Lanczos4`, `Q95` JPEG round-trip, and SegFormer custom layers (`SRConvLN_HWC`, `FusedTiledDecodeHead`, `ConvDW3x3GELU_HWC`); enable `1/2` or `1/4` DCT JPEG decode. | Update segmenter input size (`256`/`320`), remove `Q95` JPEG round-trip, retire SegFormer ViT custom layers, enable `1/2` DCT JPEG decode. |
| **`scripts/build-wasm-ncnn.sh`** | Re-prune unused `ncnn` layers (`MultiHeadAttention`, `LayerNorm`, `Gemm` if unused) for an even smaller `.wasm` binary; keep dual `simd` + `rsimd` builds & `jpeg-wasm-simd128.patch`. | Re-prune unused ViT layers; keep dual `simd` + `rsimd` builds & `jpeg-wasm-simd128.patch`. |
| **`backend/api.py`** | Update `MOBILE_NCNN_MODELS` manifest & SHA-256 checksums (single model entry if Option A, or updated 2-model hashes for Option B); preserve strict admin-only isolation. | Update 2-model manifest & SHA-256 hashes. |
| **`frontend/src/lib/ncnn-worker.ts` & `ncnn-inference.ts`** | Update IndexedDB cache schema & worker init; run **every** live camera frame full (no cached-mask tracking needed at 30+ FPS) with aspect-preserving capture; raise Live JIT FPS cap as appropriate. | Update capture size + aspect-preserving framing; keep lightweight motion-aware loop if needed on ST fallback. |
| **Tests & Build** | Update `vitest` specs, run `tsc --noEmit`, `vite build`, and full Node + Chromium parity suite. | Same. |

### Phase E — On-Device iOS Safari Verification & Audit
1. Deploy to staging/production with COOP/COEP intact and zero non-admin asset downloads.
2. Profile on iPhone (Safari Web Inspector Memory + CPU timelines):
   - 10 repeated 12MP photo uploads + 30 s idle + 60 s background/foreground transition.
   - 60 s continuous Live JIT camera session on real sea/non-water scenes.
   - **Gates:** Total WebContent RAM `≤ 120–150 MiB`, `0` Jetsam crashes/reloads, sustained `≥ 15–30 FPS` live camera, exact score parity vs server.
3. Run an independent anti-cheat audit (SHA-256 verification, unseen/flipped input sanity, OS RSS check) and record final metrics in `docs/optimize-mobile-inference/results.md`.
