# Independent Audit Report — `ncnn` Wasm Worker (Phase 3 & Phase 4 Claims)

**Date:** 2026-12-17  
**Host & Environment:** Intel Core i7-8750H (6C/12T @ 2.20 GHz), Node `v24.19.0`, Headless Chromium (Playwright), real `frontend/src/lib/ncnn-worker.ts`, `frontend/public/assets/ncnn-worker-{mt,st}.{js,wasm}`, and `.private/native-conversion/pinned-002-fp16/`.

## Review Checklist (Action Items)

| Item to Review | Why It Needs Attention |
| --- | --- |
| **Live JIT `448×448` aspect-ratio stretch** | Stretching 4:3/16:9 camera frames to a 1:1 square in `frontend/src/lib/ncnn-inference.ts` (`L958`) caused score drift (`Δ=0.0366` on `IMG_7792`, `Δ=0.180` on `hf-IMG_8069`) and a `no_water` false positive in Chromium; easily fixed in TS (~10 lines, no Wasm rebuild) by preserving aspect ratio at 448 px short edge or center-cropping. |
| **Synthetic `720×1280` `no_water` benchmark** | The `236 ms` headline number skips regression (`no_water` early exit); real 720p water frames actually take **324 ms** (+37% slower). |
| **Browser Live JIT FPS vs. Node FPS** | Real browser throughput is **4.5–5.4 FPS** (due to canvas grab, 10 FPS timer cap, and 30 FPS video sync), not the Node-only **7.4 FPS**. |
| **On-device iPhone Safari RAM check** | Wasm heap is verified at `48–88 MiB`, but total Linux Chromium RSS is `208–277 MiB`, so iOS Safari Web Inspector is still needed to confirm the `≤ 180 MiB` target. |

> **Overall Verdict:** **No cheating in the worker or Wasm code.** The Wasm linear heap numbers (`48.4–97.8 MiB`, `0 B` growth), `predictJpeg` parity (`max Δ = 0.003513`, `100% no_water`), and tracked-frame speedups (`65.8 / 111.7 ms`) are **genuinely reproduced**. However, **4 fairness caveats** were uncovered when auditing real-world conditions (real water at `720×1280`, browser end-to-end overhead, Live JIT `448×448` aspect-ratio distortion / `no-water` false positive, and Wasm heap vs. OS RSS).

---

## 1. Integrity & Anti-Cheat Audit

| Check | Result | Evidence |
| --- | --- | --- |
| **Wasm & Model SHA-256 Checksums** | **PASS (100% match)** | All 4 Wasm artifacts (`ncnn-worker-{mt,st}.{js,wasm}`) and all 4 `pinned-002-fp16` model files match the SHA-256 hashes in [phase-4-results.md](phase-4-results.md), [phase-3-results.md](phase-3-results.md), and `backend/api.py` (`L192-L195`). |
| **Source Code Review** | **PASS (Clean)** | Audited `native/wasm/wasm_api.cpp`, `native/src/models.cpp`, `frontend/src/lib/ncnn-worker.ts`, and `frontend/src/lib/ncnn-inference.ts`. No fixture caching, hardcoded outputs, or skipped layers (except documented `flags&4` cached-mask reuse in Live JIT tracked frames and `bf16` regressor storage). |
| **Unseen / Perturbed Input Sanity** | **PASS** | In Chromium: horizontally flipped `hf-IMG_8069.jpg` produced a distinct water score (`0.3270` vs `0.2927`); pure random noise returned `no_water: true`. |
| **COOP/COEP & SIMD Enforcement** | **PASS** | Chromium MT ran with `crossOriginIsolated = true`, `simd_enabled = true`, `num_threads = 4`; ST ran with `crossOriginIsolated = false`, `simd_enabled = true`, `num_threads = 1`. |

---

## 2. Claimed vs. Independent Node Wasm Audit (3 Fresh-Process Runs Each)

| Workload | Metric | Claimed (Phase 3/4) | Audited MT (4T) | Audited ST (1T) | Verdict |
| --- | --- | --- | ---: | ---: | --- |
| **Ready State** | Wasm Heap (`malloc`) | `46.0 (26.5)` / `42.0 (23.8)` MiB | **46.00 (26.53) MiB** | **42.00 (23.77) MiB** | **Exact match** |
| **Live `720×1280` (Doc's synthetic `no_water`)** | Wall Latency / Heap | `236.4` / `417.0 ms` · `53.31` / `50.44 MiB` | **236.56 ms** (`237.58` JS) · **53.31 MiB** | **417.03 ms** (`418.64` JS) · **50.44 MiB** | **Exact match** *(see Caveat #1)* |
| **Live `720×1280` (REAL water photo)** | Wall Latency / Heap | *(Not reported in Phase 4)* | **323.84 ms** (`3.09 FPS`) · **53.31 MiB** | **552.21 ms** (`1.81 FPS`) · **50.44 MiB** | **+37% slower** than `no_water` synth |
| **HEIC 640px (`IMG_7792`)** | Wall Latency / Heap / Δ | `284.3` / `524.2 ms` *(8-img avg)* · `53.31` / `50.44 MiB` | **343.11 ms** · **53.31 MiB** · `Δ=0.0090` | **576.78 ms** · **50.44 MiB** · `Δ=0.0090` | **Heap exact**; `IMG_7792` is slowest of 8 HEICs + cold start |
| **HEIC Full 12MP (`IMG_7792`)** | Wall Latency / Heap / Δ | `290.3` / `542.2 ms` *(8-img avg)* · `97.81` / `94.94 MiB` | **387.55 ms** (`399.2` JS) · **97.81 MiB** · `Δ=0.0014` | **607.84 ms** (`618.7` JS) · **94.94 MiB** · `Δ=0.0014` | **Heap & parity exact**; cold 3-iter avg higher than 8-img warm avg |
| **JPEG 12MP (13 fixtures)** | Wall Latency / Heap / Δ | `425.8` / `681.2 ms` · `88.19` / `85.31 MiB` · `Δ=0.003513` | **450.33 ms** *(warm med `418.8`)* · **88.19 MiB** · **`Δ=0.003513`** | **695.54 ms** *(warm med `676.6`)* · **85.31 MiB** · **`Δ=0.003513`** | **Verified** (`100% no_water`, `0 B` growth) |
| **Live JIT `448×448` (1:2 cadence, `IMG_7792`)** | Keyframe / Tracked / 1:2 | `273.9 / 65.8 / 135.1 ms` MT · `507.9 / 112.2 / 244.1 ms` ST · `51.31 / 48.44 MiB` | **331.5 / 65.8 / 154.4 ms** (`6.45 FPS`) · **51.31 MiB** | **559.0 / 111.7 / 260.8 ms** (`3.82 FPS`) · **48.44 MiB** | **Tracked & heap exact**; keyframe includes cold iter 0; `Δ=0.0366` |

---

## 3. Real Headless Chromium Web Worker Audit (`ncnn-worker.ts`, 3 Fresh Launches Each)

| Workload | Metric | Chromium MT (4T, COOP/COEP) | Chromium ST (1T, No COOP/COEP) |
| --- | --- | ---: | ---: |
| **Init (`pinned-002-fp16`)** | Compile / Init / Ready Wasm Heap | `61.9 ms` / `90.3 ms` / **46.00 MiB** | `39.9 ms` / `71.5 ms` / **42.00 MiB** |
| **JPEG 12MP (5 real fixtures)** | Avg E2E (Warm Avg / Cold 1st) | **512.7 ms** (`436.0 ms` warm / `840.3 ms` cold) | **730.4 ms** |
| **JPEG 12MP (5 real fixtures)** | Peak Wasm Heap / Growth / Parity | **88.19 MiB** / **`0 B`** / `max Δ=0.002388`, `100% no_water` | **85.31 MiB** / **`0 B`** / `max Δ=0.002388`, `100% no_water` |
| **Live JIT `448×448` (`OffscreenCanvas` + ping-pong)** | Grab / Keyframe / Tracked E2E | `1.7 ms` / **356.1 ms** / **70.1 ms** | `1.8 ms` / **583.0 ms** / **115.1 ms** |
| **Live JIT `448×448` (1:2 cadence)** | Uncapped / 10-FPS-Capped (`minIntervalMs=100`) | **165.4 ms (6.04 FPS)** / **185.4 ms (5.39 FPS)** | **271.0 ms (3.69 FPS)** / **271.0 ms (3.69 FPS)** |
| **Live JIT `448×448`** | Peak Wasm Heap / Growth | **51.31 MiB** / **`0 B`** | **48.44 MiB** / **`0 B`** |
| **OS Memory (Linux Chromium)** | Largest Renderer/Worker RSS (Live JIT / JPEG) | **253.4 MiB** / **276.9 MiB** | **207.9 MiB** / **245.1 MiB** |

---

## 4. Key Fairness Caveats & Bugs Uncovered

- **Caveat #1 — Headline `Live 720×1280` (`236.4 ms MT`) is a `no_water` shortcut.**  
  Both `scripts/test-wasm-ncnn-parity.mjs` (`L154-L161`) and `phase-4-results.md` use a solid-blue synthetic `720×1280` frame that exits after segmentation (`reg_extract_ms = 0`). A real water frame at `720×1280` takes **323.8 ms MT / 552.2 ms ST** (+37% slower).
- **Caveat #2 — Live JIT `448×448` squashes aspect ratio and caused a `no_water` false positive in Chromium.**  
  In `frontend/src/lib/ncnn-inference.ts` (`L958`), `ctx.drawImage(video, 0, 0, 448, 448)` stretches 4:3/16:9 frames into a 1:1 square before sending RGBA to Wasm, so the regressor crop is also taken from the squashed image. In our Chromium audit, `hf-IMG_8069.jpg` drifted from `0.4727` to `0.2927` (`Δ = 0.180`), and `no-water.jpg` returned `no_water: false` (false positive) on `OffscreenCanvas(448, 448)`, even though `predictJpeg` on the exact same file returned `no_water: true` 100% of the time.
- **Caveat #3 — Real Browser Live JIT FPS is ~4.5–5.4 FPS MT (not 7.40 FPS).**  
  The `135.1 ms / 7.40 FPS` figure is Wasm-only in Node. In real Chromium with `OffscreenCanvas`, Worker `postMessage`, and the `minIntervalMs = 100 ms` (10 FPS) cap in `startNcnnLiveJitLoop`, 1:2 cadence is **185.4 ms (5.39 FPS) MT** (and `219.3 ms / 4.56 FPS` when quantized by 30 FPS `requestVideoFrameCallback`, as also recorded in Track 4.9).
- **Caveat #4 — Wasm Linear Heap (`48–88 MiB`) ≠ Total Browser Process RAM.**  
  Wasm heap reductions (−78% to −84%, `0 B` growth) are 100% real, but Linux Chromium renderer/worker `VmRSS` still sits at **208–277 MiB** (full browser tree ~573–646 MiB). Real iOS Safari WebContent RAM (target `≤ 180 MiB`) still requires on-device Safari Web Inspector verification.
