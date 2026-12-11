# iPhone 13 Pro PWA Trial Results — ncnn Wasm (ST & MT)

**Date:** 2026-12-11 (15:54–16:14 UTC)  
**Device:** iPhone 13 Pro (iOS 18.7, installed standalone PWA)  
**Production URL:** `https://swimmable.blaqc.space/admin`  
**Build:** `ncnn` (`71c7b46a`) + `libjpeg-turbo` (`3.1.0`) + lean C++ preprocessing (`resize_lean.cpp`, `jpeg_lean.cpp`) compiled with `emscripten/emsdk:4.0.6` (`-msimd128`, FP32 arithmetic)

---

## 1. Summary by Tested Path

| Path Tested | Runs | Latency (Total) | Stage Breakdown (Median) | Wasm Heap (Iter 1 → Iter N + 30 s Idle) | Score / Parity | Status |
| --- | --- | --- | --- | --- | --- | --- |
| **ncnn ST · Live Camera (720×1280)** | 10 | 1,007–1,435 ms (median ~1,186 ms) | `seg` ~530 ms, `reg` ~57 ms, `dec` ~3 ms | **288.7 MiB → 288.7 MiB** (**0.0 MiB growth**, `grow=1`) | Valid waviness scores (`0.134–0.913`) | **Pass** (0 crashes, 0 reloads) |
| **ncnn MT · Live Camera (720×1280, 4T)** | 8 (7 water + 1 `no_water`) | 724–1,063 ms (median ~812 ms) | `seg` ~294 ms, `reg` ~34 ms, `dec` ~4 ms | **330.5 MiB → 330.5 MiB** (**0.0 MiB growth**, `grow=1`) | Valid waviness scores + clean `no_water=true` path | **Pass** (0 crashes, 0 reloads) |
| **ncnn ST · Saved 12 MP JPEG (4032×3024)** | 1 | 6,947 ms (included ~5.1 s Wasm re-compile after MT→ST switch) | `seg` 669 ms, `reg` 65 ms, `dec` 96 ms | **375.7 MiB** (ready 92.2 MiB) | `0.8982953` | **Pass** (slow cold re-compile) |
| **ncnn MT · Saved 12 MP JPEG (4032×3024, 4T)** | 1 | **1,385 ms** | `seg` 416 ms, `reg` 47 ms, `dec` 122 ms | **330.5 MiB** (ready 110.6 MiB) | **`0.8982953`** (exact 7-digit match to ST) | **Pass** |
| **ORT WASM · Saved JPEG** | 0 (init failed) | — | — | — | — | **Failed** (`RangeError: Out of memory` in `InferenceSession.create`) |
| **PWA Startup → `/admin` (MT)** | — | — | — | — | — | **UX Friction**: needed 1-click **Reload for MT** because PWA opens at `/` without COOP/COEP |
| **60 s Background → Foreground** | 0 | — | — | — | — | **Not yet tested** (trial paused at ORT WASM OOM) |

---

## 2. Local Automated Parity Verification (Pre-Deploy)

| Check | Result |
| --- | --- |
| Linux `resize-parity-test` (`resize_lean.cpp` + `jpeg_lean.cpp` + in-memory `Models` vs OpenCV `preprocess.cpp`) | **0 byte differences** across `INTER_NEAREST_EXACT`, `INTER_LINEAR_EXACT`, `INTER_AREA`, `INTER_LANCZOS4`, 12 MP EXIF JPEG decode, 448/224 masks, crop canvas, Q95 JPEG roundtrip; score `0.581` (`diff=0`) |
| Node.js Wasm ST 10-iteration test (`sample-converted.jpg` + 720×1280 RGBA) | Score `0.580996` (`diff=0.000004` vs Linux), **0 B** heap growth after iter 1, median 1,064 ms (12 MP JPEG) / 789 ms (720×1280 RGBA) |
| Node.js Wasm MT (4T) 10-iteration test (`sample-converted.jpg` + 720×1280 RGBA) | Score `0.580996` (`diff=0.000004` vs Linux), **0 B** heap growth after iter 1, median 799 ms (12 MP JPEG) / 405 ms (720×1280 RGBA) |
| Admin-only gating & COOP/COEP live checks | Unauthenticated `/assets/ncnn-worker-*`, manifest, and `.ncnn.*` all return `401`; `/admin` serves `COOP: same-origin` + `COEP: require-corp`; public `/` has zero `ncnn` refs and no COEP |

---

## 3. Key Takeaways & Follow-Ups

1. **iOS OOM Crash Solved:** Prior `onnxruntime-web` (WebGPU) trials climbed from ~235 MiB → ~539 MiB → >1.0–1.24 GiB on Capture 2 and were killed by iOS. Both `ncnn ST` (288.7 MiB) and `ncnn MT` (330.5 MiB) stayed **completely flat (0.0 MiB growth)** across 18 live captures + two 12 MP JPEGs + 30 s idle periods with zero crashes.
2. **ST vs MT Trade-Off:**
   - **ncnn MT** is ~1.5× faster on live camera (~812 ms vs ~1,186 ms) and 12 MP JPEGs (~1.38 s), and uses less heap on 12 MP JPEGs (330.5 MiB vs 375.7 MiB), but requires COOP/COEP (`crossOriginIsolated`).
   - **ncnn ST** needs no COOP/COEP headers at all, works immediately on client-side SPA navigation, and stays under 289 MiB on live camera (~1.19 s).
3. **Remaining Verification:**
   - Run the 60 s background → foreground lifecycle capture test (Step 6).
   - Decide between **ncnn ST** (zero COOP/COEP complexity) vs **ncnn MT** (serve COOP/COEP globally or navigate to `/admin` with a full page link so no reload button is ever needed).
   - Remove legacy `onnxruntime-web` (`ort-wasm*.wasm`, 28 MB) once `ncnn` is promoted to production.
