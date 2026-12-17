# Mobile Inference Optimization Plan

**Goal:** Move from working on-device prototype (`ncnn` Wasm) to a lean, fast, universal mobile inference pipeline capable of **background JIT live-camera prediction (up to 10 FPS)** without increasing RAM or CPU — ideally **reducing RAM** so any modern phone (not just iPhone 13 Pro) can run it safely.

---

## 1. Current State Assessment

Baseline from iPhone 13 Pro PWA trial ([pwa-ncnn-test-results.md](../migration-plan/pwa-ncnn-test-results.md) & [Safari Web Inspector recording](../migration-plan/swimmable.blaqc.space-recording-ncnn-step3.json)):

| Path | Live Camera Speed | Wasm Heap | Web Inspector Total RAM | Stability | Verdict |
| --- | --- | --- | --- | --- | --- |
| **ncnn MT (4T)** | **724–1,063 ms** (median ~812 ms; `seg` 294 ms, `reg` 34 ms) | **330.5 MiB** (0 B growth) | Peak **466.1 MiB**, idle **428.8 MiB** (`images: 0`, `layers: 0`) | **100% pass** (0 crashes) | **Best overall** (fastest, flat RAM, exact parity) |
| **ncnn ST (1T)** | 1,007–1,435 ms (median ~1,186 ms; `seg` 530 ms, `reg` 57 ms) | **288.7 MiB** (0 B growth) | Included in 466 MiB session | **100% pass** (0 crashes) | **Best universal fallback** (no COOP/COEP needed) |
| **ORT WebGPU** | 320–369 ms warm (22–28 s cold) | 60 MiB | Climbed 235 → 539 → **>1.24 GiB** | **Crash on Capture 2** (iOS Jetsam) | Archive |
| **ORT WASM** | — | — | OOM on init (`RangeError: Out of memory`) | **Failed** | Archive |

### Where the 812 ms & 330 MiB Currently Go
- **Latency (`ncnn MT`):** Model inference is only **328 ms** (`seg` 294 ms + `reg` 34 ms). The remaining **~484 ms (60%)** is camera frame grab (`getImageData`), unvectorized C++ resize/Lanczos4, JPEG round-trip, and diagnostic serialization/upload.
- **Memory:** Ready heap is **92–111 MiB**, then jumps to **289–331 MiB** on Capture 1 (and never shrinks because Wasm linear memory cannot unmap pages). Total WebContent RAM (~429–466 MiB) is safe on 6 GB iPhones, but too close to the Jetsam/OOM limit on 3–4 GB iOS/Android phones.

---

## 2. Winning Path & Archival Strategy

- **Default:** **`ncnn MT` (auto-fallback to `ncnn ST`)**
  - Uses `ncnn MT` automatically when `crossOriginIsolated === true` (with COOP/COEP served cleanly so no manual reload button is needed).
  - Transparently falls back to `ncnn ST` on browsers/devices without `SharedArrayBuffer` or `crossOriginIsolated`.
- **Archive (do not delete):**
  - Move `onnxruntime-web` (`mobile-inference.ts` ORT path, `ort-wasm*.wasm` 28 MB bundle) and the v1 memory isolation test harness out of the active mobile app bundle into an archive branch/tag + documented reference under `docs/archive/` (or git tag `archive/ort-pwa-experiment`).

---

## 3. Phased Roadmap

### Phase 1 — Decisions & Target Budgets
Lock the agenda items in Section 4 (target RAM/FPS budgets, COOP/COEP strategy, model precision/parity tolerance, JIT UX).

### Phase 2 — Cleanup & Archival ([phase-2-cleanup-plan.md](phase-2-cleanup-plan.md))
1. Tag/archive the ORT WebGPU/WASM & v1 isolation test code and document how to restore it if ever needed.
2. Remove `onnxruntime-web` dependency (~28 MB `.wasm` + 135 KB JS chunk) and legacy `memoryTest` UI controls from the active frontend bundle.
3. Keep `/admin` clean with only the active `ncnn` pipeline and lightweight telemetry.

### Phase 3 — RAM Reduction (Universal Mobile Readiness) ([phase-3-ram-plan.md](phase-3-ram-plan.md) | [phase-3-research-log.md](phase-3-research-log.md) | [phase-3-results.md](phase-3-results.md))
Target: **≤ 180 MiB total WebContent RAM** (Wasm heap **≤ 110–130 MiB**, down from 289–331 MiB) so **3 GB older phones** run safely. Local verification complete (**116.7 MiB** MT 4T / **123.4 MiB** ST 1T Wasm heap, **14.9 MB** FP16 payload, `max ΔScore = 0.001113`); awaiting deploy & iPhone Safari Web Inspector verification.
1. **Profile peak Wasm allocations** inside `segformer-b0` + `ncnn` pools + image buffers (find why Capture 1 jumps +200 MiB over ready heap).
2. **FP16 model weights (`ncnn` FP16 storage):** Halve weight size (~31 MB → ~15.5 MB download & RAM) and verify score drift ≤ 0.01.
3. **Avoid full-res RGBA + RGB duplication:** Capture live camera at a bounded resolution (e.g., 448–640 px short edge instead of 720×1280 RGBA → RGB copy) and reuse pre-allocated scratch buffers in Wasm.
4. **Tune thread count & stack size:** Test 2T vs 4T on mobile (fewer pthread stacks/arenas = lower RAM + less thermal throttling).

### Phase 4 — Speed & Background JIT Camera Pipeline ([phase-4-baseline.md](phase-4-baseline.md) | [phase-4-experiment-log.md](phase-4-experiment-log.md) | [phase-4-results.md](phase-4-results.md))
Target: **≤ 150–250 ms/frame (4–7 FPS) on current models**, pushing toward **≤ 100 ms (10 FPS)** with model/input optimization, while capping CPU/battery usage. Local verification complete (**MT 4T: 284.3 ms HEIC 640px, 290.3 ms HEIC Full, 425.8 ms JPEG 12MP, −28.6% across 29 photos with `0.000000` extra drift; Live JIT `448×448` 1:2 cadence: 135.1 ms / 7.40 FPS MT & 244.1 ms / 4.10 FPS ST at 51.3 / 48.4 MiB heap**).
1. **Cut the ~484 ms non-model overhead:**
   - Remove per-frame diagnostic network uploads in JIT mode (buffer/sample asynchronously).
   - Skip the 224×224 Q95 JPEG encode/decode round-trip in live JIT mode (verify score delta first).
   - Vectorize/optimize resize & RGBA→RGB conversion (or capture directly at target size via `OffscreenCanvas` / `VideoFrame`).
   - Reuse a single transferred `ArrayBuffer` (ping-pong buffers between main thread and worker — zero per-frame allocations).
2. **Model & runtime speedups:**
   - Benchmark `ncnn` INT8 / FP16 / smaller segmentation resolution (e.g., 320 or 384 vs 448) for accuracy vs speed.
   - Evaluate WebGPU/WebGL only if Wasm CPU hits a hard ceiling (revisit trigger).
3. **JIT background loop design:**
   - Adaptive frame scheduler: never queue overlapping frames (1 in-flight at a time), auto-throttle FPS (e.g., 2–5 FPS or user-capped ≤ 10 FPS), pause automatically when tab is hidden or device throttles.

### Phase 5 — Verification & Documentation
1. Re-run local parity & heap-stability suite (`resize-parity-test`, 10-iteration Node Wasm test).
2. Re-test on iPhone (Safari Web Inspector Memory + CPU + 60 s background/foreground) and at least one secondary/Android device if available.
3. Record before/after metrics in `docs/optimize-mobile-inference/results.md`.

---

## 4. Locked Decisions

| # | Topic | Locked Decision |
| --- | --- | --- |
| **1** | **COOP/COEP for MT** | Serve COOP/COEP headers on all routes **after** verifying external assets (e.g. Google Fonts) and auth flows; maintain strict admin-only isolation so non-admins download **zero** inference assets. |
| **2** | **Archival Method** | Create and **push** git tag `archive/ort-pwa-experiment` to GitHub (parent + `frontend/`), add a brief restore note, then remove `onnxruntime-web` and unused paths from the active frontend. |
| **3** | **Parity vs Speed/RAM** | **Pragmatic parity** — allow ≤ `0.01` score drift for FP16 weights and skipping the 224×224 Q95 JPEG round-trip in live JIT mode. |
| **4** | **Target Device Floor** | **3 GB older phones** — strict ceiling of **≤ 180 MiB total WebContent RAM** (Wasm heap ≤ 110–130 MiB). |
| **5** | **JIT Live-Camera UX** | Auto-run immediately when camera opens with Pause/Resume & Stop Camera controls; 1 frame in-flight, `≤ 10 FPS` cap, motion-aware 1:2 keyframe/tracked cadence, auto-pause on tab hidden. |

---

## 5. Parity & Evaluation Dataset (13 Fixtures)

Stored locally in `.private/` (git-ignored) and verified by `scripts/test-wasm-ncnn-parity.mjs`:
- **7 local baseline fixtures:** `sample-converted.jpg`, 5 production originals (`0.078`–`0.948`), and 1 `no-water` negative.
- **6 recent Hugging Face fixtures (`kubilaycaglayan/sea-wave-photos`, `.private/hf-sea-wave-photos/`):** `IMG_8033` (label `0.20`, ref `0.3315`), `IMG_8044` (label `0.30`, ref `0.2975`), `IMG_8068` (label `0.40`, ref `0.3482`), `IMG_8069` (label `0.50`, ref `0.4727`), `IMG_8067` (label `0.70`, ref `0.6909`), `IMG_8048` (label `0.90`, ref `0.7911`).
