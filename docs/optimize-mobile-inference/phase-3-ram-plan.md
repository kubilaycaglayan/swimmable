# Phase 3 Plan — RAM Reduction (Universal 3 GB Mobile Target)

**Goal:** Reduce mobile memory from **429–466 MiB total WebContent RAM** (Wasm heap **289–331 MiB**) down to **≤ 180 MiB total WebContent RAM** (Wasm heap **≤ 110–130 MiB**) while keeping **both models resident** (JIT-ready) and passing the **historic parity quality gate (`|Δscore| ≤ 0.01`)**.

---

## 1. Measured Baseline (Pre-Phase 3)

| Variant | Startup Heap | Ready Heap (`malloc` used) | After Seg Heap | After Clean Heap (`malloc` used) | Safari Web Inspector Peak |
| --- | --- | --- | --- | --- | --- |
| **ncnn ST (1T)** | 64.0 MiB | 92.2 MiB (59.2 MiB) | **288.7 MiB** (+196.5 MiB) | 288.7 MiB (59.2 MiB) | 466.1 MiB peak / 428.8 MiB idle |
| **ncnn MT (2T)** | 64.0 MiB | 132.8 MiB (81.2 MiB) | **330.5 MiB** (+197.7 MiB) | 330.5 MiB (81.2 MiB) | — |
| **ncnn MT (4T)** | 64.0 MiB | 132.8 MiB (81.3 MiB) | **330.5 MiB** (+197.7 MiB) | 330.5 MiB (81.3 MiB) | 466.1 MiB peak / 428.8 MiB idle |

**Root causes identified:**
1. **Init weight duplication (59–81 MiB at ready for 30.8 MB of weights):** `swm_init` copies raw FP32 weights into `std::vector` while `ncnn` also allocates packed layer weights, plus 4× 2 MB pthread stacks + per-thread arenas.
2. **FP32 SegFormer activations (+197 MiB spike):** `use_fp16_storage/packed/arithmetic` are currently `false`, doubling all intermediate attention tensors.
3. **Separate blob & workspace pools + Emscripten geometric growth:** Two separate `PoolAllocator`s cannot reuse each other's freed blocks, and Emscripten's geometric growth overshoots and never shrinks.

---

## 2. Guardrails & Quality Gate
- **Decisive Quality Gate:** Every optimization must pass automated parity against Linux ncnn reference fixtures (`.private/sample-converted.jpg` + `.private/native-reference/`): **`|score_wasm - score_linux| ≤ 0.01`** and **100% `no_water` agreement**.
- **Keep both models resident:** Do not unload/reload models per frame (preserve JIT readiness for Phase 4).
- **Zero regressions:** Keep `index.tsx` untouched, keep `/admin` 2-tab layout and legacy upload flow untouched, keep non-admin zero-download isolation intact, and push linear commits on `frontend/`.

---

## 3. Step-by-Step Optimization Ladder

Measure `wasm_heap_bytes`, peak `malloc_used_bytes`, latency, and reference score parity after **every** step.

| Step | Action | Expected RAM Impact |
| --- | --- | --- |
| **1. Peak Allocator Instrumentation** | Wrap `ncnn::Allocator` in `wasm_api.cpp` to track exact `peak_live_bytes` during `init`, `segment`, and `regress`, and extend `scripts/test-wasm-ncnn-parity.mjs` to check multiple reference JPEGs + report peak live vs Wasm heap. | Baseline visibility (0 RAM cost) |
| **2. Eliminate Init Double-Buffering** | Stream weights into `ncnn::Net` via `DataReader` / transfer ownership directly instead of holding both JS→Wasm `malloc` buffers and `std::vector` copies simultaneously; verify whether raw weight buffers can be freed after layer packing. | **−25 to −40 MiB** at init |
| **3. FP16 Weights + FP16 Activations** | Convert pinned models to FP16 via `ncnnoptimize` (flag `65536`) into `.private/native-conversion/pinned-002-fp16/` (~30.8 MB → ~15.4 MB). Enable `use_fp16_packed = true`, `use_fp16_storage = true`, `use_fp16_arithmetic = true` in Wasm. Verify parity ≤ 0.01 across all reference fixtures. | **−80 to −130 MiB** peak (halves weights + SegFormer activations + download size) |
| **4. Shared Pool Allocator + Emscripten Tuning** | Share **one** `PoolAllocator` between `blob_allocator` and `workspace_allocator`, call `clear()` **between** `segment()` and `regress()` (not only after `regress()`), shrink `-sSTACK_SIZE` (`2MB → 512KB`), lower `-sINITIAL_MEMORY` (`64MB → 32MB`), use linear growth step (`-sMEMORY_GROWTH_LINEAR_STEP=8MB`), and benchmark **2T vs 4T** RAM/speed trade-off. | **−30 to −60 MiB** heap overhead |
| **5. Bounded Live Frame & Optional JPEG Skip** | Test capturing live camera at bounded resolution (e.g. `448–640 px` short edge vs `720×1280`) + skipping the 224×224 Q95 JPEG round-trip in live mode + reusing a persistent Wasm frame buffer. Adopt only what passes the `≤ 0.01` quality gate. | **−10 to −20 MiB** + big speed boost |
| **6. Conditional Fallback (only if > 180 MiB)** | If Steps 1–5 still exceed 180 MiB total Safari RAM, evaluate lighter SegFormer input size (e.g., 384/320) or INT8 quantization — keeping both models resident. | As needed to clear ≤ 180 MiB |
| **7. Deploy, Re-Test & Document** | Rebuild `ncnn-worker-{st,mt}.{js,wasm}`, wire FP16 pinned models into `api` manifest (with SHA-256 verification), deploy, re-test on iPhone (10 captures + 30 s idle + **60 s background/foreground** + Safari Web Inspector Memory timeline), and record before/after metrics in `docs/optimize-mobile-inference/phase-3-results.md`. | Final verification |

---

## 4. Acceptance Criteria
- Automated parity suite passes across all reference fixtures with **`|Δscore| ≤ 0.01`** and **0 B** Wasm heap growth from iteration 2 → 10.
- iPhone Safari Web Inspector total RAM stays **≤ 180 MiB** (Wasm heap **≤ 110–130 MiB**) across 10 repeated captures + 30 s idle + 60 s background/foreground transition, with zero crashes or reloads.
- Model download payload drops ~50% (~31 MB → ~15.5 MB) with both models staying resident in RAM.
