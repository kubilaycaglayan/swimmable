# End-to-End Roadmap: ncnn Worker in the iOS PWA

## 1. Context from Past PWA Experiments (Why We Are Here)

Summary of prior trials on **iPhone 13 Pro (installed PWA)** documented in [MOBILE_INFERENCE.md](../MOBILE_INFERENCE.md), [MOBILE_INFERENCE_MEMORY_PLAN.md](../MOBILE_INFERENCE_MEMORY_PLAN.md), and [MOBILE_CAPTURE_MEMORY_RESEARCH.md](../MOBILE_CAPTURE_MEMORY_RESEARCH.md):

| Area | What We Built & Measured | Bottlenecks & Failures Hit |
| --- | --- | --- |
| **Runtime** | `onnxruntime-web@1.31.1` (WebGPU) running `segformer-b0-step1-448` (~15 MB) + `regressor-fast-v2.2` (~16 MB) | Cold load + 1st capture: **21.8–28.4 s**; warm capture: **320–369 ms** (seg 179–227 ms, preprocess 256–298 ms, reg 27–29 ms) |
| **Memory & Crash** | Safari Web Inspector timeline (`docs/swimmable.blaqc.space-recording3.json`) on repeated 720×1280 captures | Capture 1 settled near **~235 MiB**; Capture 2 jumped to **~539 MiB** during segmentation, then **>1.0–1.24 GiB** with critical memory pressure → **iOS killed/blanked the PWA** |
| **Root-Cause Leads** | Tensors (`4/4` disposed) and camera tracks (`ended`) were properly cleaned up; the 60 MiB WASM buffer stayed **flat** | Strongest suspect: ONNX Runtime WebGPU storage-buffer retention in WebKit GPU process; secondary suspect: Safari `drawImage()` camera-to-canvas GPU surfaces |
| **Diagnostics Built** | Durable `localStorage`/`sessionStorage` checkpoints (`frontend/src/lib/mobile-diagnostics.ts`), 5 s periodic server sync, `pagehide` keepalive, crash recovery on next launch, IndexedDB model cache (`frontend/src/lib/mobile-model-store.ts`), and **Memory isolation tests · v1** (`normal`, `camera`, `webgpu`, `wasm`) | Browser `deviceMemory` is `null` on iOS; Web Inspector + `JetsamEvent` logs are required alongside server telemetry to see total WebContent + GPU process RAM |
| **Why ncnn** | Native C++ ncnn worker on Linux dropped peak RSS from **975–1,353 MiB → 201–211 MiB** (idle **47–64 MiB**) at **295.9 ms** (JPEG) / **452.8 ms** (HEIC) ([native-optimization-summary.md](native-optimization-summary.md)) | Moving ncnn into a pure CPU WebAssembly Web Worker avoids WebGPU entirely and isolates linear memory so RAM cannot accumulate silently across captures |

---

## 2. Locked Technical Decisions & Revisit Triggers 🤓

- **Pipeline (Lean Option 2):** Run ncnn models, `crop_selector`, `libjpeg-turbo` (JPEG decode + 224×224 Q95 round-trip), and the 4 resize ops (`INTER_AREA`, `INTER_LINEAR_EXACT`, `INTER_NEAREST_EXACT`, `INTER_LANCZOS4`) inside the ncnn Web Worker. Zero WebKit Canvas/GPU surfaces in the inference loop; single C++ codebase matching Linux parity.
- **Both Wasm Threading Variants:**
  1. **ncnn ST (`ncnn-worker-st`)**: Single-threaded Wasm SIMD (`-msimd128`), works even without `crossOriginIsolated`.
  2. **ncnn MT (`ncnn-worker-mt`)**: Multi-threaded Wasm pthreads + SIMD (2–4 threads), requires COOP/COEP headers on the admin route.
- **Low-Click Tester UX:** Make **ncnn** the **default / first-selected** option in the admin capture/test panel, with one-click switching between `ncnn ST`, `ncnn MT`, `ORT WebGPU`, `ORT WASM`, and `Camera only`, plus brief inline tester instructions.
- **Admin-Only Isolation:** Keep all experiments strictly inside `/admin` (`frontend/src/routes/admin.tsx`); non-admin visitors must trigger **zero** downloads of ncnn worker JS, `.wasm`, manifest, or `.ncnn.*` model files (lazy-loaded only after admin auth, excluded from public service-worker cache, and gated by `auth_request /_admin_session` in `deploy/nginx.conf`).
- **Diagnostic Uploads:** Metadata-only by default during repeated captures (to avoid upload memory spikes), with a **1-click toggle** to include intermediate mask/crop images for parity verification.
- **Deployment:** Automatically deploy to production (`swimmable.blaqc.space`) via Docker Compose + linear frontend submodule push once local build and parity tests pass.

| Skipped Choice | Why Skipped | Revisit Trigger (remind with 🤓) |
| --- | --- | --- |
| **Option 1 (Browser Canvas decode/resize)** | Touches WebKit GPU surfaces (confounds memory isolation), duplicates preprocessing in JS, and causes resize/JPEG score drift | Wasm heap balloons on 12 MP JPEGs and won't shrink, or Wasm decode/resize latency is too slow on iPhone |
| **Full OpenCV in Wasm** | Adds ~6–12 MB bundle bloat for just 4 `cv::resize` calls | Standalone C++ resize fails exact pixel parity against Linux OpenCV `preprocess.cpp` |
| **Wasm HEIC / PNG decoders** | Live camera frames are raw RGBA (720×1280, ~3.5 MiB) and saved-frame tests use JPEGs; `libheif`/`libde265` adds major RAM & size | Tester needs direct HEIC file uploads in the PWA without browser pre-decode |

---

## 3. Full Lifecycle Roadmap

### Phase 1: Wasm-Ready C++ Core (`native/`)
1. **In-memory model loading (`native/src/models.cpp`):** Add `load_param_mem` + `load_model(const unsigned char*)` constructor/factory alongside existing file-path loading, keeping custom `ArgMax` and `Tensor.to` layers (`native/src/mask_layers.h`).
2. **Bounded Wasm allocator:** Use `ncnn::UnlockedPoolAllocator` (ST) / `ncnn::PoolAllocator` (MT) with explicit `clear()` after each prediction (replacing Linux `mmap`/`malloc_trim`).
3. **Lean standalone preprocessing (`native/src/resize_lean.cpp`):** Implement the 4 resize ops (`INTER_AREA`, `INTER_LINEAR_EXACT`, `INTER_NEAREST_EXACT`, `INTER_LANCZOS4`) + `libjpeg-turbo` memory decode/encode + EXIF orientation. Add a Linux unit test asserting exact pixel parity against OpenCV `preprocess.cpp` on the reference fixtures before touching Wasm.
4. **Wasm API (`native/wasm/wasm_api.cpp`):**
   - `init(segParam, segBin, regParam, regBin, numThreads)`
   - `predictJpeg(jpegBytes, returnDiagnostics)`
   - `predictRgba(rgbaBytes, width, height, returnDiagnostics)` (for live camera frames)
   - `resetAllocators()` & `getMemoryStats()` (returns Wasm heap size, allocator pool stats, and per-stage micro-timings)
   - `dispose()`

### Phase 2: Reproducible Emscripten Build (ST + MT) & Local Parity
1. Build pinned ncnn (`71c7b46a`), `libjpeg-turbo`, and `wasm_api.cpp` inside a pinned `emscripten/emsdk` Docker container (`scripts/build-wasm-ncnn.sh`), producing:
   - `ncnn-worker-st.{js,wasm}` (single-threaded SIMD)
   - `ncnn-worker-mt.{js,wasm}` (pthreads + SIMD, capped to 2–4 threads)
2. Check FP16 storage/arithmetic behavior under Emscripten SIMD (verify numeric parity and speed; fall back to FP32 arithmetic if Wasm SIMD lacks FP16 speedup).
3. Run automated local Node / headless-browser parity & 10-iteration heap-growth tests against the Linux ncnn reference on saved beach JPEGs and raw RGBA frames.

### Phase 3: Comprehensive Diagnostics & Telemetry Architecture
Extend `frontend/src/lib/mobile-diagnostics.ts`, `frontend/src/lib/mobile-inference.ts`, and `backend/api.py` (which already stores full JSON payloads + artifacts in `mobile_inference_diagnostics`) so **every capture and lifecycle event** records:

| Diagnostic Category | Exact Fields Collected |
| --- | --- |
| **Wasm Memory & Heap Stability** | `wasm_heap_bytes` (`HEAPU8.buffer.byteLength`), `wasm_heap_delta_from_ready`, `wasm_heap_peak_bytes`, `wasm_heap_growth_count`, `allocator_cleared`, `js_heap` (where supported), `worker_id`, `worker_generation` — sampled at `worker_ready`, `before_predict`, `after_segment`, `after_regress`, `after_cleanup`, `after_upload`, `result_rendered`, and `+5s / +15s / +30s` post-capture |
| **Per-Stage Micro-Timings (ms)** | `model_cache_read_ms`, `model_fetch_ms`, `model_sha256_ms`, `wasm_compile_ms`, `wasm_init_ms`, `camera_grab_ms`, `js_to_wasm_transfer_ms`, `decode_ms`, `seg_resize_ms`, `seg_extract_ms`, `mask_resize_ms`, `crop_select_ms`, `crop_lanczos_ms`, `jpeg_roundtrip_ms`, `reg_extract_ms`, `allocator_clear_ms`, `total_ms` |
| **Environment & Threading** | `runtime` (`ncnn-wasm-st` / `ncnn-wasm-mt` / `ort-webgpu` / `ort-wasm`), `crossOriginIsolated`, `simd_enabled`, `ncnn_num_threads`, `hardwareConcurrency`, `standalone_pwa`, `user_agent`, `build`, `page_id`, `run_id`, `iteration_index` |
| **Prediction & Parity Proof** | `score`, `crop_box`, `water_pixels`, `no_water`, `input_sha256`, `input_dimensions`, `model_hashes` (all 4 `.ncnn.param`/`.ncnn.bin` SHA-256s), `wasm_binary_sha256`, plus optional diagnostic artifacts (`water-mask-448.png`, `selector-mask-224.png`, `final-model-input.jpg`) |
| **Camera & UI Resource Teardown** | `video_resolution`, `camera_track_state` (`ended`), `canvas_released` (`width===0 && height===0`), `transfer_buffer_detached` (`byteLength===0`), `preview_urls_revoked` |
| **Crash / iOS Kill Forensics** | Durable `localStorage` checkpoint persisted **before** every heavy stage (`before_wasm_init`, `before_wasm_segment`, `before_wasm_regress`, `after_predict`, `after_render`), `window.error`, `unhandledrejection`, `worker.onerror`, `pagehide`/`pageshow`, and automatic interrupted-run upload on next launch with UTC timestamps to correlate with Safari Web Inspector & iPhone `JetsamEvent` reports |

### Phase 4: Admin-Gated Backend, Nginx & Low-Click PWA UI
1. **Backend (`backend/api.py`, `compose.yaml`):**
   - Mount the 4 pinned `.ncnn.param`/`.ncnn.bin` files read-only into the API container.
   - Extend `/api/admin/mobile-inference/manifest` with an `ncnn` model block (URLs, byte sizes, SHA-256 hashes) alongside the existing `onnx` block.
2. **Nginx (`deploy/nginx.conf`):**
   - Gate `/assets/ncnn-worker-*.{js,wasm}` behind `auth_request /_admin_session` (matching `ort-wasm*.wasm`, `Cache-Control: private, no-store`).
   - Add `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` on the admin route so `ncnn MT` can use `SharedArrayBuffer` (verify no broken external resources; show a clear inline badge in the UI if `crossOriginIsolated` is false).
3. **Frontend (`frontend/` — linear commits for Lovable per `frontend/AGENTS.md`):**
   - Dedicated Web Worker (`frontend/src/lib/ncnn-worker.ts`) that loads ST or MT Wasm, reads cached `.ncnn.*` files from IndexedDB (`frontend/src/lib/mobile-model-store.ts`, bumped to store both `onnx` and `ncnn` by SHA-256), and transfers pixel buffers zero-copy.
   - Update `frontend/src/routes/admin.tsx` & `frontend/src/lib/mobile-inference.ts`:
     - **Default / first-selected:** `ncnn ST (single-threaded)` and `ncnn MT (multi-threaded)` right at the top with **1-click buttons** (`Capture Camera`, `Run Saved JPEG`, `Switch ST/MT`, `Reset Worker`).
     - Brief **3-line inline tester guide** right in the card (*1. Wait for Ready → 2. Tap Capture/Run 5–10× → 3. Wait 30 s & check Safari Web Inspector RAM*).
     - Live compact telemetry readout on screen (score, total ms, Wasm heap MiB, iteration #, `run_id`, upload status) so the tester doesn't have to guess whether diagnostics synced.

### Phase 5: Deployment & Pre-Flight Checks
1. Run frontend typecheck, unit tests, and production build; verify admin-only gating (zero unauthenticated requests to `.wasm`, worker JS, manifest, or `.ncnn.*`).
2. Commit `frontend/` submodule cleanly (no history rewrite), update parent pointer, rebuild and deploy via Docker Compose on `https://swimmable.blaqc.space`.
3. Smoke-test `/api/admin/mobile-inference/manifest`, COOP/COEP headers, and diagnostic ingestion before handing off to the iPhone.

### Phase 6: iPhone 13 Pro PWA Trial & Safari Web Inspector Runbook
1. Connect iPhone 13 Pro to Mac → open **Safari → Develop → iPhone → Swimmable PWA** → start **Timelines (Memory)** recording.
2. **Test A — ncnn ST (default), Live Camera:** Sign in → wait for `Ready` → capture **1, then 5, then 10** photos back-to-back → wait **30 s** idle.
3. **Test B — ncnn MT, Live Camera:** 1-click switch to `ncnn MT` → repeat **5–10** captures → wait **30 s** idle.
4. **Test C — Parity Check (Saved JPEG):** Run the same saved beach JPEG through `ncnn ST`, `ncnn MT`, and `ORT WebGPU`/`ORT WASM` → compare scores & server-side diagnostic payloads against Linux ncnn.
5. **Lifecycle Check:** Background the PWA for 60 s after a capture, foreground it, capture again; verify no crash/restart and check server `mobile_inference_diagnostics` records (plus iPhone `JetsamEvent` if any restart occurs).

---

## 4. Success Criteria

The experiment is **successful** when all four hold on the iPhone 13 Pro installed PWA:
1. **No RAM accumulation:** Across 5–10 repeated captures + 30 s idle, both `wasm_heap_bytes` (server diagnostics) and Safari Web Inspector total memory stay flat/bounded (no Capture 1 → 2 climb toward 1 GiB).
2. **No iOS PWA shutdown:** Zero blank pages, reloads, or `interrupted` crash checkpoints across repeated captures and background/foreground transitions.
3. **Correct predictions:** Saved-JPEG and live-camera waviness scores match the Linux ncnn reference (within expected float tolerance) and produce valid water masks & crops.
4. **Complete diagnostics:** Every run (preload, captures 1..N, post-capture idle samples, and any errors) is durably captured and queryable in `mobile_inference_diagnostics`.

---

## 5. Recorded Results

See [pwa-ncnn-test-results.md](pwa-ncnn-test-results.md) for the iPhone 13 Pro trial results and pre-deploy parity benchmarks.
