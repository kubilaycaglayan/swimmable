# Phase 4 Round 2 Plan — Post-P1..P9 Latency Reduction (Isolated A/B, Zero-RAM-Regression)

**Goal:** Execute and measure every locally testable Round 2 latency optimization from [2026-12-17-latency-research-round2-report.md](2026-12-17-latency-research-round2-report.md) **one track at a time in isolation** on both the **Wasm / iOS Safari PWA** (`MT 4T` + `ST 1T`, `rsimd` + standard `simd128`) and the **Native CPU Server** (`swimmable-server`, `i7-8750H`, 4T, `MALLOC_ARENA_MAX=1`), preserving **zero RAM regression** and **strict prediction parity**.

---

## 0. Live Track Status Ledger (Adopted / Rejected)

| Track | Description | Target | Status | Measured Latency Delta | RAM / Heap Delta | Parity | Commit |
| :---: | --- | --- | :---: | --- | --- | --- | --- |
| **Base** | Fresh Round 2 locked baseline | Wasm + Server | `Locked` | Wasm MT `313.1 ms` / ST `572.9 ms` / LiveJIT `104.7 ms`; Server JPEG `130.3 ms` / HEIC `269.8 ms` | Wasm `88.0/83.2 MiB` (JIT `51.1 MiB`); Server `126.3 / 205.8 MiB` | `max Δ=0.003337`, `noWaterOk` | `84992b4` |
| **P11** | Unlock `ncnn` 64-bit wide SSE2 microkernels on Wasm32 | Wasm MT + ST | `Adopted (FP32-only)` | MT `313.1 → 311.0 ms` (`-2.1 ms`; HEIC-640 `-16.8 ms`, Live `-9.8 ms`), ST `572.9 → 565.4 ms` (`-7.5 ms`); BF16 rejected (`+3.4/+8.4 ms` XMM spill) | `0 B` (`88.0/83.2 MiB`) | `max Δ=0.003337`, `noWaterOk` | `32edbfe` |
| **P12** | Native Wasm SIMD128 `float2bfloat_sse` + `exp_ps` | Wasm MT + ST | `Adopted` | MT `311.0 → 283.4 ms` (`-27.6 ms / -8.9%`; LiveJIT `104.2 → 82.5 ms` = **12.12 FPS**, `reg -25%`), ST `565.4 → 487.9 ms` (`-77.5 ms / -13.7%`) | `0 B` (`88.0/83.2 MiB`) | `max Δ=0.003337`, `noWaterOk` | `e4c43c6` |
| **P13** | Wire `MultiHeadAttention_x86` to tiled `sdpa_prefill.h` | Wasm + Server | `Rejected` | Wasm MT `283.4 → 284.1 ms` (`+0.7 ms`), ST `487.9 → 497.6 ms`; Server JPEG `130.3 → 134.5 ms` (`+4.2 ms`), HEIC `269.8 → 272.7 ms` | Wasm MT `+7.0 MiB` (`88.0 → 95.0 MiB`), ST Live `+9.0 MiB` (FAIL) | `max Δ=0.003337` | reverted |
| **P15a** | Server post-response `malloc_trim` | Native Server | `Adopted` | Removes `3.5–3.7 ms` `server_malloc_trim` from client-visible response path (`HEIC 269.8 → 268.4 ms` back-to-back, `−3.5 ms` single-req) | `0 B` (`125.8 / 205.4 MiB`) | bit-exact (`0.334142 / 0.298964`) | `d6fe4ed` |
| **P15b** | Server pipelined `decode_jpeg` + streaming `AreaSpan` | Native Server | `Adopted` | Server JPEG `130.3 → 118.95 ms` (`-11.3 ms`, `request_core 114.2 ms`; `seg_tensor 14.8 → 0.40 ms` completely hidden in decode) | `0 B` (`126.09 MiB`, `-0.24 MiB`) | `13-JPEG max Δ=0.002622`, `noWaterOk` | `8255317` |
| **P14a** | Server zero-copy `heif_image` view | Native Server | `Adopted` | Server HEIC `269.8 → 243.5 ms` (`-26.3 ms / -9.8%`; `decode_image 180.3 → 161.1 ms`) | **`-17.3 MiB`** (`205.8 → 188.6 MiB`) | bit-exact (`0.298964`) | `f3f49df` |
| **P14b** | Server HEIF `max_decoding_threads` sweep (4/6/8) | Native Server | `Adopted (6T)` | `6T = 243.3 ms` (tight variance) vs `4T = 259.9 ms`, `8T = 258.9 ms` (oversubscription spikes), `12T = 288.1 ms` | `0 B` (`188.1 MiB`, `-0.4 MiB`) | bit-exact (`0.298964`) | `c0ef661` |
| **P14c** | Server `heif_chroma_420` + 6T parallel YUV→RGB | Native Server | `Adopted` | Server HEIC `243.3 → 203.95 ms` (**`-39.4 ms / -16.2%`**, best `197.2 ms`; `decode 162.8 → 122.2 ms`) | `189.3 MiB` (`-16.5 MiB` vs base) | `6-HEIC max Δ=0.003847` | `c26cf41` |
| **P14d** | Server `SWIMMABLE_HEIF_DECODER=ffmpeg` re-test | Native Server | `Rejected` | Server HEIC `243.5 → 239.8 ms` (`-3.7 ms`) | `+53.1 MiB` (`241.7 MiB > 200 MiB` cap, FAIL) | bit-exact (`0.298964`) | env-only |
| **P16** | Wasm MT pipelined 32-row tile `decode_jpeg` + worker `AreaSpan` | Wasm MT | `Adopted` | MT JPEG `283.4 → 266.2 ms` (**`-17.2 ms / -6.1%`**, med `263.3 ms`; `decode 87.6→82.8`, `segResize 11.5→0.4 ms`) | **`-2.0 MiB`** (`88.0 → 86.0 MiB`) | `max Δ=0.003337`, `noWaterOk` | `d30aa35` |
| **P17a** | Wasm JPEG 64-bit `bit_buf` on `wasm32` | Wasm MT + ST | `Adopted` | MT decode `82.8 → 81.9 ms` (`-0.9 ms`, total `266.2 ms` / best `263.9 ms`); ST decode `113.3 → 113.1 ms` | `0 B` (`86.0/83.2 MiB`) | bit-exact (`max Δ=0.003337`) | `265756c` |
| **P17b** | Fixture `RST0–RST7` marker audit | Wasm JPEG | `Audited (Skipped)` | 6/13 fixtures have `DRI=252` (iPhone originals), 7/13 have `DRI=None` (`hf-sea-wave-photos` + sample); parallel RST decode skipped | `0 B` | n/a | docs-only |
| **P17c** | Isolated Rust `zune-jpeg` Wasm SIMD128 prototype | Wasm JPEG | `Rejected` | `zune-jpeg 0.4.21` pure decode `130.2 ms` avg vs our `libjpeg-turbo` `81.9 ms` MT / `113.1 ms` ST (**1.59× slower**) | `38.6 MiB` standalone | not integrated | scratch-only |
| **P18** | `-fno-exceptions` + explicit `wasm-opt -O3` | Wasm MT + ST | `Rejected (No-op)` | Binaryen metrics: EH is only `0.08%` (`536 Try / 1.06M` ops, 0% in `libncnn.a`/`libjpeg.a`); `em++ -O3` already converges `wasm-opt -O3` (`+42 B`) | `0 B` | n/a | audit-only |
| **P19a** | `simpleomp` dynamic work-stealing + `2T` iOS mode | Wasm / iOS PWA | `Adopted (2T iOS)` | `1T=464.4`, `2T=321.9`, `4T=267.8 ms` (`rsimd` MT); iOS Safari defaults to `2T` (2 P-cores, `?wasm_threads=` override); LLVM static-schedule audit logged | `0 B` (`86.0 MiB`) | bit-exact (`0.334397`) | `04351a9` |
| **P19b** | `VideoFrame.copyTo(reusableBuffer)` in Worker | iOS PWA / Live | `Adopted` | Zero-alloc `VideoFrame(ctx.canvas).copyTo(sendBytes, {format:"RGBA"})` with `getImageData` fallback; `tsc`+`18 vitest`+`vite build` green | Eliminates 802 KB/frame GC alloc | verified via unit tests | `04351a9` |
| **P20a** | Opt-in host HW offload (VA-API HEIC / Vulkan) | Native Server (opt-in) | `Blocked (Host Perm)` | `/dev/dri/renderD128` (`root:render`) inaccessible to `ubuntu` (in `video`, not `render`); P14c CPU already matches CPU `ffmpeg` (`98.2` vs `98.0 ms`) at `-52 MiB` RSS | n/a | n/a | audit-only |
| **P10** | Next-gen CNN redesign handoff spec sync | External training repo | `Synced` | Updated `model-pipeline-redesign-brief.md` Section 7 with final Round 2 Wasm & Server ceilings | n/a | n/a | pending |

---

## 1. Locked Starting Baseline (`563ae68` / `c324bf8`)

| Target & Workload | Current Wall | Key Stage Breakdown | RAM / Heap Ceiling | Parity Reference |
| --- | ---: | --- | ---: | --- |
| **Native Server — 12MP JPEG (`IMG_8033.jpg`, 4T)** | **127.9 ms** | `decode` 51.5 ms · `seg` 44.9 ms · `seg_tensor` 11.2 ms · `reg` 8.8 ms · `crop` 6.1 ms · `trim` 2.8 ms · `rel+io` 2.6 ms | `≤ 200 MiB` RSS | Native reference (`|ΔScore| ≤ 0.01`, `100% no_water`) |
| **Native Server — 12MP HEIC (`IMG_7792.HEIC`, 4T)** | **277.3 ms** | `decode` 189.0 ms (`heif_decode` 149.5 + `copy_rgb` 16.6 + `rel/trim` 8.5) · `seg` 47.0 ms · `seg_tensor` 19.3 ms · `reg` 9.0 ms | `≤ 200 MiB` RSS | Native reference (`|ΔScore| ≤ 0.01`, `100% no_water`) |
| **Wasm MT 4T (`rsimd`) — 12MP JPEG (13 imgs)** | **316.3 ms** avg (298.3 med) | `decode` 87.5 ms · `segResize` 11.0 ms · `seg` 157.3 ms · `reg` 49.9 ms | `≤ 88.2 MiB` Wasm heap | `scripts/test-wasm-ncnn-parity.mjs` |
| **Wasm ST 1T (`rsimd`) — 12MP JPEG (13 imgs)** | **571.0 ms** avg | `seg` 352 ms · `reg` ~100 ms | `≤ 85.3 MiB` Wasm heap | `scripts/test-wasm-ncnn-parity.mjs` |
| **Wasm MT 4T (`rsimd`) — Live JIT 12f** | **105.6 ms** (9.47 FPS) | Keyframe ~210 ms · Tracked 54.3 ms | `≤ 51.3 MiB` Wasm heap (`≤ 180 MiB` iOS WebContent) | `|ΔScore| ≤ 0.02–0.03`, `100% no_water` |

---

## 2. Quality Gates, Isolation Protocol & Anti-Cheat Rules

Every track **must** be implemented and measured **in isolation** against the immediately preceding adopted commit, and pass **all** gates before adoption:

| Gate | Requirement |
| --- | --- |
| **Isolation First** | Measure each track's standalone delta (`before` vs `after`) on a clean tree. Never bundle two tracks into one measurement or commit. |
| **Photo Parity (Strict)** | `|score_new - score_ref| ≤ 0.01` across all 13 JPEGs + `IMG_7792.HEIC` full, and `100%` `no_water` agreement (`scripts/test-wasm-ncnn-parity.mjs`, `scripts/native-cli-parity.py`, `scripts/native-model-parity.py`). |
| **Live JIT Parity** | `|ΔScore| ≤ 0.02–0.03` vs full reference and `100%` `no_water` agreement. |
| **RAM Ceiling (Zero Regression)** | `≤ 88.2 / 85.3 MiB` Wasm JPEG (MT/ST), `≤ 51.3 / 48.4 MiB` Live JIT, `≤ 180 MiB` iOS WebContent, `≤ 200 MiB` native server Peak RSS, and **`0 B` heap growth** across iterations 1 → 10. |
| **Measurement Protocol** | **3 independent fresh-process runs** (Node MT+ST via `scripts/test-wasm-ncnn-parity.mjs`, native server via `SWIMMABLE_PROFILE_LATENCY=1` + `scripts/native-server-benchmark.py` + `scripts/measure-server-resources.py`, Headless Chromium for browser tracks). Log every adopted **and** rejected experiment in [phase-4-experiment-log.md](phase-4-experiment-log.md). |
| **Build & Functional Integrity** | Keep `index.tsx` untouched, `/admin` upload & live flows intact, non-admin zero-download isolation intact, `vitest` + `tsc --noEmit` + `vite build` green, and update SHA-256 checksums when `.wasm`/`.js`/model artifacts change. |
| **Git Discipline** | One focused commit per adopted track (plus linear `frontend/` submodule commit when Wasm bundles or TS change). If a track fails any gate, revert code changes and commit only the experiment log entry. |

---

## 3. Step-by-Step Experiment Ladder (Report Priority Order)

### Stage A — Wasm & Shared `ncnn` Kernel Optimizations (`P11` → `P13`)

| Track | Scope & Files | Isolated Procedure | Verification & Adoption Gate | Est. Gain / RAM |
| :---: | --- | --- | --- | --- |
| **P11** | **Unlock `ncnn` 64-bit wide SSE2 microkernels on Wasm32** · `scripts/patches/ncnn-wasm-wide-microkernels.patch` | Patch `#if defined(__x86_64__) \|\| defined(_M_X64)` → `\|\| defined(__wasm_simd128__)` in `convolution_im2col_gemm.h`, `convolution_im2col_gemm_bf16s.h`, `gemm_bf16s.h`, `sdpa_prefill.h`, `sdpa_prefill_bf16s.h`. Rebuild Wasm via `scripts/build-wasm-ncnn.sh`. | 3-run Node MT+ST (`rsimd` + standard `simd128`) parity + timing + heap. Adopt if net speedup on `regressor`/`segformer` with `0 B` RAM regression and bit-exact/strict parity. | **−8 to −20 ms** MT (`−10% to −25%` convs) · `0 B` |
| **P12** | **Native Wasm SIMD128 `float2bfloat_sse` + `exp_ps` (`wasm_f32x4_floor` & relaxed `min/max`)** · `scripts/patches/ncnn-wasm-simd128-math.patch` | Patch `x86_usability.h` (`float2bfloat_sse` → single `wasm_i16x8_shuffle`) and `sse_mathfun.h` (`exp_ps` → `wasm_f32x4_floor` + `#ifdef __wasm_relaxed_simd__` `wasm_f32x4_relaxed_min/max`). Verify both `rsimd` and standard `simd128` builds compile cleanly. | 3-run Node MT+ST (`rsimd` + standard `simd128`) parity + timing + heap. Check `max ΔScore ≤ 0.01` (relaxed `min/max` NaN semantics). | **−4 to −12 ms** MT · **−8 to −20 ms** ST · `0 B` |
| **P13** | **Wire `MultiHeadAttention_x86` to `ncnn`'s built-in tiled FlashAttention (`sdpa_prefill.h`)** · `scripts/patches/ncnn-mha-sdpa-prefill.patch` (and native `ncnn` rebuild) | Route `MultiHeadAttention_x86` `Q@K^T → Softmax → @V` path (for non-masked / `attention_77..80` shapes) through `sdpa_prefill` so the `9.83 MiB` / `4.92 MiB` `qk_cross` buffers are never materialized. Test on **both** Wasm and Native Server (`swimmable-server`). | 3-run Node MT+ST + 3-run Native Server (`IMG_8033.jpg` & `IMG_7792.HEIC`) + `native-model-parity.py`. Verify workspace RAM drop and `|ΔScore| ≤ 0.01`. | **−10 to −25 ms** Wasm MT · **−5 to −12 ms** Server · **−6 to −10 MiB** ws |

### Stage B — Native CPU Server Decode & Pipeline (`P15` → `P14`)

| Track | Scope & Files | Isolated Procedure | Verification & Adoption Gate | Est. Gain / RAM |
| :---: | --- | --- | --- | --- |
| **P15** | **Server pipelined `decode_jpeg` + streaming `AreaSpan` 448×448 resize + post-response `malloc_trim`** · `native/src/image.cpp`, `native/src/image.h`, `native/src/preprocess.cpp`, `native/src/server.cpp` | 1. Sub-step `P15a`: Move `allocator.clear(); malloc_trim(0);` *after* `std::cout << response.dump() << std::endl;` in `server.cpp` (measure standalone).<br>2. Sub-step `P15b`: Extend `TransposeWorker` in `image.cpp` to all EXIF orientations to accumulate the `448×448` `AreaSpan` segmentation buffer concurrently on a worker thread while `libjpeg-turbo` decodes scanlines, and optionally defer `release_source` (`munmap`) post-response or overlap with `regress_model`. | 3-run `SWIMMABLE_PROFILE_LATENCY=1` + `scripts/native-server-benchmark.py` + `scripts/measure-server-resources.py` + `scripts/native-cli-parity.py` + `scripts/native-preprocess-parity.py`. Verify `≤ 200 MiB` RSS and `|ΔScore| ≤ 0.01`. | **−13 to −20 ms** Server JPEG (`128 → ~108–115 ms`) · `0 B` |
| **P14** | **Server zero-copy `heif_image` + `libyuv` YUV→RGB + thread sweep + `ffmpeg` re-test** · `native/src/heif.cpp`, `native/src/image.h`, `native/CMakeLists.txt` | 1. Sub-step `P14a`: Hold zero-copy `std::shared_ptr<heif_image>` view in `Image` (eliminating `heif_copy_rgb` 16.6 ms & +36 MiB RSS).<br>2. Sub-step `P14b`: Sweep `heif_context_set_max_decoding_threads` = `4`, `6`, `8` on `i7-8750H`.<br>3. Sub-step `P14c`: Test native `heif_chroma_420` + AVX2 `libyuv::I420ToRGB24` (build/link vendored `libyuv` in `.private/native-tools/` if absent from system pkg-config).<br>4. Sub-step `P14d`: With Peak RSS well under 200 MiB, re-benchmark `SWIMMABLE_HEIF_DECODER=ffmpeg` vs `libde265`. | 3-run `SWIMMABLE_PROFILE_LATENCY=1` on `IMG_7792.HEIC` + `scripts/measure-server-resources.py` (Peak RSS `≤ 200 MiB`) + HEIC parity check (`|ΔScore| ≤ 0.01`). | **−20 to −45 ms** Server HEIC (`277 → ~230–255 ms`) · **−36 MiB** Peak RSS |

### Stage C — Wasm JPEG Decode & Compiler/Binaryen Tuning (`P16` → `P18`)

| Track | Scope & Files | Isolated Procedure | Verification & Adoption Gate | Est. Gain / RAM |
| :---: | --- | --- | --- | --- |
| **P16** | **Wasm MT pipelined 32-row tile `decode_jpeg` + worker-thread `AreaSpan` resize** · `native/src/jpeg_lean.cpp`, `native/src/resize_lean.cpp` | Double-buffer 32-row RGB tiles in `jpeg_lean.cpp`; on MT builds, dispatch `AreaSpan` 448×448 accumulation (and EXIF transpose) to 1 worker pthread from the existing 4T pool while thread 0 runs `jpeg_read_scanlines`. Keep ST path untouched. | 3-run Node MT+ST parity + timing + heap (`≤ 88.2 MiB`, `0 B` growth over 10 iters). Confirm MT improves without regressing ST. | **−10 to −15 ms** Wasm MT JPEG (`316 → ~301–306 ms`) · `0 B` |
| **P17a** | **Wasm JPEG 64-bit `bit_buf` on `wasm32`** · `scripts/patches/jpeg-wasm-64bit-bitbuf.patch` | Patch `libjpeg-turbo` `jdhuff.h` to use `uint64_t` (`BIT_BUF_SIZE = 64`) on `__wasm32__` so Huffman refills halve via native Wasm `i64` ops. | 3-run Node MT+ST parity + timing. Must be bit-exact (or `|ΔScore| ≤ 0.01`) and `0 B` RAM. | **−4 to −12 ms** Wasm JPEG · `0 B` |
| **P17b** | **Fixture `RST0–RST7` marker audit & parallel JPEG decode feasibility** · `.private/experiments/p17b-rst-audit/` (read-only script) | Inspect all 13 JPEG fixtures for `DRI`/`RST` markers (`0xFFDD` / `0xFFD0–0xFFD7`). If present, benchmark `libjpeg-turbo` fast-path vs multi-threaded RST-slice decode; if absent, log finding and skip parallel RST decode. | Audit report in experiment log; if code path added, full 3-run MT+ST parity + RAM gate. | **0 to −15 ms** (data-dependent) · `0 B` |
| **P17c** | **Isolated Rust `zune-jpeg` Wasm SIMD128 prototype** · `.private/experiments/p17c-zune-jpeg/` (isolated scratch harness first) | Build a standalone `zune-jpeg` `wasm32-unknown-unknown` (`+simd128`) benchmark harness (check `cargo` + `wasm32-unknown-unknown` target; install in user toolchain only if needed, or via Docker Rust image to keep host clean). Benchmark decode ms + RAM + `|ΔScore|` on all 13 JPEGs vs `libjpeg-turbo` (post-P17a). **Only integrate** into production build if it beats `libjpeg-turbo` by `≥ 10 ms`, passes `|ΔScore| ≤ 0.01`, and meets RAM/bundle-size budgets. | 3-run isolated benchmark + full 13-JPEG parity check. | **−5 to −20 ms** if faster than `libjpeg-turbo` |
| **P18** | **Switch Wasm from `-fwasm-exceptions` to `-fno-exceptions` + explicit `wasm-opt -O3`** · `native/src/models.cpp`, `native/wasm/wasm_api.cpp`, `scripts/build-wasm-ncnn.sh` | Replace the few fatal `throw` sites in `models.cpp` / `wasm_api.cpp` with `int` error codes (keep native builds clean), switch Emscripten flags to `-fno-exceptions`, and verify/add explicit `wasm-opt -O3 --enable-simd --enable-relaxed-simd --enable-threads --enable-bulk-memory` pass. | 3-run Node MT+ST parity + timing + `.wasm` byte size + heap check + error-path unit checks. | **−2 to −6 ms** + smaller `.wasm` · slightly lower RAM |

### Stage D — iOS Safari PWA Prep (`P19a` → `P19b`)

| Track | Scope & Files | Isolated Procedure | Verification & Adoption Gate | Est. Gain / RAM |
| :---: | --- | --- | --- | --- |
| **P19a** | **`simpleomp` dynamic chunk work-stealing + `2T` iOS Wasm mode** · `scripts/patches/ncnn-simpleomp-workstealing.patch`, `native/wasm/wasm_api.cpp`, `frontend/src/lib/ncnn-worker.ts` | 1. Test dynamic `std::atomic<int>` tile work-stealing in `simpleomp.cpp` (using chunk size tuned to avoid atomic contention on x86 and eliminate P-core/E-core stragglers on Apple Silicon).<br>2. Expose configurable thread count (`2T` option for iOS Safari / `navigator.hardwareConcurrency` heuristic) and benchmark `1T` vs `2T` vs `4T` locally (and with simulated asymmetric core affinity via `taskset` if helpful to verify work-stealing). | 3-run Node `1T`/`2T`/`4T` parity + timing + heap (`2T` should reduce pthread stack/arena RAM). Zero regression on `4T` x86. | **−15 to −40 ms** on iPhone big.LITTLE · lower RAM in `2T` |
| **P19b** | **`VideoFrame.copyTo(reusableBuffer)` replacing `OffscreenCanvas.getImageData()`** · `frontend/src/lib/ncnn-inference.ts`, `frontend/src/lib/ncnn-worker.ts` | Feature-detect WebCodecs `new VideoFrame(video)` + `frame.copyTo(preAllocatedUint8Array)` with aspect-preserving crop/resize (fixing the `448×448` distortion logged in `worker-audit-report.md`), with clean fallback to `OffscreenCanvas` on browsers lacking `VideoFrame`. | 3-run Headless Chromium Live JIT benchmark + JS heap/GC check + `vitest` + `tsc --noEmit` + `vite build`. Verify `|ΔScore| ≤ 0.02` and zero aspect-ratio false positives. | **−10 to −25 ms** on iOS Safari + zero per-frame alloc/GC |

### Stage E — Optional Host-Specific HW Offload & Long-Term Model Handoff (`P20a`, `P10`)

| Track | Scope & Files | Isolated Procedure | Verification & Adoption Gate | Est. Gain / RAM |
| :---: | --- | --- | --- | --- |
| **P20a** | **Optional host-specific server HW offload (VA-API HEIC decode & `ncnn` Vulkan)** · `.private/experiments/p20a-hw-offload/` (opt-in flag/build only; **never** replaces portable CPU baseline) | 1. Probe `/dev/dri/renderD128`/`129` capabilities (`vainfo` / `ffmpeg -hwaccels` / Vulkan SDK).<br>2. Benchmark isolated VA-API HEVC decode for `IMG_7792.HEIC` and/or `ncnn` Vulkan inference on this host.<br>3. If cleanly gated behind an opt-in env/build flag (`SWIMMABLE_HW_ACCEL=vaapi\|vulkan`) with automatic CPU fallback, document results and keep default CPU path untouched. | 3-run isolated wall ms + RSS + `|ΔScore| ≤ 0.01`. Strictly opt-in; portable CPU server remains default. | HEIC `150 → ~15–25 ms` (VA-API); inference GPU-dependent |
| **P10** | **Next-Gen CNN model redesign handoff** · [model-pipeline-redesign-brief.md](model-pipeline-redesign-brief.md) | Confirm all Round 2 runtime findings (post-P11..P19 Wasm/Server ceilings, memory budgets, and target input/output tensor contracts) are reflected in `model-pipeline-redesign-brief.md` so the external training repo has an exact, up-to-date handoff spec. No model retraining in this repo. | Spec completeness check against final Round 2 baseline table. | **5–10×** future ceiling (external training repo) |

---

## 4. Final Verification & Independent Audit (`Wrap-Up`)

1. Re-run full parity suite (`scripts/test-wasm-ncnn-parity.mjs`, `scripts/native-cli-parity.py`, `scripts/native-model-parity.py`).
2. Run final 3-run Node MT+ST (`rsimd` + `simd128`), Headless Chromium Live JIT, and Native Server (`IMG_8033.jpg` + `IMG_7792.HEIC`) benchmarks + OS RSS audit.
3. Verify frontend checks (`vitest`, `tsc --noEmit`, `vite build`) and update SHA-256 checksums in `backend/api.py` (if artifacts changed).
4. Update [phase-4-experiment-log.md](phase-4-experiment-log.md), [adopted-improvements.md](adopted-improvements.md), and [phase-4-results.md](phase-4-results.md) with the final Round 2 summary table.

---

## 5. Locked Round 2 Decisions

| # | Decision | Choice |
| :---: | --- | --- |
| **A1** | **Track Scope** | Include all tracks autonomously testable on this machine (`P11`–`P19`, `P17c` Rust `zune-jpeg`, `P20a` opt-in HW offload, `P10` handoff sync), each tested **in isolation** to observe its exact effect. |
| **A2** | **Execution Order** | Report priority order: `P11 → P12 → P13 → P15 → P14 → P16 → P17a/b/c → P18 → P19a/b → P20a → P10`. |
| **A3** | **Plan Location** | Committed repo doc at `docs/optimize-mobile-inference/2026-12-17-phase-4-round-2-plan.md`. |
| **A4** | **Acceptance Gates** | Exact Round 1 gates: `0 B` RAM regression, `|ΔScore| ≤ 0.01` photo (`≤ 0.02–0.03` Live JIT), `100% no_water`, 3-run fresh-process measurements, per-track commit (or revert + log). |
