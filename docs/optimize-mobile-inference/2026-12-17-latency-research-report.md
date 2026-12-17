# Inference Latency Reduction Research Report (CPU Server + iOS Safari PWA)

> [!IMPORTANT]
> **Scope & Guardrails:** Reduce end-to-end inference latency on **both** the local x86 CPU server (`Intel Core i7-8750H`, 6C/12T, AVX2+FMA+F16C) and the **Wasm / iOS Safari PWA** target, with **zero RAM regression** (`≤ 51–88 MiB` Wasm heap, `≤ 180 MiB` iOS WebContent RAM, `≤ 200 MiB` server RSS) and **strict prediction parity** (`|ΔScore| ≤ 0.01`, `100% no_water` agreement). All Phase 1–3 experiments below are **locally benchmarkable on this machine** before any mobile testing.

---

## 1. Current Measured Baselines (This Machine)

| Target | Workload | Current Latency | Current Memory | Bottleneck Breakdown |
| --- | --- | ---: | ---: | --- |
| **Wasm MT 4T (`rsimd`)** | 12MP JPEG (13 imgs) | **357.9 ms** | `88.0 MiB` heap | Decode `105.8 ms` · Resize `~19 ms` · Seg `167.9 ms` · Reg `58.1 ms` |
| **Wasm ST 1T (`rsimd`)** | 12MP JPEG (13 imgs) | **602.5 ms** | `85.3 MiB` heap | Decode `104.7 ms` · Resize `~45 ms` · Seg `349.1 ms` · Reg `99.7 ms` |
| **Wasm MT 4T (`rsimd`)** | Live `720×1280` (real water) | **243.3 ms** (`4.11 FPS`) | `53.1 MiB` heap | Full SegFormer + EfficientNet |
| **Wasm MT 4T (`rsimd`)** | Live JIT (Chromium, adaptive 1:2–1:4) | **138.3 ms** (`7.23 FPS`) | `53.1 MiB` heap | Keyframe `~228 ms` · Tracked `~61 ms` · `rVFC` + `OffscreenCanvas` |
| **Native CPU Server (`swimmable-server`)** | 12MP JPEG/MPO (4T) | **295.9 ms** (med) | `201.5 MiB` peak RSS | Still on unfused **`pinned-001` FP32** (`seg ~236 ms`, `decode ~84 ms`, `reg ~23 ms`) |
| **Native CPU Server (`swimmable-server`)** | 12MP HEIC (4T) | **452.8 ms** (med) | `211.4 MiB` peak RSS | `libde265` HEIC decode `~186 ms` · unfused `seg ~232 ms` |

---

## 2. Missed & Incomplete Optimizations Found in This Repo

Auditing `phase-4b-speed-plan.md`, `backend/Dockerfile.worker-native`, `native/src/`, `scripts/build-wasm-ncnn.sh`, and `scripts/patches/` uncovered **7 concrete, high-ROI gaps** that require **zero model retraining**:

### Gap A — Native CPU Server (`swimmable-server`) Is Missing All Phase 3–4B Wins
- **What we found:** [server.cpp](../../native/src/server.cpp#L40-L43) still pins the old 228-layer unfused FP32 `pinned-001` models (`seg ~236 ms`, where `convrelu_0` = `39.4 ms`, `cat_0` = `27.3 ms`, `reshape` = `33.8 ms`, `permute` = `17.7 ms`, `attention` = `43.4 ms`).
- [Dockerfile.worker-native](../../backend/Dockerfile.worker-native#L6-L28) builds `ncnn` **without** [ncnn-mha-low-heads-mt.patch](../../scripts/patches/ncnn-mha-low-heads-mt.patch), and [CMakeLists.txt](../../native/CMakeLists.txt#L36-L38) compiles `swimmable_models` **without `-fopenmp` or `-mavx2 -mfma`**.
- [mask_layers.h](../../native/src/mask_layers.h#L5-L7) only has `#ifdef __wasm_simd128__` intrinsics—**zero AVX2/FMA paths** for x86! On the server, `FusedTiledDecodeHead`, `ConvDW3x3GELU_HWC`, `SRConvLN_HWC`, and `SEBlockSwish` fall back to scalar C++.
- [models.h](../../native/src/models.h#L8) hardcodes `num_threads = 4` on a 6-physical-core (`i7-8750H`) CPU.
- **Expected impact:** **−100 to −140 ms** on server JPEG (`296 ms → ~155–190 ms`) and **−60 to −80 MiB** server Peak RSS (`201 → ~120–140 MiB`), with exact parity.

### Gap B — 33 Unfused `Swish` Layers Still Remain in `regressor_fast_v2.2` (Wasm + Server)
- **What we found:** Track 4.14 implemented `SEBlockSwish` (`×16`), but inspecting `.private/native-conversion/pinned-002-fp16/regressor_fast_v2.2.ncnn.param` shows **33 standalone `Swish` layers** immediately following `Convolution` / `ConvolutionDepthWise` layers.
- `ncnn`'s [fused_activation.h](../../.private/native-tools/ncnn/src/layer/fused_activation.h#L10-L64) and `x86_activation.h` natively fuse `activation_type = 1..6` (`ReLU`, `LeakyReLU`, `Clip`, `Sigmoid`, `Mish`, `HardSwish`), **skipping `Swish` (`v / (1 + exp(-v))`)**.
- **Fix:** Add `case 7` (`Swish`, reusing `ncnn`'s existing `exp_ps`/`exp256_ps` from `case 4` `Sigmoid`) in `fused_activation.h` + `x86_activation.h` (~15 lines), then fold the 33 `Swish` layers into `9=7` in `regressor_fast_v2.2.ncnn.param` (`120 → 87` layers, `.bin` unchanged).
- **Expected impact:** Eliminates 33 full-tensor memory passes & 33 OpenMP barriers (**−5 to −12 ms** Wasm MT / **−10 to −18 ms** ST, **0 B** RAM, exact parity).

### Gap C — Incomplete Track 4.17: Scalar JPEG IDCT, Unfused Streaming Resize & Cache-Thrashing Portrait Transpose (Wasm)
- **What we found:** [jpeg-wasm-simd128.patch](../../scripts/patches/jpeg-wasm-simd128.patch) only vectorized `ycc_rgb_convert` and `h2v2_fancy_upsample` (cutting decode `132 → 105.8 ms`). Two major pieces from the Track 4.17 plan were never implemented:
  1. **SIMD128 `jpeg_idct_islow` (`jidctint.c`):** Still 100% scalar C in `libjpeg-turbo` (`-DWITH_SIMD=OFF`). Porting the exact fixed-point 8×8 integer IDCT to Wasm SIMD128 (mirroring `libjpeg-turbo`'s SSE2 `jidctint` algorithm) is bit-for-bit exact and targets the #1 remaining math hot loop in `105.8 ms` decode (**est. −20 to −35 ms**, `0 B` RAM).
  2. **Streaming `resize_area_u8` inside the 32-row JPEG decode tile loop:** Currently `jpeg_lean.cpp` writes a full 36 MB 12MP RGB buffer, then `resize_lean.cpp` reads all 36 MB back from cold RAM (`~19 ms` MT / `~45 ms` ST). Accumulating the `448×448` area-resize directly while each 32-row decode tile is hot in L2 cache saves a full 36 MB memory pass (**est. −12 to −25 ms** MT / **−25 to −40 ms** ST, `0 B` RAM).
  3. **Cache-blocked EXIF transpose (`orient >= 5`):** [jpeg_lean.cpp](../../native/src/jpeg_lean.cpp#L131-L142) iterates `for (x) for (i < 32)` striding by `src_step` (~12 KB) on every pixel—classic L1/TLB thrash on portrait iPhone photos. Blocking into 8×8/16×16 tiles eliminates cache misses (**est. −4 to −8 ms** on portrait JPEGs).

### Gap D — `ncnn` `simpleomp` Barrier Overhead in Wasm (`Atomics.wait` on Every Layer)
- **What we found:** Inspecting `.private/native-tools/ncnn/src/simpleomp.cpp` (`L135-170`, `L544-578`) shows every `#pragma omp parallel for` acquires a mutex, calls `condition.signal()` per worker, and blocks on `finish_condition.wait(finish_lock)`.
- In Wasm pthreads, `condition.wait` invokes `memory.atomic.wait32` (`Atomics.wait`), crossing into the host/browser scheduler (~20–80 µs per barrier). Across ~150–250 parallel regions per inference, that adds **~5–20 ms of pure sync overhead** (and worse jitter on iOS WebKit).
- **Fix (industry standard in XNNPACK `pthreadpool`, ONNX Runtime, `llama.cpp`):**
  1. Replace immediate `condition.wait` with a **hybrid spin-then-sleep** atomic barrier (e.g., spin 500–2,000 iterations before sleeping on `Atomics.wait`), capped so it never burns idle battery between frames.
  2. Add a **minimum work threshold** so tiny layers (`BinaryOp`, small `LayerNorm`, small `SEBlockSwish` channels) run 1T inline without waking 3 worker threads.
- **Expected impact:** **−5 to −18 ms** Wasm MT (0 B RAM, exact parity).

### Gap E — Legacy JS-Trampoline `-fexceptions` in Wasm Build
- **What we found:** [build-wasm-ncnn.sh](../../scripts/build-wasm-ncnn.sh#L163) compiles with `-fexceptions` (Emscripten's legacy JS `invoke_*` try/catch emulation), which bloats `.wasm`, inserts JS-Wasm boundary wrappers, and inhibits LLVM loop vectorization and `wasm-opt` inlining.
- **Fix:** Switch to **`-fwasm-exceptions`** (natively supported in Chrome 95+, Firefox 100+, **iOS Safari 15.2+**, Node 17+)—or replace `throw` in `models.cpp`/`wasm_api.cpp` with error codes and compile with **`-fno-exceptions`**!
- **Expected impact:** **−3 to −8%** code size + faster cold compile + **−2 to −8 ms** in C++ hot paths (`mask_layers.h`, `resize_lean.cpp`, `jpeg_lean.cpp`).

### Gap F — Residual `BinaryOp + LayerNorm` Fusion in SegFormer (Wasm + Server)
- **What we found:** `segformer_b0_step1_448.ncnn.param` still has **16 `BinaryOp` (residual adds)** and **24 `LayerNorm`** layers (each `Add` is immediately followed by a `LayerNorm` on large `12,544×32` / `3,136×64` tensors).
- **Fix:** Fuse `ResidualAdd + LayerNorm` into a single SIMD128/AVX2 in-place custom layer (`AddLayerNorm_HWC`, `137 → 121` layers, `.bin` unchanged), cutting memory traffic on those 16 stages in half—standard in ONNX Runtime / FasterTransformer.
- **Expected impact:** **−6 to −14 ms** Wasm MT / **−12 to −22 ms** ST, **0 B** RAM, exact parity.

### Gap G — Server HEIC Decode Uses `libde265` Instead of `ffmpegdec`
- **What we found:** [heif.cpp](../../native/src/heif.cpp#L36-L39) defaults to `libde265` (`~186 ms` median HEIC decode), even though [Dockerfile.worker-native](../../backend/Dockerfile.worker-native#L33) already installs `libheif-plugin-ffmpegdec` (`SWIMMABLE_HEIF_DECODER=ffmpeg`).
- **Why it matters:** FFmpeg's `libavcodec` HEVC decoder has substantially more aggressive AVX2 assembly than `libde265` (and can optionally offload to NVDEC on this host's GTX 1050 or Intel VA-API if ever enabled).
- **Action:** Benchmark `SWIMMABLE_HEIF_DECODER=ffmpeg` on all 8 HEIC fixtures locally (verify exact RGB parity + RSS vs `libde265`).

---

## 3. Online & Community Research Findings (Multi-Angle)

### 3.1 Training-Free Model Speedup: **SegFormer++ (Token Merging)**
- **Source:** *Segformer++: Efficient Token-Merging Strategies for High-Resolution Semantic Segmentation* ([arXiv:2405.14467](https://arxiv.org/abs/2405.14467), [`KieDani/SegformerPlusPlus`](https://github.com/KieDani/SegformerPlusPlus)).
- **How it works:** Merges redundant spatial tokens inside early SegFormer encoder stages (where `12,544` tokens dominate self-attention) and unmerges for the decoder—**works plug-and-play without retraining**, achieving up to **61% speedup** on Cityscapes with minimal mIoU drop.
- **Key variant for `ncnn`:** While bipartite soft-matching ToMe uses dynamic gather/scatter (awkward in static `ncnn` graphs), **`Segformer++2x2` / static strided token merging** uses fixed 2×2 neighborhood pooling/unpooling that maps cleanly to static `ncnn` / Wasm SIMD128 layers!
- **Local test plan:** Prototype `Segformer++` (`HQ` and `2x2` configs) in Python against our 13-JPEG + HEIC parity fixtures first; only port to `ncnn` if `max |ΔScore| ≤ 0.01` and `100% no_water` hold.

### 3.2 CPU Server Runtime Comparison (Intel AVX2 + FMA)
| Runtime | x86 AVX2 Latency | Peak RSS / Footprint | Parity & Ops | Verdict for This Server |
| --- | --- | --- | --- | --- |
| **Upgraded `ncnn` (AVX2 + `pinned-002-fp16` + 6T)** | **~140–180 ms** JPEG (est.) | **~120–140 MiB** (Lowest) | Exact match to Wasm PWA | **Best first step** (unified codebase with PWA, lowest RAM) |
| **OpenVINO CPU (or ORT + OpenVINO EP)** | **Lowest raw latency** (global graph fusion + Intel microarch JIT) | **~350–600 MiB** (Higher runtime overhead) | Native ONNX (`O3` fusion) | **Benchmark locally** if server RAM budget allows >350 MiB and raw latency is top priority |
| **ONNX Runtime CPU (`O3` + oneDNN)** | Fast (auto-fuses `Conv+BN`, `Add+LN`, MHA) | `~300–500 MiB` | Already in repo (`INFERENCE_RUNTIME=onnx`) | Good baseline comparison vs upgraded `ncnn` |
| **XNNPACK (standalone / LiteRT)** | Very fast on pure CNNs (`MobileOne`/`MobileNetV4`) | Very low | Best for Option A/B CNNs (not SegFormer ViT) | Revisit when Option A/B CNN models land |

**Server-Specific Systems Tuning (Free Wins, 0 Model Changes):**
- **OpenMP tuning:** Benchmark `OMP_PROC_BIND=close`, `OMP_PLACES=cores`, `GOMP_SPINCOUNT=300000`, and `num_threads=6` (matching 6 physical cores on `i7-8750H`, avoiding HT contention).
- **Compiler PGO (Profile-Guided Optimization):** Compile `swimmable-server` + `libncnn.a` with `-march=native -O3 -fprofile-generate` → run 13 JPEGs + 8 HEICs → rebuild with `-fprofile-use` (**est. 5–12% free speedup** on native x86).
- **Avoid per-request `malloc_trim(0)` on hot path** (or run it only when idle > 2 s) if latency spikes appear, keeping `MALLOC_ARENA_MAX=1`.

### 3.3 Browser & iOS Safari PWA Landscape (2025–2026)
- **WebGPU on iOS Safari (Safari 26):** Enabled by default, but WebKit's `com.apple.WebKit.GPU` process still suffers from **texture-view/command-encoder GC leaks** and strict Metal storage buffer caps that trigger **iOS Jetsam kills** under sustained ML loops—confirming our Phase 1–4 choice to keep **`ncnn` Wasm (`rsimd` MT + ST fallback)** as the primary iOS PWA engine. WebGPU is only worth revisiting *after* a tiny `≤ 4 MB` Option A CNN exists and only with strict `GPUBuffer`/`GPUBindGroup` pooling.
- **WebNN on iOS Safari:** CoreML backend remains disabled/heavily sandboxed by default in WebKit—not production-ready for iOS PWAs.
- **Live Camera Pixel Extraction (`OffscreenCanvas.getImageData` vs `VideoFrame.copyTo`):**
  - On iOS Safari, `ctx.getImageData()` triggers a synchronous **GPU-to-CPU readback** (`10–25 ms` per frame on mobile!).
  - **`VideoFrame.copyTo(preAllocatedBuffer)`** (WebCodecs, Safari 16.4+ / 26+) writes raw pixel planes directly into a reusable `Uint8Array` without DOM/2D-canvas state or `ImageData` GC churn. Worth prototyping behind feature detection once camera testing resumes (and fixing the `448×448` aspect-ratio stretch logged in `worker-audit-report.md`).
- **XNNPACK Wasm SIMD128 (`pthreadpool`):** When the training pipeline delivers Option A/B pure CNNs (`MobileOne-S0` / `MobileNetV4`), XNNPACK Wasm SIMD128 + Relaxed SIMD is the only runtime that regularly matches or beats `ncnn` Wasm on pure CNNs thanks to `pthreadpool`'s low-overhead sync and V8-tuned microkernels.

### 3.4 Next-Gen Ultra-Fast CPU / Wasm Vision Architectures (2024–2026)
When executing [model-pipeline-redesign-brief.md](model-pipeline-redesign-brief.md), community CPU benchmarks highlight strong candidates beyond `MobileOne-S0`:

| Architecture | Key Mechanism | Published Mobile CPU Latency | Fit for `ncnn` Wasm FP16/FP32 |
| --- | --- | --- | --- |
| **MobileOne-S0** | Re-parameterized branchless `3×3`/`1×1` convs | `~1 ms` cls (ARM CPU) | **Excellent** (pure `Conv`+`ReLU`, zero custom layers) |
| **MobileNetV4-Conv-S** (2024) | Universal Inverted Bottleneck (UIB), NAS for CPU | `~2.4 ms` cls (Pixel 6 CPU, 0.2G MACs) | **Excellent** (pure CNN variant, `ReLU`/`ReLU6`) |
| **RepViT-M1.1** (2024) | Re-parameterized CNN with ViT macro-design | `4.9 ms` ADE20K `512×512` seg (CoreML/ARM) | **Very Good** (replace GELU→ReLU for `ncnn` fusion) |
| **SeaFormer-Tiny** (2023–24) | Squeeze-enhanced Axial Attention | `22 ms` FP16 / `40 ms` FP32 seg (ARM CPU) | **Good** if global horizon context is needed |
| **PIDNet-S** | 3-branch (detail/context/boundary) pure CNN | Real-time Cityscapes on CPU/edge | **Very Good** for sharp shoreline/wave boundaries |
| **StarNet** (2024) | Element-wise "star" multiplication blocks | Ultra-low FLOPs/latency on CPU | **Good** (simple DWConv + `1×1` + Mul) |

> [!TIP]
> **Precision Rule:** Keep **FP16 weight storage + FP32/Relaxed-SIMD FMA compute** for Wasm/iOS PWA (`ncnn` INT8 is 25–35% slower on Wasm SIMD128). Export **INT8-QAT** *only* as a separate x86 server optimization if migrating to AVX-VNNI hardware or OpenVINO.

---

## 4. Prioritized Local Experiment Ladder (Testable Now on This Machine)

Ordered by **speedup per unit effort**, with strict RAM (`≤` baseline) and parity (`max |ΔScore| ≤ 0.01`, `100% no_water`) gates:

| Priority | Track | Target | Est. Latency Gain | RAM Impact | Effort |
| :---: | --- | --- | --- | --- | --- |
| **P1** | **Backport `pinned-002-fp16` + `ncnn-mha-low-heads-mt.patch` + AVX2/FMA `mask_layers.h` + `-fopenmp` + 6T to `swimmable-server`** | CPU Server | **−100 to −140 ms** JPEG (`296 → ~160 ms`) | **−60 to −80 MiB** RSS | Low–Med |
| **P2** | **Fuse 33 `Conv/DW + Swish` (`activation_type=7`) in `ncnn` `fused_activation.h` / `x86_activation.h`** | Wasm + Server | **−5 to −18 ms** (Reg −15–20%) | `0 B` | Low |
| **P3** | **Wasm SIMD128 `jpeg_idct_islow` + streaming `resize_area_u8` in 32-row tile + blocked EXIF transpose** | Wasm (JPEG) | **−35 to −65 ms** 12MP JPEG (`358 → ~295–320 ms`) | `0 B` (or lower) | Medium |
| **P4** | **Switch Wasm build from `-fexceptions` to `-fwasm-exceptions` (or `-fno-exceptions`)** | Wasm (All) | **−2 to −8 ms** + smaller `.wasm` | Slightly lower | Very Low |
| **P5** | **`simpleomp` hybrid spin-then-sleep barrier + tiny-loop 1T cutoff** | Wasm MT (All) | **−5 to −18 ms** MT | `0 B` | Medium |
| **P6** | **Fuse 16 `ResidualAdd + LayerNorm` (`AddLayerNorm_HWC`) in SegFormer** | Wasm + Server | **−6 to −22 ms** | `0 B` | Medium |
| **P7** | **Benchmark `SWIMMABLE_HEIF_DECODER=ffmpeg` + PGO (`-fprofile-use`) + `OMP_PROC_BIND=close` on server** | CPU Server | **−30 to −80 ms** HEIC · **−5–12%** all | Verify `≤` baseline | Very Low |
| **P8** | **Prototype training-free `SegFormer++` (`2x2` static token merging) in Python on 13-JPEG + HEIC fixtures** | Wasm + Server | **−40 to −80 ms** Seg (if parity holds!) | Slightly lower | Medium |
| **P9** | **Benchmark OpenVINO CPU (or ORT+OpenVINO EP) vs upgraded `ncnn` on i7-8750H** | CPU Server | Potential extra **−20 to −40 ms** | Higher RSS (check gate) | Low |
| **P10** | **Next-Gen Model Rollout (`MobileOne-S0` / `MobileNetV4-Conv-S` / `RepViT` per redesign brief)** | Wasm + Server | **5–10× faster** (`15–35 ms` Wasm / `3–8 ms` server) | **−50% to −70%** RAM | High (training repo) |

---

## 5. Recommended Next Step

Start locally with **P1 (Native CPU Server upgrade)** and **P2 + P4 (Wasm/Server `Swish` fusion + `-fwasm-exceptions`)**—all three are low-risk, zero-retraining, zero-RAM-regression changes that can be benchmarked cleanly on this i7-8750H machine in a single session, followed by **P3 (SIMD128 JPEG IDCT + streaming resize)** and **P5 (`simpleomp` spin-barrier)**.

---

## 6. Execution Log & Verified Results (2026-12-17)

### P1 — Native CPU Server Upgrade (`854c14b`)
- **Changes implemented:**
  - Added AVX2/FMA intrinsics and `elempack == 8` support to `FusedTiledDecodeHead`, `ConvDW3x3GELU_HWC`, `SRConvLN_HWC`, and `SEBlockSwish` in [mask_layers.h](../../native/src/mask_layers.h).
  - Added configurable `SWIMMABLE_ENABLE_AVX2` (default `ON` on x86_64) and OpenMP linking in [CMakeLists.txt](../../native/CMakeLists.txt).
  - Added `swimmable::default_num_threads()` with `SWIMMABLE_THREADS` env override in [models.cpp](../../native/src/models.cpp) and wired it into [server.cpp](../../native/src/server.cpp). Empirical sweep on i7-8750H showed **4T (`136.0 ms`)** outperformed **5T (`159.2 ms`)** and **6T (`152.9 ms`)** due to thermal/turbo + OpenMP sync overhead, so default host auto-detection clamps to `[1, 4]` (overridable via `SWIMMABLE_THREADS`).
  - Added `pinned-002-fp16` SHA-256 pinning alongside legacy `pinned-001` in [server.cpp](../../native/src/server.cpp) and generated `.private/native-conversion/pinned-002-fp16/manifest.json`.
  - Applied [ncnn-mha-low-heads-mt.patch](../../scripts/patches/ncnn-mha-low-heads-mt.patch) and `-DSWIMMABLE_ENABLE_AVX2` to [Dockerfile.worker-native](../../backend/Dockerfile.worker-native) and rebuilt native `ncnn`.
- **Measured impact (unloaded i7-8750H, `MALLOC_ARENA_MAX=1`):**
  - **Server 12MP JPEG (10 photos):** Median **`250.8 ms → 140.6 ms`** (**−110.2 ms / −43.9%**, best `135.6 ms`); Peak RSS (`VmHWM`) **`205.3 MiB → 125.3 MiB`** (**−80.0 MiB / −39.0%**).
  - **Server 12MP HEIC (5 runs):** Median **`399.2 ms → 283.7 ms`** (**−115.5 ms / −28.9%**); Peak RSS **`205.6 MiB`**.
  - **Verification:** `ctest` 2/2 passed; `100% no_water` agreement; `max |ΔScore| = 0.00141` (JPEG) and `0.00087` (HEIC), well within `≤ 0.01`.

### P2 — Fuse 33 `Conv/DW + Swish` Layers (`f56202a`)
- **Changes implemented:**
  - Added `activation_type = 7` (`Swish`) across `fused_activation.h`, `x86_activation.h` (SSE/AVX/AVX512), `convolution.cpp`, `convolutiondepthwise.cpp`, and `innerproduct.cpp` via reproducible patch [ncnn-fused-swish.patch](../../scripts/patches/ncnn-fused-swish.patch), wired into [Dockerfile.worker-native](../../backend/Dockerfile.worker-native) and [build-wasm-ncnn.sh](../../scripts/build-wasm-ncnn.sh).
  - Folded all 33 standalone `Swish` layers in `.private/native-conversion/pinned-002-fp16/regressor_fast_v2.2.ncnn.param` (`120 → 87` layers, `96` blobs, `.bin` unchanged) and updated pinned SHA-256 in `manifest.json` and [server.cpp](../../native/src/server.cpp).
- **Measured impact:**
  - **Native Server:** Bit-for-bit identical (`max |ΔScore| = 0.00000000` vs P1), `143.9 ms` median, `126.9 MiB` Peak RSS.
  - **Wasm MT 4T (`rsimd`):** `jpeg13AvgMs` **`357.9 → 351.8 ms`** (`jpegMedianMs` `342.9 ms`), `liveReal720Ms` **`243.3 → 237.0 ms`**, `jpeg13RegMs` **`58.1 → 57.4 ms`**, `jpegIter1HeapMiB` **`88.0 MiB`** (`0 B` growth), `maxScoreDiff` improved **`0.004022 → 0.003337`**.
  - **Wasm ST 1T (`rsimd`):** `jpegMedianMs` **`602.5 → 599.5 ms`**, `jpegIter1HeapMiB` **`85.3 → 85.2 MiB`**.

### P4 — Switch Wasm Build to Native `-fwasm-exceptions` (`196ecfb`, `frontend@a2cf83f`)
- **Changes implemented:**
  - Replaced legacy JS-trampoline `-fexceptions` with `-fwasm-exceptions` in [build-wasm-ncnn.sh](../../scripts/build-wasm-ncnn.sh) and rebuilt all 4 Wasm variants (`st`, `mt`, `st-rsimd`, `mt-rsimd`).
- **Measured impact (cumulative P2 + P4 vs Section 1 baseline):**
  - **Bundle sizes:** `ncnn-worker-mt-rsimd.js` **`40.7 → 31.0 KB`** (**−23.6%**); `ncnn-worker-st-rsimd.js` **`24.9 → 15.3 KB`** (**−38.8%**); `ncnn-worker-st-rsimd.wasm` **`−6.8 KB`**; `ncnn-worker-mt-rsimd.wasm` **`−2.5 KB`**.
  - **Wasm MT 4T (`rsimd`):** `jpeg13AvgMs` **`357.9 → 350.2 ms`** (**−7.7 ms**), `jpeg13RegMs` **`58.1 → 56.6 ms`**, `liveReal720Ms` **`243.3 → 231.2 ms`** (**−12.1 ms**, `4.11 → 4.33 FPS`), `liveJit12Ms` **`115.9 ms`**, `jpegIter1HeapMiB` **`88.0 MiB`** (`0 B` growth).
  - **Wasm ST 1T (`rsimd`):** `liveReal720Ms` **`473.5 ms`**, `jpegIter1HeapMiB` **`85.2 MiB`** (`0 B` growth).
  - **Verification:** `node scripts/test-wasm-ncnn-parity.mjs --rsimd` and standard `simd` both passed (`maxScoreDiff = 0.003337` / `0.003746`, `noWaterOk: true`, `0 B` heap growth).

| Track | Status | Commit | Key Measured Gain | Memory / Parity |
| :---: | :---: | --- | --- | --- |
| **P1** | Done | `854c14b` | Server JPEG **`250.8 → 140.6 ms`** (−43.9%) · HEIC **`399.2 → 283.7 ms`** (−28.9%) | **−80.0 MiB** RSS (`125.3 MiB`) · `max |Δ| 0.0014` |
| **P2** | Done | `f56202a` | Regressor `120 → 87` layers · Wasm MT JPEG `−6.1 ms`, Live `−6.3 ms` | `0 B` growth · `max |Δ| 0.0033` (0.0000 native) |
| **P4** | Done | `196ecfb` | Wasm JS **`−24% to −39%`** · Wasm MT Live **`243.3 → 231.2 ms`** (−12.1 ms cum.) | `0 B` growth · All parity suites passed |
| **P3, P5–P10** | Pending | — | Next up: P3 (SIMD128 JPEG IDCT + streaming resize) & P5 (`simpleomp` spin-barrier) | — |
