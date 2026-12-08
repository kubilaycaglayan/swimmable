# Memory measurements in server

Measured: 2026-12-08, 16:22 UTC.

## Machine

| Component | Details |
| --- | --- |
| CPU | Intel Core i7-8750H @ 2.20 GHz; 6 cores, 12 logical CPUs |
| System RAM | 30.69 GiB |
| GPU | NVIDIA GeForce GTX 1050; 4,096 MiB VRAM |
| NVIDIA driver | 580.196.07 |
| OS | Ubuntu 26.04.1 LTS; Linux 7.0.0-44-generic; x86_64 |
| Container runtime | Python 3.14.10; ONNX Runtime GPU 1.26.0 |

## Measurement

- Production fast-v2.2 CUDA pipeline, four inference threads, diagnostic image writes enabled.
- Input: `IMG_7792.HEIC`, 3024 × 4032 pixels, 665,474 bytes.
- Ten predictions using reused model sessions; all returned waviness **0.572122**.
- RAM is the isolated inference process's RSS, including resident shared mappings. It excludes other services, the sampler, supervisor, and GPU VRAM; it is **not total system RAM**.
- RAM sampling: median **1.11 ms**, p99 **1.50 ms**, maximum gap **4.03 ms**.
- CPU: approximately 50 ms windows from 10 ms accounting ticks; **100% = one logical CPU**. Peaks shorter than the sampling windows may be missed.

## Results

| Phase | Duration | CPU average | CPU peak, ~50 ms | Peak RAM | RAM after idle |
| --- | ---: | ---: | ---: | ---: | ---: |
| Startup and warm-up | 4,500 ms | 149% | 1,149% | 1,034 MiB | 1,034 MiB |
| Prediction 1 | 439 ms | 150% | 356% | 1,240 MiB | 1,094 MiB |
| Prediction 2 | 346 ms | 159% | 376% | 1,264 MiB | 1,077 MiB |
| Prediction 3 | 361 ms | 147% | 379% | 1,283 MiB | 1,096 MiB |
| Prediction 4 | 340 ms | 141% | 334% | 1,301 MiB | 1,114 MiB |
| Prediction 5 | 350 ms | 151% | 398% | 1,318 MiB | 1,131 MiB |
| Prediction 6 | 373 ms | 145% | 336% | 1,318 MiB | 1,131 MiB |
| Prediction 7 | 375 ms | 160% | 380% | 1,336 MiB | 1,149 MiB |
| Prediction 8 | 357 ms | 140% | 334% | 1,336 MiB | 1,149 MiB |
| Prediction 9 | 346 ms | 144% | 374% | 1,353 MiB | 1,166 MiB |
| Prediction 10 | 357 ms | 143% | 315% | 1,353 MiB | 1,166 MiB |

Idle periods were one second between predictions and 30 seconds after prediction 10.

**Peak RSS: 1,353 MiB.** Final idle RSS remained **1,166 MiB**, approximately **133 MiB above the warmed baseline**. This run establishes memory retention, not its cause. Median prediction duration: **357 ms**.

The separate sampler averaged **46% of one CPU core**, excluded from the table. Instrumentation may affect timings.

## Reproduction and artifacts

Run `bash scripts/measure-server-resources.sh` from the repository root.

Original artifacts: `.private/experiments/server-resources-20261208T162237Z/` (`summary.json`, `samples.csv`, `cpu-50ms.csv`, `events.jsonl`, `timeline.png`, and `host-metadata.json`).

## Follow-up benchmarks before the native rewrite (2026-12-08)

These follow-ups use the same machine, photo, model files, four ONNX intra-op
threads and four OpenCV threads. Both models are used: the 448 × 448 water
segmenter and the 224 × 224 waviness regressor. Diagnostic image writes are
included unless explicitly disabled. All RAM figures below are inference-process
RSS in MiB, excluding GPU VRAM and the supervisor/sampler. Production inference
code and configuration were not changed by these experiments.

Small machine-readable results are preserved in
[benchmarks/2026-12-08](benchmarks/2026-12-08/metadata.json), including exact worker
image, source, model and input hashes. Large captures and HTML reports remain in
the private artifact directories listed below.

### CPU versus CUDA: ten repeated predictions

Fresh isolated containers used the production worker image and the existing
`InferenceService` supervisor/child process. Sessions were reused for ten
predictions, with one second idle between photos and five seconds final idle.
CPU means explicit CPU execution in the existing GPU-capable package/image;
a separately installed CPU-only distribution was not tested. CPU mode does not
call the pipeline's CUDA preload/initialization branch.

| Measurement | CUDA | CPU |
| --- | ---: | ---: |
| Startup and warm-up | 4,444 ms | 2,929 ms |
| Warmed RSS | 1,033.79 MiB | 458.96 MiB |
| Peak RSS | 1,334.41 MiB | 975.43 MiB |
| Final idle RSS | 1,147.54 MiB | 789.70 MiB |
| Final idle minus warmed RSS | 113.75 MiB | 330.74 MiB |
| Median prediction duration | 375.96 ms | 444.64 ms |
| Waviness, every prediction | 0.5721219778060913 | 0.5721226334571838 |

CPU reduced peak RSS by **358.98 MiB (26.9%)**, with **18.3% greater median
prediction duration**. Score difference was approximately 0.000000656. RAM
sampling median was 1.10 ms in each run; maximum gap was 4.03 ms on CPU and
4.06 ms on CUDA. Timings include preprocessing, inference, diagnostics and IPC;
the separate sampler can affect timing.

Results: [cpu-vs-cuda.json](benchmarks/2026-12-08/cpu-vs-cuda.json).
Artifacts and executable runner:
`.private/experiments/cpu-vs-cuda-20261208/` (`run.py`, `summarize.py`, and each
device's `summary.json`, `events.jsonl`, `samples.csv`, `cpu-50ms.csv`, `run.log`).
Run `python .private/experiments/cpu-vs-cuda-20261208/run.py` only after choosing a
new output directory in the runner; existing runs must not be overwritten.

### CPU plateau: 60 seconds of repeated predictions

The same supervised CPU pipeline completed **121 successful predictions in
60.09 seconds**, followed by five seconds idle. The timed interval excludes
startup. A 50 ms observation gap followed each prediction, rather than the
one-second gaps in the ten-prediction comparison. The same photo was repeated;
this is not a varied-photo stress test. No allocator tuning, explicit garbage
collection or image-lifecycle prototype was applied.

| Elapsed workload time | RSS after latest completed prediction |
| --- | ---: |
| 10 seconds | 783.66 MiB |
| 20 seconds | 801.16 MiB |
| 30 seconds | 801.35 MiB |
| 40 seconds | 801.71 MiB |
| 50 seconds | 801.71 MiB |
| 60 seconds (prediction 121 at 60.04 s) | 801.72 MiB |

**Peak RSS: 987.44 MiB. Final idle RSS: 801.72 MiB.** Warmed RSS was
458.51 MiB, making retained RSS approximately 343.21 MiB above warm-up.
All predictions returned 0.5721226334571838. Idle RSS increased by less than
0.02 MiB across the final 20 seconds, supporting a plateau for this input and
run length. This does not prove that other inputs or longer runs cannot grow.

Results, including every prediction's idle RSS:
[cpu-plateau-60s.json](benchmarks/2026-12-08/cpu-plateau-60s.json).
Artifacts and private deadline-based harness:
`.private/experiments/cpu-plateau-60s-20261208/` (`measure.py`, `run.py`,
`analyze.py`, and `cpu/` with raw samples, events and summary).
The runner needs a fresh output directory for reproduction.

### Native allocation profiling and isolated CUDA prototypes

Memray **1.21.0**, with native stack tracking, profiled `load_runtime()` and
`predict_photo()` directly in a disposable container from the production image.
A separate post-warm-up capture measured **184.58 MiB peak tracked allocations**
and **1.45 MiB still tracked after 30 predictions and garbage collection**.
At the prediction allocation peak, dominant buffers included:

| Allocation path | Tracked allocation |
| --- | ---: |
| Decoded full-resolution Pillow image | 46.51 MiB |
| Pillow RGB image copy | 46.51 MiB |
| Pillow-to-NumPy pixel bytes | 34.88 MiB |
| Diagnostic crop Pillow image | 27.42 MiB |
| Diagnostic crop contiguous pixel bytes | 20.57 MiB |

Tracked allocations are not equivalent to RSS. In particular, startup captures
include large native virtual reservations (roughly 9.6 GiB tracked at peak),
which must not be described as resident RAM or GPU VRAM. Native symbols are
incomplete in shipped binaries. The low tracked retained allocation count is
consistent with allocator/native-cache retention, but does not fully attribute
all residual RSS or prove the absence of leaks.

The following separate probes ran **without Memray overhead**, calling inference
functions directly in fresh processes. They are a different harness from the
supervised comparisons above. Startup import order and JIT cache state also
differ, so compare within this table rather than mixing baselines.

| CUDA variant | Predictions | Peak RSS | RSS after GC, before trim | Median prediction |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 30 | 1,332.75 MiB | 1,147.44 MiB | 343.04 ms |
| Earlier Pillow buffer cleanup | 30 | 1,261.80 MiB | 1,141.64 MiB | 346.74 ms |
| `MALLOC_ARENA_MAX=2` | 30 | 1,198.05 MiB | 1,008.09 MiB | 346.54 ms |
| Both combined | 100 | 1,143.70 MiB | 1,020.98 MiB | 335.75 ms |
| Disable ONNX CPU arena | 30 | 1,341.02 MiB | 1,155.98 MiB | 343.04 ms |
| CUDA convolution search `HEURISTIC` | 30 | 1,328.18 MiB | 1,141.90 MiB | 336.01 ms |
| Disable diagnostics | 30 | 1,318.76 MiB | 1,145.02 MiB | 299.66 ms |

Earlier cleanup used EXIF transpose in place, explicitly closed the opened
Pillow image after RGB conversion, and closed the RGB image after NumPy
conversion. These changes exist only in the private prototype. Every variant
produced the same waviness and byte-identical final model-input JPEG for this
photo (SHA-256 `25611a5dee08e47160ab2b109b4660f2f9e5eefc7e3683376413a641846ceef1`).
Other formats and EXIF orientations have not been validated for the prototype.

The combined prototype reduced peak RSS by **189.05 MiB (14.2%)** versus this
baseline. `gc.collect()` alone did not materially reduce RSS, and subsequent
`malloc_trim(0)` reclaimed only 6.41 MiB in the baseline. Limiting allocator
arenas produced substantially larger savings. Disabling the ONNX CPU arena or
changing convolution search did not materially improve RAM here.

Results: [cuda-memory-prototypes.json](benchmarks/2026-12-08/cuda-memory-prototypes.json).
Artifacts: `.private/experiments/memray-20261208/`, including `profile.py`,
`probe.py`, `analyze.py`, `findings.json`, `packages.txt`, source snapshots,
`mappings.txt`, captures and allocation summaries. Interactive reports:
`steady-diag1/temporal.html`, `steady-diag1/retained.html`, and
`full-diag1/peak.html`. The disposable profiling container was removed.

### Baseline for the proposed native inference rewrite

The proposed scope is a C++ inference worker using ncnn, a C++ port of crop
selection, conversion of both existing ONNX model files, and a small backend
integration to call the native worker. The API, database and frontend need no
architectural rewrite for this approach. Model conversion compatibility,
accuracy and memory savings have **not** been established. Quantization is a
separate potential step; neither conversion nor quantization has been performed.

First establish that both models convert and run on identical input tensors,
then compare their outputs against ONNX before porting the entire preprocessing
pipeline. Subsequent end-to-end comparisons must include HEIC decoding, EXIF
orientation, selected crops, JPEG preprocessing, scores and error behavior.
Measure cold/warm RSS, prediction peaks, latency and a repeated-input run of at
least 60 seconds under comparable diagnostic and thread settings. A native
pipeline below **100 MiB peak RSS** is the desired target, **not a measured or
guaranteed outcome**. If that target proves infeasible with the current models,
report the measured constraint before changing accuracy or model behavior.
