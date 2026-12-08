# Local-machine inference rewrite plan

## Objective and order

Deliver reproducible native inference on this machine (Linux x86_64), using
the existing photos and trained models, then integrate the native worker with
the backend. Apply [the migration constraints](constrains.md) to this target.

This document is a plan, not evidence that conversion or the memory target has
already succeeded. No retraining or quantization is included in the initial port.

## Scope and findings from the codebase

Keep C++ and ncnn as the implementation direction. This work plans the native
Linux inference core and its Python worker integration; it does not implement
the rewrite or plan the installed-PWA rewrite. Keep
[pwa-rewrite-plan.md](pwa-rewrite-plan.md) as context: avoid coupling the core to
Python, the database or Linux process supervision. Design the core for later
reuse by the installed iOS PWA, even if that requires refactoring the current
PWA. Isolate codecs, file I/O, threading and process supervision behind adapters;
document a plausible WebAssembly integration path and known portability risks.
Actual Wasm integration, browser codec implementation and iOS device validation
remain in the separate PWA rewrite.

Inspected repository sources on December 8, 2026:

| Source | Consequence for this rewrite |
| --- | --- |
| `backend/inference_service.py` | CPU reference must explicitly select `cpu`; production defaults to CUDA with CPU fallback. Both graphs warm before readiness. |
| `backend/crop_selector.py` | Preserve int64 summed-area tables, float64 ranking calculations and round-to-even, including the final coordinate tie-breaks. The backend passes an all-zero black mask. |
| `backend/worker.py` | Keep one-at-a-time durable jobs, advisory locking, interrupted-job recovery, saved input paths, version labels and score revisions. Diagnostics are enabled on every backend prediction. |
| `backend/api.py` | Uploads allow up to 20 MiB encoded data and reject readable image dimensions above 50,000,000 pixels. The format mapping includes more than JPEG/PNG/HEIF; inventory actual decoder support before choosing native codecs. |
| `compose.yaml`, `backend/Dockerfile.worker`, `backend/requirements-worker.txt` | Models currently mount read-only from private storage; the worker image includes Python ONNX/CUDA and OpenCV dependencies. Native packaging and rollback need explicit dependency profiles. |
| `tests/integration_inference_worker.py`, `tests/integration_recovery.py` | Existing tests cover job persistence with fake inference and database recovery, respectively. Neither proves native execution, numerical parity or subprocess timeout/restart behavior. |
| `tests/test_inference_image_lifetime.py` | Existing coverage checks release of a full-resolution Pillow image before segmentation; native buffer ownership needs its own allocation evidence. |

The two `prediction-model/*.onnx` files in this checkout are 133-byte Git LFS
pointers, not executable graphs. Actual files in `.private/model-fast-v2.2/`
were hashed during this review and match the deployed hashes below. Use verified
private binaries or materialized LFS objects for conversion; never resolve a
model by filename alone. Historical corpus counts below are retained baseline
claims; step 1 must regenerate the inventory rather than assuming they remain
current. No native conversion, parity or memory result is established here.

### Investigate large-image memory costs early

Aim for 100 MiB peak RSS and get as close as practical while preserving prediction
behavior and supported inputs. This is a moving optimization target, not a hard
acceptance cutoff. Report measured distance from the target and remaining
reduction opportunities; exceeding it does not by itself block the rewrite.
This clarification takes precedence over earlier hard-cutoff language in related
plans and benchmark documents.

A 50,000,000-pixel RGB8 image alone occupies 150,000,000 bytes (143.05 MiB),
so the current upload ceiling can exceed the target before models and codecs
are counted. Measure this cost early. Start with at most one owned full-resolution
RGB frame and bounded scratch buffers; investigate scanline/tile decoding or a
file-backed intermediate where measurements justify the complexity. Preserve
source pixels, EXIF transforms and interpolation semantics. Include codec
internals and resident file-backed pages in measurements; disk backing alone
is not proof of lower RSS.

Do not lower the upload ceiling, remove formats or silently downsample to reach
the target. If exact bounded decoding/resampling is impractical, retain correct
behavior, document the measured cost and prioritize other reductions. Large-image
memory above the target is an optimization finding, not a prerequisite failure
that prevents the full port.

## Current deployed model and historical baseline

Verified on December 8, 2026 against the running application configuration and
stored prediction history. The backend is configured for this fast-v2.2 model pair:

| Artifact | SHA-256 |
| --- | --- |
| Regressor | `a1a8f65500d88debe2980c900ccc55b2b8b6d46f6492d3b3ddf2a6b7ad3eb8e4` |
| Water segmenter | `96410800203e3f19b7dab26980ea6413f6f9369bb868e23bfa7f14eca6681fda` |

The application adopted this regressor in commit `a01c6d5` on November 2, 2026
at 12:46:39 UTC. The historical prediction records below are backend results.

- **Primary baseline: 91 successful predictions** with model version
  `fast-v2.2:a1a8f655` and preprocessing version
  `fast-v2.2-coordinate:96410800`, completed between November 2 and November 29,
  2026. Every record has an available original photo and saved model-input JPEG.
  Preserve each stored full-precision waviness result as its expected output.
- **Error baseline: one retained original with a recorded `no_water` failure.**
  The failure record does not identify model/preprocessing versions; rerun it
  with the pinned reference before treating it as a version-specific fixture.
- **Legacy history: 52 successful predictions**, comprising 25 v19 and 27 v16
  results. Keep these outside the primary parity baseline because their model
  and preprocessing versions differ.
- All 144 historical originals are present and their SHA-256 hashes match the
  database records. All 91 primary-baseline model-input JPEGs are present.

Use the joined original-photo/prediction records as the starting fixture set
for step 1. Compare the native rewrite against these stored results and a fresh
CPU reference run; report any reference-versus-history drift separately rather
than overwriting the historical expected results. Add synthetic and error
fixtures where this real-photo corpus leaves gaps.

The deployed regressor is **older than the current Hugging Face release**.
The [Hub repository](https://huggingface.co/kubilaycaglayan/wave-regression)
publishes v23, updated November 23, 2026, under the same fast-v2.2 filename,
with regressor SHA-256
`ef11d781dc81fafa30864d408375c9352178f3ea6834a0c32410b99be242bc93`.
The segmenter hash is unchanged. Pin the deployed hashes above for this rewrite;
a v23 upgrade requires a separate baseline and accuracy evaluation. The
fast-v2.2 label or filename alone is insufficient to identify model weights.

## 1. Freeze the local reference

- Inventory the local compiler, CMake, model conversion tools, image codecs,
  model files and available private sample photos. Record versions and hashes.
  Pin ncnn and conversion-tool revisions for reproducible builds.
- Use `backend/inference_service.py` and `backend/crop_selector.py` as the
  behavioral reference. Verify the two ONNX checksums against their constants.
- Build a reference runner using explicit ONNX Runtime CPU execution. Run it
  separately from the native executable so reference memory is excluded.
- Capture oriented image dimensions, segmentation input tensors, water masks
  at 448 and 224, crop coordinates and metrics, final JPEG and decoded model
  input tensor, score and error state. Keep photos and large intermediate
  artifacts in private storage; retain hashes and compact reports in docs.
- Include the recorded benchmark photo if available, JPEG and PNG,
  EXIF rotations and reflections, portrait/landscape, small and large images,
  no-water cases and invalid files. Record missing fixtures explicitly.
- Before evaluating conversion, define numerical tolerances for float tensors
  and scores in the comparison harness. Require exact masks, crop coordinates,
  rounding/tie-breaking and public error states. Report maximum and typical
  numerical errors; do not relax tolerances simply to pass a conversion.

Deliverable: repeatable reference command, fixture manifest and golden artifacts.

## 2. Prove both models in ncnn on this machine

- Add an isolated `native/` CMake project with pinned dependencies and a small
  tensor-in/tensor-out runner. Begin with CPU execution, four threads and FP32;
  disable reduced-precision storage/arithmetic for the parity baseline.
- Convert the verified binary equivalents of
  `prediction-model/segformer-b0-step1-448.onnx` and
  `prediction-model/regressor-fast-v2.2.onnx` with the pinned compatible toolchain.
  Record conversion commands, input/output names, shapes and artifact hashes.
- Check unsupported operators and graph transformations explicitly. Confirm
  the segmenter's actual output semantics, including any thresholding embedded
  in the graph; do not infer them from the output name.
- Compare both runtimes on identical saved input tensors, including real-image
  tensors. Measure startup and per-model peak RSS in fresh native processes.
- Stop the full pipeline port if either model cannot satisfy parity. Document
  the failing operator or output and evaluate a semantics-preserving conversion
  fix before committing to a different runtime or model change.

Deliverable: runnable local model probes and a conversion/parity report for both
models. This gate establishes feasibility before image preprocessing is ported.

## 3. Port preprocessing and crop selection

- Implement a C++ inference core with explicit buffer ownership. Use native
  JPEG/PNG/HEIF codecs compatible with the reference; validate EXIF orientation,
  RGB conversion and codec behavior rather than assuming equivalent pixels.
- Port crop selection independently and compare against Python on captured and
  synthetic masks: empty, sparse, boundary, lower-water retention and ties.
  Preserve summed-area arithmetic, round-to-even behavior, ranking order and
  coordinate conventions. C++ `round` is not Python/NumPy round-to-even.
- Preserve the exact segmentation resize choice: area when the largest source
  dimension exceeds 448, otherwise linear-exact; normalize and arrange NCHW
  float32 input as in Python. Preserve nearest-exact mask resizing to 224.
- Preserve floor/ceil crop mapping back to source pixels, Lanczos4 resizing,
  round-to-even fitted dimensions, centered black padding and water masking.
- Preserve the quality-95, no-chroma-subsampling JPEG encode/decode step before
  regressor normalization. Write the same model-input artifact and diagnostics.
  Verify decoded pixels and model tensors as well as the final score.
- Validate output shape, finiteness and the [0, 1] range; preserve no-water and
  inference-failure behavior. Compare intermediate stages to locate divergence.

Deliverable: a standalone CLI accepting photo, model-input output and optional
diagnostics paths, returning machine-readable score, timings and error state.
It must run without the API, database or Python inference runtime.

## 4. Optimize and measure local memory

- Permit at most one owned full-resolution RGB allocation; use ROI views and
  bounded scratch buffers. Evaluate bounded decode/resample paths for larger
  inputs where practical. Decode/orient without unnecessary simultaneous full-size
  copies. Inventory codec, model weights, activations, tensors and diagnostics.
- Measure the complete isolated native process, including startup/warm-up,
  codecs, both models, allocator retention and diagnostic writes. Combine OS
  process high-water RSS with frequent sampling and record sampling gaps.
- Run cold startup, ten repeated predictions matching the existing benchmark,
  a sustained repeated run and mixed-resolution/error cases. Report warmed,
  peak and final-idle RSS plus latency. Keep sampler/reference processes separate.
- Aim for 100 MiB peak RSS, getting as close as practical across supported inputs
  while passing end-to-end parity. Report peak RSS and distance from the target
  by image size and format; do not silently downsample or restrict inputs.
- Use stage measurements to reduce activation lifetimes, allocator pools, codec
  scratch space and model residency, then rerun parity and memory checks. Record
  each evaluated optimization, measured savings, latency/complexity tradeoffs and
  reasons for retaining or rejecting it. Exceeding 100 MiB alone is not failure.
- Prioritize the largest measured costs and continue practical reductions rather
  than stopping after the first improvement. Document remaining opportunities
  and why further reductions are deferred. Quantization, altered decoding or
  model changes remain separate proposals requiring accuracy validation.

Deliverable: local build/run instructions and a report comparing against
[recorded server measurements](../MEMORY_MEASUREMENTS_IN_SERVER.md). Local
inference is functional after step 3; acceptance requires measured optimization
evidence, the relative memory reduction below and documented tradeoffs, not a
fixed 100 MiB cutoff.

## 5. Integrate the backend worker

- Extend the executable with a persistent, one-request-at-a-time protocol
  (for example JSON Lines): readiness, input/output paths, optional diagnostics,
  success/error response and graceful shutdown. Reserve stdout for protocol
  messages and stderr for diagnostics.
- Adapt `InferenceService` to supervise the native subprocess, preserving
  startup warm-up, startup/prediction timeouts, crash handling, termination,
  restart and the existing `(state, result)` contract. Preserve `waviness`,
  `preprocessing_seconds` and `prediction_seconds` meanings.
- Package the executable, model artifacts and required codecs in the worker
  image. Keep Python responsible for job/database orchestration. Provide an
  explicit runtime switch so the existing implementation remains available
  during validation and rollback.
- Verify existing inference/recovery integration checks and add focused coverage
  for protocol errors, child exit, timeout/restart and invalid native outputs.
  Recheck memory in the packaged environment and distinguish native-process RSS
  from total worker memory. Switch the default only after parity passes and memory optimization results
  and remaining tradeoffs have been reviewed.

Deliverable: backend jobs using native inference with existing API/database
contracts and a documented rollback command.


## Implementation layout and reviewable milestones

Proposed paths below are deliverables to create during implementation, not
commands or artifacts that already exist. Keep dependencies pinned by immutable
revision and content hash; record compiler/build flags and linked codec versions.
Use a minimal OpenCV C++ build for reference resize semantics before considering
custom replacements. Choose the ncnn converter only after inspecting both
materialized graphs; pin any ONNX tooling and transformations as well.

| Milestone | Proposed changes | Required evidence before proceeding |
| --- | --- | --- |
| Reference | `scripts/native-reference.py`, `scripts/compare-native.py`; private fixture manifest and golden tensors; compact report in `docs/migration-plan/` | Repeated CPU reference outputs, original and input hashes, explicit fixture gaps and frozen comparison tolerances. |
| Feasibility | `native/CMakeLists.txt`, dependency lock, `native/tools/model-probe.cpp`, conversion script; bounded-decoding prototype | Both ncnn graphs pass identical-tensor comparisons; identify large-image memory costs and practical codec/resampling options. Stop full port on model parity failure, not an RSS target miss. |
| Crop core | `native/src/crop_selector.cpp` and focused C++ comparison cases | Python/native agreement for thresholds, ties, coordinates, metrics, sparse and synthetic masks; test nonzero black masks independently of backend usage. |
| Photo core and CLI | `native/src/preprocess.cpp`, `native/src/inference.cpp`, `native/src/main.cpp` | Every intermediate and final public state passes fixture comparisons, including diagnostics and saved input artifacts. |
| Memory | Native process sampler/runner and compact report | Measure cold/warm, ten repeats, at least 60 seconds sustained, mixed-size/errors and near-ceiling images; document reductions toward 100 MiB, remaining costs and tradeoffs. |
| Backend adapter | `backend/inference_service.py`, `backend/worker.py`, worker Dockerfile/dependencies, Compose and `.env.example` | Protocol failure tests, real native job integration, packaged parity/memory and exercised rollback. |

The core library owns buffers and runtime objects; the CLI and persistent server
share that core. Keep JSON framing and process lifecycle outside image/crop code.
Model manifests must connect source ONNX hashes to converted param/bin hashes,
converter revision, tensor names/shapes/dtypes, precision and runtime settings.
Verify the manifest and native artifacts before readiness. Never claim a filename
or an unchanged version label proves that converted weights are correct.

### Comparison contract to freeze in step 1

Store fixture IDs and content hashes in compact public reports; keep original
names, storage paths, photos and tensors private. Each stage comparison must
identify its first divergence, including the historical score, fresh CPU score
and native score separately. Record exact reference package/image/source versions.
Capture intermediates through an isolated reference harness without modifying
production outputs or reusing a live job's output paths.

- Require exact oriented RGB pixels, binary masks, crop coordinates, fitted
  dimensions, offsets, masked canvas pixels, decoded JPEG pixels and public
  error states. Compare saved JPEG bytes/hashes too; investigate encoder
  metadata separately if bytes differ while decoded pixels match.
- Before conversion runs, write explicit absolute/relative tolerances per float
  tensor and final score into the comparison configuration. Document the basis
  from FP32 reference reproducibility; no numeric threshold is approved by this
  plan. Report maximum, median and p99 absolute errors and relative errors with
  a stated near-zero denominator policy. Discrete mask/crop changes always fail.
- Inspect whether `water_mask` is bool, integer or float and reproduce the actual
  backend `astype(bool)` behavior. Do not substitute a presumed 0.5 threshold.
  Capture the graph output before conversion to boolean.
- Cover all eight EXIF orientations, grayscale/RGBA/palette/CMYK where supported,
  first-frame behavior for multi-frame inputs, malformed/truncated files,
  unsupported codecs, missing files and unwritable output/diagnostic paths.
  Establish current behavior for each case before requiring the native result.
- Exercise the 448 resize boundary, odd dimensions, narrow/tall images,
  round-to-even boundaries, tiny water regions and near-50-MP inputs. Inventory
  API-recognized formats (including AVIF, WEBP, TIFF, BMP, GIF and JPEG2000)
  against actual reference decoding support. Mark absent fixtures explicitly.

The reference computes segmentation normalization with float32 multiplication by
`1/255`; regressor normalization uses float32 division by `255`. Preserve the
operation sequence and test tensor layout explicitly rather than assuming these
expressions or ncnn convenience preprocessing functions are interchangeable.

### Worker protocol and rollout contract

Use a versioned JSON Lines protocol, one request in flight. Define a readiness
message after artifact verification and both model warm-ups; prediction requests
contain an ID, original path, model-input path and nullable diagnostics path.
Responses echo the ID and carry `ok` with the three result fields, or `no_water`
or `inference_failed` with no result. EOF/shutdown ends the process gracefully.
Bound frame size and reject malformed JSON, wrong IDs, duplicate/unexpected
responses and invalid numeric fields. Drain stderr continuously so diagnostics
cannot block stdout responses. Do not send image tensors over the protocol.

Keep the existing supervisor defaults of 300 seconds startup and 1800 seconds
prediction timeout, four inference threads, termination followed by a 10-second
join and kill fallback. Map prediction timeout to `inference_timeout`, child exit
or broken protocol to `inference_failed`, and startup failure to startup failure;
the next request can start a fresh child. Do not automatically replay the timed
out job. Test that terminated children are reaped and partial/stale response data
cannot complete a later request. Validate finite score in [0, 1] and finite,
nonnegative timings at the Python boundary as well as in C++.

`preprocessing_seconds` includes decoding, segmentation, crop selection, JPEG
round-trip and artifact/diagnostic writes before the regressor call;
`prediction_seconds` measures the regressor call. Preserve diagnostic filenames
`water-mask-448.png`, `selector-mask-224.png`, `selected-source-region.jpg` and
`final-model-input.jpg`, as well as the worker's saved model-input JPEG. Record
any output files left by failures to preserve or explicitly review that behavior.

Introduce `INFERENCE_RUNTIME=onnx|native`, initially defaulting to `onnx`, with a
separate native executable/artifact path configuration. Native CPU execution
must be explicit; do not silently interpret `INFERENCE_DEVICE=cuda` as native
CPU. Keep ONNX model mounts and an available ONNX worker image/dependency profile
for rollback. The native profile can omit ONNX/CUDA/Numba after checking imports;
`worker.py` still imports `pillow_heif`, and other orchestration dependencies
remain necessary. Add read-only native artifact mounts or package those artifacts
with a verified manifest. Runtime selection must not change model/preprocessing
version labels for parity-equivalent weights and behavior.

Run the existing job and recovery checks against disposable databases; retain
their fake-service tests and add real native inference coverage with a fixture.
Add subprocess tests for startup failure, malformed response, exit, timeout,
restart and shutdown. Verify saved JPEG, timings, version labels, job error codes
and immediate score revisions through the existing API/database contracts.

Document and exercise rollback before changing the default: set
`INFERENCE_RUNTIME=onnx` in the deployment environment, select the retained ONNX
worker image/profile, then run `docker compose up -d --no-deps worker`. Confirm
readiness, interrupted-job recovery and a successful queued prediction. Never
modify live historical predictions to simulate this check.

## Acceptance record

- Predictions match the pinned historical baseline under the frozen score
  tolerances; masks, crops and public error states match exactly. Report fresh
  CPU-reference drift separately without replacing historical expected results.
- End-to-end inference slowdown is less than 10% against both the existing CPU
  and CUDA baselines: native median prediction duration must be less than
  `1.10 * baseline_median` for each. Use the same input, machine, four threads,
  diagnostics, reused sessions and timing boundary including preprocessing,
  inference, artifact writes and IPC. Report startup and tail latency separately.
- Peak inference-process RSS is reduced by more than 80% against both CPU and
  CUDA baselines: native peak must be less than `0.20 * baseline_peak` for each.
  Use comparable ten-prediction runs including startup/warm-up, diagnostics and
  idle intervals. Report sustained/mixed-input memory independently as well.
  The absolute 100 MiB goal remains a moving optimization target.
- The C++ inference core can be adapted for use in the installed iOS PWA, even
  if the current PWA needs refactoring. Review the core's dependencies and
  boundaries, and document the proposed WebAssembly interface, host adapters
  and unresolved iOS/runtime risks. This design requirement does not establish
  actual browser compatibility; implementation and device checks remain separate.

Using the recorded matched CPU/CUDA ten-prediction comparison, the stricter
latency threshold is below 413.556 ms (CUDA median 375.96 ms times 1.10), and the
stricter peak RSS threshold is below 195.086 MiB (CPU peak 975.43 MiB times 0.20).
These are derived comparison thresholds, not newly measured native results.
Retain both individual comparisons in the report. If the environment or timing
boundary changes, capture equivalent CPU and CUDA baselines again before
claiming the relative targets pass.

Implementation is accepted only when the report links reproducible build,
conversion, reference, comparison and memory commands with immutable inputs and
fresh output directories. It must list supported inputs, fixture coverage/gaps,
all parity failures, first divergence details, model/startup/full-pipeline peak
RSS, allocator/residency strategy, latency and packaged worker results. Include
both diagnostics-enabled production runs and diagnostics-disabled comparisons;
passing only the latter is insufficient. Compare against both recorded CPU and
CUDA baselines without attributing their differences solely to language/runtime.

Use OS high-water RSS plus timestamped samples across process startup through
shutdown; a sampled maximum below 100 MiB cannot override a higher OS high-water
mark. Exclude the reference and sampler, include codec/model/shared resident
mappings and any native helper processes, and report total Python-worker plus
native memory separately. A correct CLI is functional progress; it does not pass
acceptance until input coverage, parity, measured memory optimization and backend
integration are evidenced. Memory acceptance requires the greater-than-80% reduction against both
baselines, optimization evidence and reviewed tradeoffs; it does not require a
fixed 100 MiB cutoff. PWA adaptability is a native-core design requirement; actual
PWA execution, parity and device-memory acceptance remain independent and outside
this plan.
