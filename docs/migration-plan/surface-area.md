# Inference migration surface area

The migration must support both on-device inference in the installed iOS PWA
and a native backend C++ worker using ncnn. Neither target replaces the other.
The inference pipelines need rewriting, rather than the whole backend or the
model's training code. The PWA runtime and model format still need to be selected
and validated for iOS; the backend worker design does not establish PWA compatibility.

| Part | What needs to be changed |
| --- | --- |
| On-device PWA inference | Rewrite the browser inference path as needed to run locally in the installed iOS PWA. Preserve the complete prediction behavior and existing UI contracts. Validate runtime and model compatibility on iOS. |
| Inference pipeline — `backend/inference_service.py` | Replace Python image preprocessing and ONNX execution with a C++ worker using ncnn. Preserve decoding, EXIF orientation, segmentation, crop preparation, normalization, JPEG preprocessing, prediction validation and error behavior. |
| Crop selection — `backend/crop_selector.py` | Port the existing algorithm from Python/Numba to C++, preserving crop selection and tie-breaking behavior. |
| Model files | For the backend, convert both ONNX models into ncnn's format: `segformer-b0-step1-448.onnx` and `regressor-fast-v2.2.onnx`. Start with the same trained weights; retraining is not inherently required. Verify conversion compatibility and output accuracy first. For the PWA, select and validate compatible model artifacts with the same trained weights. |
| Worker integration — `backend/inference_service.py`, `backend/worker.py`, worker image and dependencies | Adapt the Python backend to send photo paths to the C++ process and receive scores/errors. Preserve process supervision, startup warm-up, timeouts, diagnostics and the existing result contract. Package the native executable and its dependencies. |
| API, database, frontend | API and database contracts can remain as they are. Update frontend inference and runtime integration as needed for the on-device PWA target, preserving existing UI and result contracts. |
| Model architecture and training code | No initial rewrite planned. Quantization or model changes are separate optimizations requiring accuracy validation. |

Both targets must perform the existing sequence:

**Decode photo → segment water → select crop → prepare model input → predict waviness.**

For each target, first validate both models in the selected runtime and compare
outputs on identical input tensors before porting the complete preprocessing
pipeline. Then validate end-to-end prediction parity, including errors, and
measure peak memory independently on the backend and in the installed iOS PWA.
Avoid unnecessary simultaneous full-resolution image copies on both targets.
Backend conversion, PWA runtime compatibility, and peak memory below 100 MiB
on either target have not yet been demonstrated. Quantization is a
separate potential step if the initial rewrite still uses too much memory.

Use the [recorded benchmarks](../MEMORY_MEASUREMENTS_IN_SERVER.md) as the baseline
for backend memory, latency and repeated-prediction comparisons. Establish a
separate on-device baseline and record equivalent measurements in the installed
iOS PWA; backend RSS measurements do not demonstrate PWA memory usage.
