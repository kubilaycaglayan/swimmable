# Mobile Inference Reliability and Diagnostics Plan

### Planning proposal

1. **Make failures observable across the whole PWA.** Record app startup, authentication, model loading, inference stages, WebGPU device loss, global JavaScript errors, and page lifecycle events. Persist stage checkpoints locally so the next authenticated launch can report an interrupted run when the PWA stops before uploading its final diagnostics.
2. **Add resource cleanup and repeated-run benchmarks.** Explicitly dispose of each scan’s ONNX input and output tensors, track session release and camera teardown, and benchmark sequences of 1, 5, and 10 captures, including backgrounding and reopening the PWA.
3. **Preload models after admin authentication.** Load and verify versioned model bytes by SHA-256, initialize ONNX sessions, and show progress and readiness before capture. Persisting model bytes can avoid repeat downloads; live sessions must be recreated after a PWA restart. Decide whether locally cached model bytes are purged at logout or retained across restarts under an admin-session check.
4. **Keep the existing server-side workflow unchanged.** Treat mobile inference as an admin-only side path and verify the change with cold and warm starts, repeated captures, app restarts, model-version changes, offline/cache failures, and WebGPU loss.

**Status:** Authenticated preload, IndexedDB model caching, and durable preload and capture diagnostics are implemented. The investigation and original baseline below document the behavior before those changes.

### Publishing a mobile checkpoint

The admin-only manifest reports the configured release, each checkpoint, byte size, and SHA-256. To publish a compatible mobile checkpoint, configure `MOBILE_MODEL_VERSION` and the relevant `MOBILE_SEGMENTER_*` or `MOBILE_REGRESSOR_*` settings in Compose (`FILE`, `CHECKPOINT`, and `SHA256`), then recreate the API. The mobile model mounts are separate from the worker model mounts.

The app checks the manifest on admin sign-in, reload, or navigation back to the admin console. It keeps verified model files across logout and recreates live sessions when needed. Changing a label while retaining the same SHA-256 reuses the file. Changing one SHA-256 downloads that model only.

Diagnostic records in `mobile_inference_diagnostics` include `flow`, `state`, and `run_id`. Use the run ID to group checkpoint snapshots and terminal records. A capture artifact record includes its `checkpoint_run_id`. Compare `storage_policy`, `cache_hit` or `cache_miss`, `cache_committed`, and `session_created` events to distinguish disk reuse from session initialization.

## Goals and constraints

- Trial single-frame on-device beach waviness prediction on an iPhone 13 Pro using the installed PWA in Chrome for iOS.
- Keep the existing server-side photo upload and inference workflow unchanged. Mobile inference remains an admin-only side path.
- Make model loading happen after admin authentication, before the first capture.
- Reuse model data across app restarts when safely possible, and replace cached data when the model version changes.
- Capture enough diagnostics to explain failed captures, blank pages, app restarts, resource pressure, and benchmark results.

## What the server diagnostics show

At the time of this investigation, the server held **10 diagnostic records** from the iPhone PWA. All 10 were marked `complete`; none contained a recorded pipeline error or a captured JavaScript runtime error.

The timing pattern is:

| Type | Count | Observed total time |
|---|---:|---:|
| Cold model load and first prediction | 4 | 21.8–28.4 seconds |
| Warm prediction using in-memory sessions | 6 | 320–369 milliseconds |

The four cold loads were recorded at 08:25:36, 08:27:16, 08:28:28, and 08:34:55 UTC. The other six records explicitly report reuse of in-memory sessions. This is consistent with the reported fast repeat captures and with the PWA having restarted between some runs. It does **not** establish why it restarted or went blank.

Across the completed runs:

- The browser selected the WebGPU execution provider successfully.
- Captures were 720×1280 from the rear camera; the camera track reported 30 fps.
- Warm segmentation took about 179–227 ms, preprocessing about 256–298 ms, and regression about 27–29 ms.
- Browser-reported device memory was unavailable (`deviceMemory` was `null`), so these records cannot show whether the page was near a memory limit.
- Each completed run uploaded the frame and four intermediate artifacts: water mask, selector mask, selected source region, and model input.

The server did not receive a diagnostic record for a run that ended before its normal diagnostic upload. Therefore, “10 completed records, zero recorded errors” means only that **the uploaded completed runs had no captured error**. It does not mean the blank-page incidents had no error.

## Why a blank-page incident can be missing

The current mobile diagnostic record is assembled and uploaded from the inference function’s `finally` path. Its `window.error` and `unhandledrejection` listeners are installed only while that function is running, and the event list is uploaded after the inference finishes or catches a pipeline error. If the page process is stopped before that upload, no server record is guaranteed.

The general error-capture module is used by the server-side rendering entry. The browser root error component forwards errors to an editor reporting hook, which is not a persistent PWA diagnostic channel. There is no durable client-side “run in progress” marker that can be inspected after reopening the PWA.

The blank page could have come from a browser/WebKit process termination, a WebGPU device loss, a JavaScript or React UI failure, or another lifecycle problem. The existing server evidence cannot distinguish these. Apple documents memory-pressure termination as one possible iOS process failure mode; that is a hypothesis to investigate, not a diagnosis of this incident. [Apple: Identifying high memory use with jetsam event reports](https://developer.apple.com/documentation/xcode/identifying-high-memory-use-with-jetsam-event-reports)

## Resource-management concern to investigate

Each inference creates ONNX input tensors and receives output tensors. The current inference path does not explicitly dispose of those per-run tensors. ONNX Runtime’s JavaScript API provides `Tensor.dispose()` to release tensor data, including GPU data. The sessions are intentionally retained for repeated captures and are released only at logout; `InferenceSession.release()` is asynchronous. This makes tensor and GPU-resource cleanup a credible repeated-run stability concern, but it is not confirmed as the cause of the blank page. [ONNX Runtime Tensor API](https://onnxruntime.ai/docs/api/js/interfaces/TypedTensor.html), [ONNX Runtime InferenceSession API](https://onnxruntime.ai/docs/api/js/interfaces/InferenceSession.html)

The camera track is stopped in the capture handler’s `finally` path, so a camera-track leak is a lower-priority hypothesis than GPU/tensor resources. The app should still record and verify camera teardown as part of each run.

## Model caching and preload behavior

### Baseline before preload

After admin authentication, the app loads the inference JavaScript module. It does **not** load the ONNX models or create inference sessions at login. The first capture downloads and hash-verifies each model, then creates its ONNX session. Sessions live in a module-level in-memory cache and are reused by subsequent captures in the same running page. Restarting the PWA loses those sessions.

The two model downloads observed in the server logs are approximately 15 MB and 16 MB. The cold timing currently combines fetching, hash verification, and ONNX session creation; the next benchmark pass should measure those separately.

### Proposed preload sequence

After login, or after restoring a still-valid admin session on app startup:

1. Load the protected inference module.
2. Read a version manifest containing model version, expected SHA-256 hashes, and model sizes.
3. Find the matching model bytes in a versioned local store, or download them through the authenticated model endpoints.
4. Verify hashes before use; remove stale versions when the active version changes.
5. Create the WebGPU sessions and show a clear **ready** state before enabling capture.
6. Keep the sessions in memory during the authenticated app session and reuse them for captures.

The ONNX session objects themselves are live runtime resources and should not be treated as persistable files. Persisting verified model **bytes** can avoid repeat downloads after a PWA restart, but the runtime sessions still need to be recreated for each new page process. Depending on browser and runtime behavior, session creation may still take time even when model bytes are read locally; separate fetch/hash/create timings will show the actual improvement.

For local model bytes, IndexedDB or Cache Storage could be considered with keys based on model version and hash. WebKit storage has quotas and can evict site data; persistent storage can be requested but is not guaranteed. The PWA must handle cache eviction, quota errors, and hash mismatches by downloading and verifying again. [WebKit: Updates to Storage Policy](https://webkit.org/blog/14403/updates-to-storage-policy/)

### Admin-only access tradeoff

Authenticated server endpoints can prevent unauthenticated users from downloading fresh inference assets. Once model bytes are stored in same-origin browser storage, they remain on the device and are accessible to scripts running under that origin. The implementation plan must choose a clear policy:

- **Strict logout cleanup:** purge locally stored model bytes when the admin logs out or the session expires. This limits retention and means the next admin session may download them again.
- **Persistent convenience:** retain hash-verified bytes across PWA restarts and require a valid admin session before the app reads or instantiates them. This improves startup after restart but leaves model bytes stored locally until logout cleanup or browser eviction.

The current server asset gate does not, by itself, erase or protect model bytes already persisted on a device. The policy should be agreed before adding durable caching. The inference JavaScript and WASM runtime should remain outside the shared public service-worker cache.

## Diagnostics plan

### Durable run records

Create a run ID and persist small event checkpoints locally before starting each important operation. Include app boot, admin session restoration/login, inference-module load, model cache hit/miss, each model download/hash/session creation, camera open/close, capture, segmentation, crop selection, regression, diagnostic upload, and cleanup.

On the next app startup, check whether a prior run remained marked in progress without a terminal event. If so, upload it as **interrupted before completion at stage X**. Do not label it an OS crash or memory kill unless there is evidence for that cause.

Keep a small bounded local outbox and upload checkpoints or event batches while the admin session is valid. A final unload/page-hide upload can be a best-effort supplement, but it cannot be the only mechanism because a terminated process may not run unload code. Never store credentials or session tokens in the diagnostic outbox.

### App-wide and runtime error capture

Register browser diagnostics before the admin inference UI starts. Capture:

- `window.error` and `unhandledrejection`, including safe message, stack, source, and route.
- React/root error-boundary failures and component stack where available.
- Page visibility, `pagehide`, `pageshow`, and PWA startup events, including the last persisted run stage.
- WebGPU device-loss events where the runtime exposes the device; the WebGPU API provides a `GPUDevice.lost` promise for detecting device loss. [WebGPU GPUDevice interface](https://gpuweb.github.io/types/interfaces/GPUDevice)
- Browser/runtime version, app release, model hashes, provider, hardware concurrency, supported memory indicators, camera resolution/fps/facing mode, and whether the PWA is standalone.
- Resource lifecycle events: tensor allocation/disposal counts, active sessions, session release, capture overlap attempts, and camera track state.

Continue attaching the captured frame and model intermediates to completed or explicitly failed capture records, subject to the existing admin authentication and private artifact storage rules. For crashes where no image is available, send metadata and event checkpoints without requiring a frame upload.

### Benchmark fields

Split current combined model timing into network fetch, local-cache read, hash verification, session creation/compile, warm inference, and cleanup. Include bytes transferred/read, cache source, cache version, storage estimate/persistence result where supported, provider, per-stage timings, and whether a previous run was interrupted.

## Proposed test matrix

Keep the current server-side upload path unchanged and exercise the mobile admin side path on the target iPhone/PWA:

1. Fresh authenticated session: verify model preload completes and reports ready before capture.
2. First capture after preload: benchmark expected latency and complete artifact upload.
3. Sequences of 1, 5, and 10 captures without restarting; check for blank pages, tensor/session cleanup, and latency drift.
4. Background and foreground the PWA during model preload and between captures.
5. Close and reopen the PWA with a still-valid admin session; measure cache hit, session recreation, and first-capture time.
6. Logout and login again; verify the chosen model-storage policy.
7. Change the model version/hash; confirm old data is discarded and the new version is downloaded and verified.
8. Simulate unavailable network, evicted local data, storage quota failure, model hash mismatch, and WebGPU device loss; confirm surfaced error and recovery behavior.

Acceptance criteria should include: no blank page in repeated captures; a visible failure state instead of a silent blank screen; interrupted runs become visible after restart; warm captures remain near the observed sub-second range; model preload begins after authentication; and the old server workflow continues to work unchanged.

## Current conclusion

The mobile inference path is working for completed trials and warm predictions are fast. The blank-page incidents remain unexplained because the current diagnostic design loses evidence when the PWA stops before the final upload. The strongest next steps are durable app-wide crash checkpoints and explicit ONNX tensor/GPU cleanup, followed by authenticated model preload and hash-versioned model-byte caching under an agreed logout policy.
