**The strongest lead is GPU memory retained during ONNX Runtime’s WebGPU inference. Safari’s camera-to-canvas path is the other credible suspect.** The first big jump overlaps segmentation on capture two, before the diagnostic upload or new previews. A 720 × 1280 frame is only 3.5 MiB as RGBA. Safari’s `Page` category includes engine caches and system allocations, so the timeline alone can’t tell us which component held the extra memory. [Swimmable recording](/home/ubuntu/dev/swimmable/docs/swimmable.blaqc.space-recording3.json) · [WebKit memory guide](https://webkit.org/blog/6425/memory-debugging-with-web-inspector/)

- **ONNX Runtime can retain intermediate GPU buffers across runs.** Its default storage-buffer cache rounds allocations into size buckets. A report on iOS 27.2 found that repeated buffer allocations drove memory upward when WebKit was slow to reclaim destroyed buffers. That report used a language model, but the buffer mechanism is relevant to our capture pipeline. [ONNX Runtime issue #33751](https://github.com/microsoft/onnxruntime/issues/33751) · [Buffer cache documentation](https://onnxruntime.ai/docs/api/js/interfaces/InferenceSession.WebGpuExecutionProviderOption.html#storagebuffercachemode)
- **WebKit has had a leak in the exact camera operation we use.** A reporter traced GPU memory retention to `drawImage()` on a live `getUserMedia()` video. WebKit landed a fix for that older report, so it’s evidence for testing the camera path separately. I also checked a newer WebKit GPU leak and a three.js community report. The former involved long-lived texture views, and the latter documented an iOS memory-limit crash during model changes. Neither identifies our allocation. [Camera bug](https://bugs.webkit.org/show_bug.cgi?id=256366) · [Texture-view bug](https://bugs.webkit.org/show_bug.cgi?id=329399) · [three.js discussion](https://discourse.threejs.org/t/memory-limit-crash-on-ios-26/86978)

**The shortest way to pin it down is three runs on the same iPhone:** repeat camera capture with inference bypassed, then run the same saved frame through both models with WebGPU and with WASM. Keep uploads and previews off in all three runs. If only WebGPU spikes, test ONNX’s `storageBufferCacheMode: "simple"` next. If camera-only spikes, focus on the video-to-canvas copy and camera teardown. I haven’t run those device tests, so the specific allocation is still unconfirmed.

## Handoff for the next agent

### Establish the baseline

1. Read [the mobile inference documentation](MOBILE_INFERENCE.md), [the memory investigation plan](MOBILE_INFERENCE_MEMORY_PLAN.md), and [frontend instructions](../frontend/AGENTS.md). Check the worktree and frontend submodule revision before changing anything. Confirm that the instrumented build uses the same models and ONNX Runtime version as the reference run.
2. Review the recording locally. It contains sensitive information.
3. Use the first and second captures as a comparison. The first settled near 235 MiB. The second first sampled at roughly 539 MiB during segmentation and exceeded 1 GiB by the next sample. It eventually reached 1.24 GiB, with critical memory pressure in the trace. Sampling is about every half second, so individual substage attribution needs stronger evidence. Both captures reported one reused model set, four tensor disposal calls, and ended camera tracks. The recorded 60 MiB WASM buffer stayed flat across the three heap snapshots.

### Run controlled tests on the affected iPhone

Use the same iPhone, iOS build, and installed PWA mode for each condition. Start each condition from a fresh page and record its baseline before the first iteration. Reuse sessions within each inference condition. Keep diagnostic artifact uploads and result previews bypassed during isolation. Preserve lightweight stage markers and cleanup logging. On each condition, try two iterations first, then extend to five and ten if the device remains stable. Wait at least 30 seconds after the final iteration and record any restart or memory pressure.

| Condition | Exercise | Evidence to collect |
| --- | --- | --- |
| Normal flow | Reproduce the capture sequence in the current app | Compare first and second capture, post-result idle, and reopening the camera |
| Camera only | Open the camera, copy one live frame into the capture canvas, encode it, release it, and stop the camera. Bypass model preload and inference for this condition | Check whether repeated camera capture produces the same jump |
| Saved frame with WebGPU | Feed the same saved JPEG into existing preprocessing, segmentation, crop selection, and regression. Keep the camera closed and force WebGPU | Check whether the spike reproduces without the camera |
| Saved frame with WASM | Repeat with the same JPEG, models, input shapes, and preprocessing. Force WASM | Compare memory and latency against WebGPU |

Record the actual provider and fail the condition if it falls back or cannot initialize. Note the phone, OS build, app revision, runtime version, model hashes, run ID, and test condition. Record timestamps around video frame copy, JPEG encode, bitmap decode, segmentation, regression, tensor disposal, camera stop, and result rendering where applicable. Measure immediately after each iteration and after idle. Use Safari Web Inspector for the page categories and iOS Instruments or a device process monitor, where available, for WebContent and WebKit GPU process footprints. Track process measurements separately from Web Inspector totals. Repeat the normal flow with the inspector detached to check whether recording affects reproducibility.

### Follow the failing condition

- **If only WebGPU reproduces the jump**, test the segmenter and regressor separately using fixed inputs. Compare the current cache defaults against a session configured with `{ name: "webgpu", storageBufferCacheMode: "simple" }` for both models. Verify the installed runtime supports the option and that WebGPU is active. Compare peak and retained memory, stage latency, and output agreement across repeated captures. Treat a WASM fallback on the affected device as a mitigation candidate if the WASM experiment stays stable.
- **If camera-only reproduces the jump**, test preview with no frame copy, then add `drawImage()`, then JPEG encoding. If those are stable, add the app’s bitmap decode and canvas readback one at a time. Check that normal teardown stops every track and releases the video element’s `srcObject` and canvas backing stores when their consumers finish. Compare repeated open/capture/close cycles.
- **If both inference providers reproduce the jump on the saved frame**, run preprocessing alone and then each model alone with fixed input arrays. Check bitmap, canvas, and typed-array lifetimes and measure WASM separately.
- **If only the full flow reproduces the jump**, combine the live camera and inference with uploads and previews still off. Add diagnostic uploads and preview rendering independently, then both together. Repeat with the same result replacement and camera-reopen cadence as the original trace.

### Code and verification

- [mobile-inference.ts](../frontend/src/lib/mobile-inference.ts) owns provider selection, model sessions, frame capture, inference, tensor cleanup, diagnostic uploads, and creation of preview object URLs.
- [admin.tsx](../frontend/src/routes/admin.tsx) owns camera UI, result rendering, preview URL replacement, and the page-level lifecycle.
- Cross-check any suspected OS kill against the timestamp, process identity, and termination reason in a corresponding device report. The adjacent Jetsam report has a different wall-clock timestamp after applying its stated UTC offset. Treat it as separate evidence unless the event can be matched.
- Keep test controls scoped to the authorized admin flow. Preserve normal admin capture, model caching, and server-side inference behavior. If asked to implement a fix, follow the frontend submodule workflow and verify on the affected iPhone. Report peak memory, memory after idle, capture timings, score agreement, and restart behavior for each tested condition. Distinguish a reproduced trigger from a demonstrated fix.

## Deployed isolation controls (memory-isolation-v1)

The authenticated admin capture panel now includes **Memory isolation tests · v1**.
Changing the condition reloads the page; this prevents the preceding condition's
live ONNX sessions from contaminating the next baseline. Normal mode preserves
the regular capture and diagnostic image workflow.

1. Open the installed PWA, sign in as admin, and locate the test panel.
2. Select **Camera only (no models)**. After reload, open the camera and capture
   twice. This condition skips model preload and inference. It copies and encodes
   the frame, releases its canvas, and stops the camera without creating previews.
3. Select **Saved JPEG · forced WebGPU**. After Ready, choose a beach JPEG from
   Photos/Files and press **Run saved-frame test** twice. Reuse the same file for
   every iteration. The camera stays closed. Initialization failure is visible;
   this condition cannot fall back to WASM.
4. Select **Saved JPEG · forced WASM** and repeat with the exact same JPEG. The
   diagnostic trace records the file hash so inputs can be compared.
5. Wait 30 seconds after the last iteration of each condition. If stable, extend
   each condition to five and then ten iterations. Record the condition, number
   of completed iterations, UTC time, score, provider, timings, and any restart.
   Use Web Inspector or device process tools to measure peak and retained memory;
   browser-owned counters are not total process/GPU memory measurements.
6. Select **Normal capture (baseline)** to return to the original workflow.

Isolation conditions disable artifact image uploads and preview object URLs,
but retain bounded metadata traces with condition, runtime, model hashes, stage
markers, tensor disposal, camera teardown, memory samples, and pipeline errors.
Model preload and global error diagnostics remain active where applicable. A
failed final trace delivery displays a pending-delivery warning and retains its
record for recovery on the next authenticated reload. Save the displayed run ID
when reporting an error. Model initialization errors appear above the controls
with the existing retry button. Selecting the condition again or reloading starts
a fresh page; repeated Run presses reuse that page's sessions.

Automated checks cover camera-only cleanup and absent image uploads, offline
trace retention, missing saved input, and forced WebGPU failure without fallback.
Actual iPhone memory behavior and WebGPU/WASM output agreement still require the
device trial; deployment of these controls does not establish a memory fix.
