# Mobile inference memory investigation and correction plan

## Confirmed behavior and reported symptoms

The user reports that unexpected PWA restarts usually happen **after captures**. Prioritize the period after inference finishes, including diagnostic uploads and result rendering.

**We do not reload the models after a normal capture.** Capture reuses both live ONNX sessions, disposes the per-capture tensors, and stops the camera. The sessions remain in RAM for the next capture.

After a page restart, the PWA creates new sessions from the saved model files. Seeing “Preparing inference” after a crash is therefore expected recovery behavior.

## Agreed plan

1. **Collect more memory evidence and send it to the server.** Record available browser memory measurements and our own resource counts before capture, after each inference stage, after cleanup, after diagnostic upload, after result rendering, and at short intervals afterward.
2. **Investigate post-capture memory peaks first.** Check intermediate images, canvases, diagnostic upload buffers, and rendered previews for temporary duplication or retained references.
3. **Verify cleanup across repeated captures.** Track tensors, image bitmaps, camera tracks, and preview object URLs through success, failure, and replacement of the previous result.
4. **Correct session concurrency.** Serialize initialization and release, await cleanup, and log session identities and counts so we can prove that captures reuse one model set.
5. **Test the post-capture interval.** Run 1, 5, and 10 captures, including waiting after results appear and backgrounding the PWA. Correlate the server evidence with any jetsam report.

The session-overlap weaknesses remain worth correcting, but the crash timing makes post-capture image processing, uploads, and result retention a higher-priority investigation.

## Findings to carry forward

- Four inspected completed iPhone captures each reported four tensors allocated and four disposed. Camera teardown reported ended tracks. This verifies those recorded cleanup calls, but does not establish total process or GPU memory use.
- The inspected iPhone predictions used WebGPU. No WebGPU device-loss report was found at the time of inspection. An abrupt process termination may prevent such a report.
- Preloads can overlap. Cancelling a preload does not immediately interrupt an ONNX session creation already in progress. A later preload can start while creation or cleanup is still running.
- Replacement sessions are created before the previous sessions are released. The release call at replacement is asynchronous and is currently not awaited. This can temporarily retain both model sets.
- The approximately 31 MB of model files does not establish runtime memory demand. Runtime representations, GPU buffers, intermediate tensors, decoded images, and browser allocations add to it.
- Memory pressure remains a hypothesis. Existing traces do not prove that an overlapping load or OS memory termination caused a reported restart.

## Implementation guidance for the next agent

Read this file and `docs/MOBILE_INFERENCE.md`, then inspect the current worktree before editing. The reference revision when this handoff was written is root `0184efb`, with frontend submodule `0e7bd3c`. Later work may supersede these revisions.

Inspect these entry points together.

- `frontend/src/lib/mobile-inference.ts` owns model preload, live sessions, inference tensors, intermediate artifacts, and diagnostic uploads.
- `frontend/src/lib/mobile-model-store.ts` owns the IndexedDB model-byte cache.
- `frontend/src/lib/mobile-diagnostics.ts` owns durable checkpoints, page identities, recovery, and server trace uploads.
- `frontend/src/routes/admin.tsx` owns authentication-driven preload, camera actions, results, preview URLs, and session cleanup on effect teardown.
- `frontend/src/routes/__root.tsx` records root UI errors.
- `backend/api.py` serves the authenticated manifest and model files and receives diagnostic records.
- `compose.yaml`, `frontend/Dockerfile`, and `deploy/nginx.conf` define the deployed services and protected asset routing.

### Memory evidence

Feature-detect browser memory APIs. Report whether each measurement is supported, unavailable, or failed. Distinguish browser measurements from counts and byte estimates of resources owned by the app. Avoid presenting owned-resource estimates as total RAM or GPU allocation.

Record resource identities, counts, sizes where known, allocation and release timings, and cleanup failures. Correlate samples with page ID, capture run ID, model-set ID, provider, and build. Send the evidence to the existing server diagnostics channel and preserve bounded recovery when a page stops before upload. Bound sampling and retained records so instrumentation itself does not accumulate resources.

### Session corrections

Use one shared preload operation so concurrent callers await it. Ensure a cancelled creation finishes and releases its resources before another creation begins. Give each model set explicit ownership so cleanup from an older operation cannot release a newer set.

For replacement, verify replacement files, disable capture, wait for active inference to finish, await release of the old sessions, and then create the replacement sessions. Surface initialization failure with a retryable state. Preserve authentication checks throughout cancellation and retries.

### Capture and result corrections

Inspect the lifetime of source images, resized canvases, input arrays, output tensors, image blobs, upload bodies, object URLs, and decoded previews. Release resources as soon as their last consumer finishes, including failure and cancellation paths. Check whether old result resources remain reachable when a new capture starts or a result is replaced.

Preserve the diagnostic artifacts needed for investigation while reducing unnecessary simultaneous copies. Verify resource counts return to the expected baseline after captures and result replacement.

## Constraints

- Mobile inference remains admin-only. A visitor who has never authenticated as admin must make zero protected runtime, manifest, or model download requests.
- Retain verified model files on disk across logout and session expiry. Live sessions may be released independently of disk files.
- Reuse matching model hashes. Download only models whose bytes changed or whose saved files are missing or invalid.
- Preserve the existing server-side photo upload and inference workflow.
- Keep model status and retry states visible to the admin.
- Keep diagnostics free of credentials and session tokens.
- Follow `frontend/AGENTS.md`. The frontend is a separate Git submodule. Commit frontend changes in that repository and then update the parent repository pointer. Preserve published history.

## Verification and handoff

Run appropriate type checks, existing tests, and a production build. Verify normal capture entry points as well as cancellation, failure, logout/login, retry, navigation during initialization, and model replacement. Confirm there is at most one initialization operation and one usable model set, and that replacement release completes before new session creation.

Exercise sequences of 1, 5, and 10 captures. Wait after results appear, replace results, and background/foreground the PWA. Check server records for resource counts, cleanup completion, session reuse, and post-capture samples. Browser automation can verify flow and server delivery. Actual iPhone memory behavior needs a device trial.

Previous work in this conversation was committed, pushed, deployed with Docker Compose, and tested on production at `https://swimmable.blaqc.space`. The user previously requested frequent commits and production verification. This handoff request authorizes documenting the plan. Resume implementation when instructed, and preserve the user's deployment preferences when that work is authorized.

Before calling a correction complete, report the deployed build, checks performed, server evidence observed, and anything still requiring an iPhone trial. Distinguish a suspected memory-pressure pattern from a confirmed OS termination.

## Obtaining device evidence

On the iPhone, open **Settings → Privacy & Security → Analytics & Improvements → Analytics Data**. Look for a `JetsamEvent` file near the restart time and share the report. Match the timestamp, terminated process, and termination reason with server traces. A nearby report can concern another application.

For a live memory investigation, enable **Settings → Apps → Safari → Advanced → Web Inspector**, connect and trust a Mac, and select the installed PWA under Safari's **Develop → iPhone** menu. Record a memory timeline during model preparation, repeated captures, and the waiting period after results appear.

### Post-deployment iPhone trial checklist

Use the installed PWA on the same iPhone and network where possible. Record the UTC start time, iOS version, browser/PWA mode, and app build shown by the page diagnostics. After each group, confirm a new `capture` record appears on the server before starting the next group.

1. Sign in as admin, wait for model status **Ready**, and make one capture. Wait 30 seconds after the result appears.
2. Repeat with five captures in one authenticated page, waiting 30 seconds after the fifth result.
3. Repeat with ten captures, waiting 30 seconds after the final result. Replace the result with another capture and confirm preview resources return to baseline.
4. During a separate run, background the PWA for at least one minute after a result, then foreground it and make another capture.
5. In another run, background during model preparation if practical; record whether initialization resumes or reports a retryable error.
6. Sign out and sign back in. Confirm the models remain available from the verified local byte cache while live sessions are initialized for the new page.

For each uploaded capture record, group by `checkpoint_run_id` and check session reuse, provider, capture stage timings, `tensor_cleanup.allocated` versus `disposed`, ended camera tracks, and the bounded `memory_samples`. Samples after upload and `result_rendered` are appended to the durable trace; check that the same capture run contains these events. Compare owned resource counts at `before_capture`, `after_cleanup`, and `result_render_ready`; these counts describe app-owned resources, not total RAM or GPU allocation. A missing record means the client did not confirm delivery and should be checked against the next authenticated trace recovery.

If the PWA restarts, note the local time and timezone before reopening it. Export any nearby `JetsamEvent` report and share it with the server diagnostic timestamps. Do not attribute a Jetsam report to the PWA unless its process identity and termination details match.

References for the next agent to verify as needed.

- [Apple report collection instructions](https://developer.apple.com/documentation/xcode/acquiring-crash-reports-and-diagnostic-logs)
- [Apple memory-termination reports](https://developer.apple.com/documentation/xcode/identifying-high-memory-use-with-jetsam-event-reports)
- [Inspecting iPhone web apps](https://developer.apple.com/documentation/safari-developer-tools/inspecting-ios)
- [Browser memory measurement API](https://developer.mozilla.org/en-US/docs/Web/API/Performance/measureUserAgentSpecificMemory)
