# Phase 5 implementation and release checks · 22 December 2026

**Phase 5 OPEN — deployed with user authorization on 22 December 2026; production smoke checks passed; iPhone acceptance is pending.** The Phase 4 decision and evaluation records remain unchanged. This note implements [the approved Phase 5 plan](2026-12-21-phase-5-plan.md).

**Follow-up deployed as `a708e86`:** authenticated model preloading now reuses a shared worker across pads/routes, with a 15-second background grace. See [the preload implementation and verification](2026-12-22-admin-preload.md); the `d029357` record below remains the original cleanup deployment.

## Implemented behavior

| Area | Result |
|---|---|
| Admin | The first tab opens Mobile Inference directly, with Photos / Capture / Live pads. Legacy Upload, login and job polling retain their existing flow. |
| Photos / Capture | JPEG stays on native Wasm decoding; HEIC/browser decode retains the 1024 px short-edge cap. Capture has preview only until the shutter is pressed, processes at 640 px, then stops its tracks. Still summaries separate `startupMs` from processing-to-display `latencyMs` for comparison with Phase 4. |
| Live | Explicit start, pause, resume and stop; 2 FPS, 448 px short edge, `maxTrackedFrames=0`. Scores clear on resume until a fresh result arrives. Hide, pad switch, Upload tab switch and logout release tracks, worker and local previews. |
| Diagnostics | Payload-only `mobile-1` summaries: runtime/build/threads/hashes, fallback, errors, still outcomes, Live outcomes and interrupted-run markers. Live includes displayed count, active duration excluding pauses, p50/p95 latency in fixed 10 ms histogram buckets, heap min/max/last, errors/fallbacks and ended-track status. No per-frame server events or idle checkpoint timers. |
| Delivery | Bounded, serialized retry queue persists only metadata (128 KiB / five minutes), verifies duplicate receipts and reports dropped summaries. Logout clears `swimmable-mobile-*` storage and the model IndexedDB database. Previous trial evidence rows are retained. |
| Removed | Guided steps, fixture/replay/ceiling controls and serving, progress recovery, runtime trace instrumentation, unused diagnostics, legacy mobile ONNX manifest entries, and the dead `/assets/ncnn-*` nginx block. Wasm binaries and models are unchanged. |
| Startup robustness | A rapid Photos → Capture → Live check exposed HTTP 429 responses to pthread script requests. The private API location now allows an 80-request burst while retaining the shared 10 requests/s rate and API authentication/kill switch; public and login limits are unchanged. Worker errors are handled before startup fallback, and a lost Live worker reports failure instead of waiting indefinitely. |
| Evidence archive | Two local Safari recordings moved into ignored `recordings/`; both Phase 4 evaluation documents stay in Git. No production DB rows were removed. |

Backend/proxy implementation revision: `4b5a7c3`; frontend revision: `6fa00ac` (includes the still-latency refinement and active-Live logout regression test).

## Local verification

Review images use **`VITE_APP_BUILD=phase5-review`**, a separate Compose project (`swimmable-phase5`), disposable PostgreSQL/storage and local credentials. Production containers were untouched during these local checks; the authorized deployment is recorded below. No C++/Wasm rebuild was needed.

| Check | Evidence / result |
|---|---|
| TypeScript | `node node_modules/typescript/bin/tsc --noEmit` — PASS. |
| Frontend tests | `node node_modules/vitest/vitest.mjs run` — 29 tests PASS, including lifecycle cancellation, summary retry/duplicate/reload behavior, fresh-mask defaults, fallback and worker crashes. |
| ESLint | `node node_modules/eslint/bin/eslint.js .` — 0 errors; six existing React refresh warnings in UI components. Generated private output and vendor runtime files are excluded; existing source formatting errors were corrected. |
| Wasm parity | `node scripts/test-wasm-ncnn-parity.mjs` — ST/MT parity and heap stability PASS; maximum reference score difference `0.002803`, no-water correct, zero heap/malloc growth after first JPEG. |
| Production builds | Both `backend/Dockerfile.api` and `frontend/Dockerfile` built successfully. `nginx -t` passed. |
| Public isolation | All 14 production public files, including `sw.js`, scanned: zero experiment strings, workers, Wasm or fixtures. Public language switching made zero private inference requests. No private resources appeared in service-worker caches. |
| API / proxy | `tests/integration_mobile_inference.py` passed against enabled/disabled API instances and the proxy: anonymous 401, authenticated COOP/COEP/CORP, disabled private routes 404, CSRF checks, compact diagnostics receipt/deduplication, rejected artifacts/invalid payloads, removed fixture/progress/ONNX paths, and logout invalidation. |
| Legacy Upload | Enabled and disabled API instances returned 202 and supported job polling. The queued reference upload was processed successfully by the unchanged CPU worker, with a saved model input and prediction. |
| Browser / layout | Headless Chromium, real Wasm and synthetic camera, at 390×844 (iPhone user agent, MT 2T) and 1280×900 (MT 4T): reference JPEG score `0.582`, Capture returned No water, preview had zero predictions, Live displayed results, pause/resume/stop worked, no page runtime errors or horizontal overflow, tracks ended, and logout removed prefixed storage and model IndexedDB. Screenshots were inspected locally. External font requests were blocked during these checks. |

These short Chromium runs establish functionality, not Safari performance or the required 180-second sea-view acceptance gate. Histogram p50/p95 values round upward to 10 ms; compare with Phase 4 using that resolution. Safari Inspector remains the source for whole-page memory and CPU.

### Local PostgreSQL receipts

These final Chromium runs used the exact review runtime manifest below; both had zero errors/fallbacks and ended tracks. Their disposable DB is removed after verification; these identifiers record local evidence, not production receipts.

| Runtime | Session / Live receipt | Displayed / active time |
|---|---|---|
| MT 2T | `7107fcc4-e182-4c9d-958b-1d8fee28463b` / `7b4ee110-752e-4256-9e5f-5cc8274cd514` | 6 / 3370 ms |
| MT 4T | `0a5e3b20-ca3c-4257-8d46-d515cc69d9c9` / `7e833652-cee8-45b6-bff2-23b533e3e0a3` | 6 / 3171 ms |

### Review runtime manifest

The adjacent `2026-12-22-phase-5-review-sha256.txt` records `/opt/trial/*` from the local review image. `entry.js` contains the review build label; regenerate the manifest after authorized production deployment. All four Wasm hashes match the existing checked-in runtimes.

## Production deployment and required phone comparison

User authorized deployment on 22 December 2026. Frontend commits were pushed first; both `main` branches are synchronized. API/frontend were rebuilt with `APP_BUILD=d029357`, replaced successfully, and nginx configuration validation/reload completed at approximately **13:09 UTC**. Database, worker and tunnel were left running. `MOBILE_TRIAL=1` remains enabled.

| Deployment record | Value |
|---|---|
| Deployed parent revision | `d029357ab170af1a699e5638c2ba984f47634c8a` |
| Frontend revision | `6fa00acfdc58e976f366ad2f4c93bbf0c44e7d06` |
| Production manifest | `2026-12-22-phase-5-production-sha256.txt`, read inside the deployed API container; all non-entry runtime files match the reviewed image, including all four Wasm binaries. |
| Rollback images retained | `swimmable-api:before-phase5-d029357` and `swimmable-frontend:before-phase5-d029357` |
| Health and boundary | API/proxy/database healthy; actual public hostname returned 200 for homepage/health and 401 for anonymous private entry, Wasm, manifest and diagnostic POST, with COOP/COEP headers. Production public-image scan found zero experiment matches across 14 files. |
| Production browser smoke | Home → Admin navigation, reference Photos, synthetic Capture, Live start/pause/resume/stop, Upload tab, and logout completed with zero page runtime errors. Isolation was enabled; logout left zero tracked main workers, ended camera tracks, no prefixed storage and no model IndexedDB. No production photo upload or image artifact was submitted. |
| Browser diagnostic session | `01978c80-02ad-4751-88ad-1cba580a853a` — six consecutive `mobile-1` batches, all build `d029357`, empty artifact objects, zero errors/fallbacks. |
| Reference Photos receipt | `76018673-0a67-46d7-8ef4-c0b64970b15d` — score `0.581695`, within the JPEG acceptance tolerance; processing-to-display `509.9 ms`, separate cold model download/init `46.1 s` on this desktop connection. |
| Capture receipt | `5bbaffeb-8eb8-4027-b66a-f1463e189e65` — preview had zero inference; synthetic scene returned No water; processing-to-display `177.8 ms`. |
| Live receipt | `b3c51033-3c28-49b5-a70f-1656511f8cb7`, received `2026-12-22T13:14:57.711174+00:00` — MT 4T desktop, 6 displayed over 3028 active ms, p50/p95 `150/360 ms`, flat `50,921,472`-byte Wasm heap, zero errors/fallbacks, tracks ended. |
| Archived evidence preserved | Phase 3/4 session `753f736a-...`: 605 rows; `e1425e29-...`: 33 rows, verified without modification. |

The short desktop Live smoke is not the phone acceptance run. Cold model delivery was substantially slower than cached startup in this check; the separate startup field avoids treating network/init time as an inference regression. Use the read-only `2026-12-22-phase-5-review.sql` with the phone's displayed session UUID to verify its receipts. The smoke browser's temporary admin session was logged out and its local session file removed.

On the same iPhone 13 Pro, use the installed standalone PWA with Safari Inspector Memory and CPU recording attached. Select the reference from Photos (fixtures are no longer shipped), take one rear-camera capture, run Live continuously with sea in view for 180 seconds, stop, wait 60 seconds idle, then export the timeline. Verify a production summary receipt and record the comparison below before deciding PASS/FAIL.

| Acceptance metric | Accepted Phase 4 / Phase 5 gate | Production iPhone result |
|---|---|---|
| Reference score | JPEG `0.5831 ±0.005`; HEIC at 1024 px `0.5898 ±0.020` | Pending |
| Capture | Valid score/no-water, zero preview inference, ended tracks | Pending |
| Live count | At least 340 displayed / at least 1.88 FPS in 180 active seconds, zero crashes | Pending |
| Live latency / Wasm heap | Compare with 191–237 ms p50 / flat 46.56 MiB | Pending |
| Safari memory after 60 s idle | Compare with 251.4 MiB; bounded, no upward trend or reloads | Pending |
| CPU / responsiveness | Compare with 69.5–84.1% mean cool CPU; responsive controls | Pending |
| Production diagnostics | Build, MT 2T, still/Live latency, zero errors/fallbacks, verified PostgreSQL receipt | Pending |

**Final decision: PENDING. Phase 5 remains open.** For immediate rollback, set `MOBILE_TRIAL=0` in the host `.env` and run `docker compose up -d --no-deps --no-build --wait api`; login and Upload remain available.
