# Authenticated admin preloading · 22 December 2026

**Deployed as `a708e86` on 22 December 2026; production verification passed. User-approved follow-up before iPhone acceptance.** Load the models ahead of use for a verified logged-in admin, reuse them across selections, and retain a backgrounded worker for 15 seconds. Phase 5 remains open until the phone acceptance run passes.

## Lifetime and authentication boundary

| Situation | Behavior |
|---|---|
| Anonymous public page | No session probe without a signed-in hint, and no private module, manifest, model, worker or Wasm requests. A hint alone never authorizes loading. |
| Login or restored session | A successful server login/session response supplies the private entry URL. The generic public account bootstrap imports it only after validation; private initialization validates the session again before touching model storage or artifacts. The bootstrap contains no inference implementation, model URLs or runtime bytes. |
| Ready admin | One shared initialization promise and resident worker per document, across Photos, Capture, Live, Upload and SPA navigation to/from the homepage. Preloading does not start cameras or run predictions. |
| Stop / pad / route switch | Camera tracks, preview URLs and inference loops stop immediately; the shared worker stays ready. A cancelled action cannot cancel another action's shared initialization. |
| Background, under 15 s | Stop camera/inference immediately, retain the worker and cancel its release on return. Revalidate authorization before reuse. |
| Background, 15 s or longer | Abort initialization and release the worker. On return, validate the session and automatically initialize from the existing, hash-checked model cache; no model download if the cache is valid. Do not restart cameras automatically. |
| Browser suspension / pagehide | Timers are best effort. Enforce the elapsed deadline on return, including missed visibility callbacks. Mobile pagehide uses the same grace; a discarded/reloaded document necessarily creates a new worker. |
| Logout / expiry / revocation | Cancel pending validation/import activation and initialization, release workers, stop media, clear private IndexedDB/storage, and notify other tabs. The API supplies its actual session expiry for the client deadline. Every private endpoint still validates the HttpOnly session and kill switch. |
| Transient 429 / 5xx | No new loading or action proceeds without successful validation. A transient check failure does not falsely log out a verified admin or discard a warm worker. Retry on focus/online/revalidation or the next action. |

The public bootstrap is `frontend/src/lib/admin-session.ts`; the private owner is `frontend/src/trial/runtime.ts`. All model/Wasm/runtime code remains in the protected private build. The server's existing `MOBILE_TRIAL` flag and legacy Upload processing remain in place.

Retaining a worker also retains its Wasm memory high-water mark: a full JPEG can leave a larger flat heap for subsequent Capture/Live than a fresh worker. The metric strip preserves the latest observed heap across delivery updates and pad switches. Compare bounded memory with the same workload history; the 15-second release resets that worker's heap. This is not a measured iPhone performance result.

Private startup traffic now has its own nginx 10 requests/s, 80-request burst bucket. The prior shared bucket allowed pthread startup to exhaust the public 30-request burst and return 429 on homepage navigation; separate buckets remove that interference while retaining authentication and the public/login limits.

## Verification before deployment

| Check | Evidence |
|---|---|
| TypeScript / unit tests / lint | TypeScript passes; 52 Vitest tests pass; ESLint has no errors and the six existing React refresh warnings. Tests cover shared initialization, expiry, cross-tab logout, logout races, grace boundaries, suspended/missed timers, mobile pagehide and transient server failures. |
| API | Disposable enabled/disabled instances pass `tests/integration_mobile_inference.py`, including the actual expiry timestamp, HttpOnly/CSRF, protected delivery, switch-off behavior, diagnostics and legacy Upload 202/job polling. |
| Browser | Disposable local account, actual Wasm and synthetic camera: reference JPEG `0.582`, one worker across Photos/Capture/Live/Upload/home, zero preview/preload predictions, zero page runtime errors. |
| Downloads / grace | Four model-file downloads total. Return after 2 s retained the same worker and ended tracks immediately; after 15.5 s the worker was released, and returning initialized one replacement with no further model-file downloads. |
| Public / races | Anonymous and stale-hint public pages made zero inference requests. Authenticated homepage restoration preloaded automatically. Delayed import completion and a held model download could not create a worker after logout. Returning to the public page after logout made no inference requests. |
| Public build / visual check | Production public output scanned: zero inference implementation/worker/Wasm/model URL matches across 14 files. Desktop and mobile ready states were inspected locally using the visual-verification workflow. |
| Native behavior | Model/Wasm binaries and prediction settings are unchanged; the real reference score remains within the accepted JPEG tolerance. |

## Deployment and phone handoff

The final production rollout completed at approximately **16:45 UTC**, API first and then frontend; nginx's separate rate bucket was validated and reloaded before automatic startup traffic. Public and admin SSR routes were warmed before browser verification. Database, inference worker and tunnel were left running. Both repositories are pushed and `MOBILE_TRIAL=1` remains enabled.

| Production evidence | Result |
|---|---|
| Parent revision | `a708e8660890764c34e45bdb4bceabc38c22e64d` |
| Frontend revision | `d47e09c3883f225368b429401b0d0523ad197f44` |
| Browser | Anonymous public page made zero inference requests; a restored authenticated homepage completed preload before Admin was opened. One worker served Photos, Capture, Live, Upload and homepage navigation. A 2 s background return reused it; after 15.5 s, return initialized exactly one replacement. All four model files were downloaded only once in total. |
| Logout | Zero resident main workers, ended tracks, zero prefixed storage, no model IndexedDB; temporary smoke session logged out and local authentication file removed. |
| Live/server session | `4fdcb439-c47e-4c27-b81c-df24e0b30403` — five consecutive batches, zero delivery gaps, empty artifacts, no error/fallback/interruption events. Two runtime receipts correspond to initial preload and the deliberate post-grace reinitialization. |
| Runtime receipts | `9dfc2036-1857-452b-a636-e390aef22138` and `62a2964f-a781-4888-bbb6-82de318df9ae` — MT 4T desktop. |
| Live receipt | `1503773b-05c7-4050-a140-0b3c21dc45bd`, `2026-12-22T16:46:20.349690+00:00` — 4 displayed / 1820 active ms, zero errors/fallbacks, tracks ended, flat `87556096`-byte Wasm heap retained after the full JPEG. |
| Reference / Capture | Actual JPEG score `0.581695`; synthetic Capture returned No water. No production photo upload or image artifact was submitted. |
| Boundary / health | Public homepage and health 200; anonymous entry/Wasm/manifest/diagnostics 401 with isolation headers. API/proxy/database healthy. Live public-image scan: zero inference matches across 14 files. |
| Transient check safeguard | An additional disposable browser test confirmed 503 validation responses preserve the existing warm worker and signed-in state, while 401 immediately releases it. Neither case downloads more models. |
| Rollback images | The preceding verified deployment is tagged `swimmable-api:before-preload-a708e86` and `swimmable-frontend:before-preload-a708e86`. The original pre-preload images remain tagged `before-preload-99cab00`. |

The disposable review stack and its test volume were removed after verification. These short desktop runs verify functionality, not the iPhone's 180-second performance/CPU/memory acceptance gate.

On the iPhone, reload the installed PWA once and let model preparation finish after login. Confirm selections and the Upload/home route retain readiness, a quick background return does not initialize again, and a return after more than 15 seconds reloads automatically without starting a camera. Then perform the existing reference-photo, rear Capture and uninterrupted 180-second 2 FPS Live acceptance run, stop, wait 60 seconds idle, and export the Safari Memory/CPU timeline. Verify the resulting build/session in PostgreSQL using `2026-12-22-phase-5-review.sql`. The accepted count gate remains at least 340 displayed results; errors/fallbacks/crashes must be zero. Phase 5 remains open pending this hardware evidence.

## Deployed private runtime manifest

Read from `/opt/trial/*` in the deployed API image. Wasm/model binaries are unchanged; the private entry contains the new build label and lifecycle owner.

```text
3a9215b32d397517aadb8a3d7c0cb9fb80df73e1b9c92c6ad3bddd1a71dc6ecc  /opt/trial/entry.js
b3c0625fe3cb04513982a84815837fa17f3603045a67f83d12141f800549b43c  /opt/trial/ncnn-worker-d1VvWrCr.js
b83ca88353f6d89aade45ed9dccff3b8a879ee1ec55058ea3596b8fec146c108  /opt/trial/ncnn-worker-mt-rsimd.js
4d65cd65deee0698c6ce9d9700fee97655ff41ac1943ca6d29a7c8c18f390e10  /opt/trial/ncnn-worker-mt-rsimd.wasm
1c7a9ab0bd5898ea9d73b9795ecdb1e64d504655f2cc9a45ca348dc67c42c5f0  /opt/trial/ncnn-worker-mt.js
ff78e5f22db1d87e40d964b3bd1beb924791d607472876fec62d3dde7b2d2652  /opt/trial/ncnn-worker-mt.wasm
3272b002f816d3ddf54b9df7ef8f6de1cb276032c71b6442404edd83960b3e17  /opt/trial/ncnn-worker-st-rsimd.js
762f2634f3217fc102aa22781e68ad2ae0ba15a4b1b8a36d7ec36ad8d6cf45ba  /opt/trial/ncnn-worker-st-rsimd.wasm
4893f68e3a731ba052474e5694e77ae7f53633cc3b23bbb25f0682e9fffffc06  /opt/trial/ncnn-worker-st.js
d828ad8aa0f3c6e638a73f9fcfa029246e5f0d1bbdb6d24f86b38d93b77daaeb  /opt/trial/ncnn-worker-st.wasm
```
