# Authenticated admin preloading · 22 December 2026

**User-approved follow-up before iPhone acceptance.** Load the models ahead of use for a verified logged-in admin, reuse them across selections, and retain a backgrounded worker for 15 seconds. Phase 5 remains open until the phone acceptance run passes.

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

Deployment record will be added after the authorized production rollout. Install the new frontend and API together, with the API first because the new public bootstrap uses the private module's activation API; validate/reload nginx's separate bucket before exposing automatic startup traffic.

On the iPhone, reload the installed PWA once and let model preparation finish after login. Confirm selections and the Upload/home route retain readiness, a quick background return does not initialize again, and a return after more than 15 seconds reloads automatically without starting a camera. Then perform the existing reference-photo, rear Capture and uninterrupted 180-second 2 FPS Live acceptance run, stop, wait 60 seconds idle, and export the Safari Memory/CPU timeline. Verify the resulting build/session in PostgreSQL using `2026-12-22-phase-5-review.sql`. The accepted count gate remains at least 340 displayed results; errors/fallbacks/crashes must be zero. Phase 5 remains open pending this hardware evidence.
