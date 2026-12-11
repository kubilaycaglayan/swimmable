# Phase 2 Plan — Cleanup, Archival & Admin Tabification

**Goal:** Archive all unused ORT WebGPU/WASM paths safely on GitHub, remove ~28 MB of unused ONNX Wasm weight from the active mobile bundle, enable seamless global COOP/COEP for `ncnn MT` without touching the landing page, and organize `/admin` into 2 clean tabs (**Experiments** + untouched **Upload sea photos**).

---

## 1. Guardrails (Non-Negotiable)
- **Landing page (`frontend/src/routes/index.tsx`):** Zero changes.
- **Non-admin isolation:** Public visitors must trigger **zero** downloads of any `ncnn` JS, `.wasm`, manifest, or model files.
- **Legacy upload flow:** The "Upload sea photos" flow (upload, job polling, photo average, Share to Photos) stays 100% intact inside Tab 2.
- **ncnn diagnostics:** Keep all ncnn telemetry, checkpoints, crash recovery, idle samples, and artifact uploads; remove only unused ORT/v1-isolation diagnostics.
- **Git hygiene:** Linear commits only on `frontend/` (Lovable-connected; no history rewrites).

---

## 2. Step-by-Step Plan

| Step | Scope | Exact Actions |
| --- | --- | --- |
| **1. Archive on GitHub** | Parent + `frontend/` | Create annotated tag `archive/ort-pwa-experiment` on current HEAD of both `swimmable` and `frontend` (`wavewatch-pro`) and push both tags to `origin`. Add `docs/optimize-mobile-inference/archive.md` with restore commands. |
| **2. Remove ORT from Frontend** | `frontend/` | Remove `onnxruntime-web` from `package.json` & regenerate `bun.lock` (~28 MB `.wasm` removed). Delete `src/lib/mobile-inference.ts`, `src/lib/mobile-lifecycle.ts`, `src/test/mobile-isolation.test.ts`, `src/test/mobile-lifecycle.test.ts`. Add unit tests for `ncnn` store & worker isolation. |
| **3. Purge Old Phone Cache** | `frontend/src/lib/mobile-model-store.ts` | Bump IndexedDB version `2 → 3` and delete the legacy `"onnx"` object store on upgrade (frees ~31 MB on existing test phones) while keeping `"ncnn"` intact. |
| **4. Tabify `/admin` (2 Tabs)** | `frontend/src/routes/admin.tsx` | Add 2 tabs after login: **Tab 1 (default): Experiments** (`ncnn` auto-MT with automatic ST fallback, ST/MT switch, Reset Worker, optional Saved JPEG check, artifact toggle, live telemetry) and **Tab 2: Upload sea photos** (existing legacy flow verbatim). Remove ORT/Camera-only buttons, `memoryTest` param, and **Reload for MT** button. |
| **5. Global COOP/COEP + Font CORS** | `frontend/src/routes/__root.tsx`, `deploy/nginx.conf`, `frontend/public/sw.js` | Add `crossOrigin: "anonymous"` to the Google Fonts `<link>` in `__root.tsx` (the only external asset). Serve `COOP: same-origin` + `COEP: require-corp` globally in `nginx.conf` (add `CORP: same-origin` on `/api/wave-preview/*`). Remove legacy `ort-wasm` / `mobile-inference` Nginx & `sw.js` rules while keeping strict `auth_request /_admin_session` on `/assets/ncnn-*`. |
| **6. Slim `api` Container** | `backend/api.py`, `compose.yaml` | Make ONNX manifest fields optional (or serve `ncnn`-only on `api` and remove unused ONNX bind-mounts from `api`). Keep `worker` service 100% untouched. |
| **7. Verify, Deploy & Push** | Local + Production | Run `tsc --noEmit`, `vitest run`, `docker compose build api frontend`, deploy `api frontend proxy`. Smoke-test: `/` loads cleanly with fonts + COOP/COEP + zero `ncnn` refs; unauth `/assets/ncnn-*` & `/api/admin/mobile-inference/*` return `401`; `/admin` starts `crossOriginIsolated === true` with Tab 1 active and Tab 2 working. Commit & push `frontend/` and parent repo. |

---

## 3. Acceptance Criteria
- `archive/ort-pwa-experiment` exists on GitHub for both parent and `frontend/` repos.
- Built `swimmable-frontend` image contains **zero** `ort-wasm*` or `mobile-inference*` chunks (~28 MB smaller).
- `https://swimmable.blaqc.space/` renders identically with Google Fonts and wave preview intact, zero `ncnn` asset requests, and `COOP`/`COEP` active.
- `https://swimmable.blaqc.space/admin` opens directly into `ncnn MT` (`COOP/COEP active`) with no reload button, Tab 1 (**Experiments**) selected by default, and Tab 2 (**Upload sea photos**) completely unchanged.
