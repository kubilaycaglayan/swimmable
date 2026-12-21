# Multi-HEIC Accuracy Check & `7611cab` Confirmation Plan · 21 December 2026

**Context:** Phase 4 ([2026-12-18-evaluation.md](2026-12-18-evaluation.md)) placed Phase 5 on conditional hold for two remaining checks:
1. Measure Safari's HEIC decode accuracy across **multiple diverse HEIC photos** (in the Dec 18 trial, the single fixture `02-original.HEIC` drifted by `+0.0241` vs the provisional `±0.020` tolerance).
2. Confirm **one clean, uninterrupted 3-minute 2 FPS Live run** on build `7611cab` (which fixed the MT `simpleomp` `Error: unwind` race).

---

## 1. Sample Corpus (8 Local iPhone HEICs)

All eight distinct HEIC files already exist locally outside Git (`IMG_7792.HEIC` is byte-identical to `fixtures/02-original.HEIC` and is excluded). The seven `.private/hf-sea-wave-photos/` samples span human waviness labels from `0.20` to `1.00`.

| ID | Local path | Size | SHA-256 (prefix) | Human label | Notes |
|---|---|---|---|---|---|
| `heic_01` | `fixtures/02-original.HEIC` | 650 KiB | `d54941d7` | — | Existing baseline (Safari Dec 18: `0.596225` vs ref `0.572122`, Δ `+0.0241`) |
| `heic_02` | `.private/hf-sea-wave-photos/IMG_8033.HEIC` | 621 KiB | `490256d5` | `0.20` | Low waviness; paired `IMG_8033.jpg` |
| `heic_03` | `.private/hf-sea-wave-photos/IMG_8044.HEIC` | 600 KiB | `63a40929` | `0.30` | Low-mid waviness; paired `IMG_8044.jpg` |
| `heic_04` | `.private/hf-sea-wave-photos/IMG_8068.HEIC` | 686 KiB | `9c4f85ed` | `0.40` | Mid waviness; paired `IMG_8068.jpg` |
| `heic_05` | `.private/hf-sea-wave-photos/IMG_8069.HEIC` | 686 KiB | `edfcc443` | `0.50` | Mid waviness; paired `IMG_8069.jpg` |
| `heic_06` | `.private/hf-sea-wave-photos/IMG_8067.HEIC` | 693 KiB | `0a36fa81` | `0.70` | High waviness; paired `IMG_8067.jpg` |
| `heic_07` | `.private/hf-sea-wave-photos/IMG_8048.HEIC` | 890 KiB | `a7054d3e` | `0.90` | Very high waviness; paired `IMG_8048.jpg` |
| `heic_08` | `.private/hf-sea-wave-photos/IMG_8141.HEIC` | 1008 KiB | `59e51129` | `1.00` | Maximum waviness |

---

## 2. Phase A · Desktop Reference Baselines (Completed 21 Dec 2026)

All 8 HEICs share EXIF orientation `1` and ICC profile **`Display P3`** (7 portrait `3024×4032` → `640×853`, 1 landscape `4032×3024` → `853×640`).

| ID | Fixture name | Human label | `ref_full` (ONNX) | `ref_jpg` (paired) | `wasm_640` (ncnn) | `Downscale Δ` (`wasm_640 − ref_full`) |
|---|---|---|---|---|---|---|
| `heic` | `02-original.HEIC` | — | `0.572123` | `0.580996` | `0.595885` | `+0.023762` |
| `heic_02` | `05-heic-020.HEIC` | `0.20` | `0.322848` | `0.331727` | `0.379132` | `+0.056284` |
| `heic_03` | `06-heic-030.HEIC` | `0.30` | `0.299730` | `0.297710` | `0.346932` | `+0.047202` |
| `heic_04` | `07-heic-040.HEIC` | `0.40` | `0.362084` | `0.348549` | `0.340655` | `-0.021429` |
| `heic_05` | `08-heic-050.HEIC` | `0.50` | `0.467542` | `0.472779` | `0.492996` | `+0.025454` |
| `heic_06` | `09-heic-070.HEIC` | `0.70` | `0.676398` | `0.690978` | `0.692111` | `+0.015713` |
| `heic_07` | `10-heic-090.HEIC` | `0.90` | `0.770825` | `0.791052` | `0.791850` | `+0.021025` |
| `heic_08` | `11-heic-100.HEIC` | `1.00` | `0.907286` | — | `0.888842` | `-0.018444` |

**Key desktop finding:** On `02-original.HEIC`, desktop `wasm_640` scored `0.595885` vs Safari's Dec 18 score `0.596225` (only `0.00034` Safari difference). Across all 8 HEICs, 640 px downscaling alone produces MAE `0.0287` and max `|Δ| = 0.0563` (`heic_02`). The phone run will confirm whether Safari matches `wasm_640` across all 8 Display P3 photos and measure real decode latency/memory.

---

## 3. Phase B · Minimal Harness Extension, Step Numbers & Diagnostics

Keep changes scoped strictly to the private trial bundle so public isolation is preserved, and append the new steps at the end so existing Steps 1–37 do not shift:

| New Step # | Group | Title | Fixture | Runs |
|---|---|---|---|---|
| **38** | Group 6 · Multi-HEIC | Multi-HEIC 1 · Baseline (`02-original`) | `heic` | 2 (verifies first receipt + determinism) |
| **39** | Group 6 · Multi-HEIC | Multi-HEIC 2 · Waviness 0.20 | `heic_02` | 1 |
| **40** | Group 6 · Multi-HEIC | Multi-HEIC 3 · Waviness 0.30 | `heic_03` | 1 |
| **41** | Group 6 · Multi-HEIC | Multi-HEIC 4 · Waviness 0.40 | `heic_04` | 1 |
| **42** | Group 6 · Multi-HEIC | Multi-HEIC 5 · Waviness 0.50 | `heic_05` | 1 |
| **43** | Group 6 · Multi-HEIC | Multi-HEIC 6 · Waviness 0.70 | `heic_06` | 1 |
| **44** | Group 6 · Multi-HEIC | Multi-HEIC 7 · Waviness 0.90 | `heic_07` | 1 |
| **45** | Group 6 · Multi-HEIC | Multi-HEIC 8 · Waviness 1.00 | `heic_08` | 1 |

*(Existing **Step 15 · Keep the sea in view · 2 FPS · 180 s** is unchanged for the `7611cab` live confirmation.)*

1. **Package fixtures privately**: Copy the 7 additional HEICs into the build fixture pack (kept out of Git), include them in `backend/Dockerfile.api` (`/opt/trial/`), and add them to `fixture_types` in `backend/api.py` (`image/heic`, `Cache-Control: private, no-store`, protected by `require_tools`).
2. **Guided UI & automated runner**: Register `heic_02`–`heic_08` in `frontend/src/trial/fixtures.ts` with SHA-256 integrity checks and `ref_full` expectations. Add Group 6 (**Steps 38–45**) in `frontend/src/trial/steps.ts` and a direct **Start multi-HEIC check** button so the tester can run Steps 38–45 automatically in one tap from a fresh session (Step 38 confirms the first server receipt so Step 15 is also unlocked without re-running Steps 1–2).
3. **Diagnostics & regression safeguards (from earlier trials)**:
   - Log `fixture`, `action_start` (with unique `attempt` + `id` before decode), `reference_check` (expected vs actual format, dims, score, deviation, pass/fail), `action_end` (`decodeMs`, `workerMs`, `latency`, `render`, `original` dims, `width`/`height`, `orientation`, `memory`, `resources()`), `block_end`, and post-result `idle` + `tx.flush()` before worker release.
   - Keep the 3 s inter-block pacing and bounded 429 retry in `runBlock` to avoid proxy throttling across Steps 38–45.
   - Keep `State.version = 2` (since Steps 1–37 do not shift and `backend/api.py` progress restore stays backward-compatible, with Step 38 also setting `receipt = True`); continue remaining HEICs if one fails while preserving failure coverage.
   - Never send raw image bytes, filenames, or GPS in diagnostics; verify 401 anonymous, 404 when `MOBILE_TRIAL=0`, and zero HEIC bytes in public bundles or `sw.js`.

---

## 4. Phase C · iPhone 13 Pro Outing (~10 min)

1. **Indoors (Multi-HEIC · Steps 38–45, ~2 min)**: Attach Safari Inspector (Memory + CPU), launch installed PWA, start a fresh guided session, and tap **Start multi-HEIC check** (runs Steps 38–45 automatically). Confirm all 9 prediction receipts, decoded dimensions, timings, Wasm heap, and scores in PostgreSQL.
2. **Outdoors (Live confirmation · Step 15, ~5 min)**: With the phone cool, select **Step 15** (`Keep the sea in view · 2 FPS · 180 s`) via **View steps**, run uninterrupted on `7611cab` followed by 60 s idle, then tap **Finish**, verify sync, and export the Safari timeline.

---

## 5. Phase D · Evaluation, Decision Gates & Contingency

Decompose error per photo:
- `Total Δ = Safari_640 − ref_full`
- `Downscale Δ = wasm_640 − ref_full`
- `Safari Decode/Color Δ = Safari_640 − wasm_640`

| Gate | Requirement |
|---|---|
| Multi-HEIC accuracy | Mean absolute error (MAE) ≤ `0.020`; max single-photo `|Δ|` ≤ `0.035`; 0 false water / no-water flips; rank correlation (Spearman ρ) ≥ `0.95` across all 8 photos. |
| HEIC determinism & stability | 0 decode errors, 0 crashes, identical repeat score on `heic_01`, flat Wasm heap (`≤ 50 MiB`). |
| Sustained Live on `7611cab` | 1 uninterrupted 180 s 2 FPS run with 0 crashes/reloads, ~1.9+ FPS (accepted bar), clean teardown, bounded memory/CPU. |

**Decision paths:**
- **All pass →** Close Phase 4 and proceed to **Phase 5** (remove trial harness/verbose tracing, redeploy, short phone acceptance check).
- **HEIC fails due to `Downscale Δ` →** Test raising the short-edge cap in `frontend/src/lib/ncnn-inference.ts` from `640` px to `960` or `1024` px and re-measure latency, Safari memory, and accuracy.
- **HEIC fails due to `Safari Decode/Color Δ` →** Inspect Display P3 → sRGB canvas conversion (`getImageData` / `createImageBitmap` options) or evaluate a targeted HEIC decode/server-fallback adjustment before Phase 5.
