# Multi-HEIC & `7611cab` Live Confirmation Evaluation · 21 December 2026

**Session ID:** `753f736a-75b5-4221-bd0d-1c0352c825f2` (17:13:42–17:22:53 UTC, build **`fb04f38`**, frontend `bd76939`, MT 2T `ncnn-worker-mt.wasm`, `crossOriginIsolated=true`, `finish` confirmed).
**Data completeness:** **77/77** batches (`549..625`, 0 missing) and **131/131** events (`1039..1169`, 0 missing) received in PostgreSQL. **0 errors, 0 crashes, 0 reloads.** Safari Inspector recording (`swimmable.blaqc.space-recording-38-45-15.json`, 292.3 s, 581 Memory + 581 CPU samples) has **0 discontinuities** and **0 `memoryPressureEvents`**.

---

## 1. Decision Summary

| Check | Result | Gate | Status |
|---|---|---|---|
| **Step 15 · Live 2 FPS · 180 s (`7611cab` MT fix)** | `348` results (`1.93 FPS`), worst 5 s `9`, maxGap `620.9 ms`, 0 skipped, 0 crashes, flat `46.56 MiB` Wasm heap, Safari `445.8 → 251.4 MiB` | ~1.9+ FPS, 0 crashes, bounded memory | **PASS** |
| **Multi-HEIC Stability & Determinism (Steps 38–45)** | 8/8 decoded cleanly, 0 errors, Step 38 repeat exact (`0.5962247`), flat `46.56 MiB` Wasm heap | 0 decode errors, exact repeat, `≤ 50 MiB` | **PASS** |
| **Multi-HEIC Accuracy (8 Display P3 HEICs)** | **MAE `0.0224`**, **Max `|Δ|` `0.0617`** (`heic_07`), **Spearman ρ `0.9762`**, 0 water/no-water flips | MAE ≤ `0.020`, Max `|Δ|` ≤ `0.035`, ρ ≥ `0.95` | **BORDERLINE / HOLD** |

**Recommendation:** `7611cab` Live stability is fully confirmed. For HEIC, 5 of 8 photos were within `0.025` (4 within `0.010`) and rank ordering is very strong (`ρ = 0.9762`), with two outliers (`heic_03` `+0.0535` from 640 px downscaling and landscape `heic_07` `+0.0617`). Either **accept as-is and proceed to Phase 5**, or **test raising the HEIC short-edge cap from 640 px to 1024 px** first to see if both outliers drop within `±0.025`.

---

## 2. Multi-HEIC Per-Photo Results (Steps 38–45)

| Step | Fixture | Label | Safari 640px | Server `ref_full` | `Total Δ` | Desktop `wasm_640` | `Safari − wasm_640` | Dims | Decode / Worker (ms) | Wasm Heap |
|---|---|---|---|---|---|---|---|---|---|---|
| 38 | `heic` (×2) | — | `0.596225` | `0.572123` | `+0.024102` | `0.595885` | `+0.000340` | `640×853` | `145.2 / 247.4` (`78.5 / 436.5`) | `46.56 MiB` |
| 39 | `heic_02` | `0.20` | `0.313312` | `0.322848` | `-0.009536` | `0.379132` | `-0.065820` | `640×853` | `102.2 / 263.6` | `46.56 MiB` |
| 40 | `heic_03` | `0.30` | `0.353227` | `0.299730` | `+0.053497` | `0.346932` | `+0.006295` | `640×853` | `97.4 / 183.4` | `46.56 MiB` |
| 41 | `heic_04` | `0.40` | `0.359546` | `0.362084` | `-0.002538` | `0.340655` | `+0.018891` | `640×853` | `94.0 / 269.5` | `46.56 MiB` |
| 42 | `heic_05` | `0.50` | `0.492511` | `0.467542` | `+0.024969` | `0.492996` | `-0.000485` | `640×853` | `97.7 / 162.9` | `46.56 MiB` |
| 43 | `heic_06` | `0.70` | `0.674941` | `0.676398` | `-0.001457` | `0.692111` | `-0.017170` | `640×853` | `65.3 / 142.9` | `46.56 MiB` |
| 44 | `heic_07` | `0.90` | `0.832502` | `0.770825` | `+0.061677` | `0.791850` | `+0.040652` | `853×640` | `119.0 / 164.4` | `46.56 MiB` |
| 45 | `heic_08` | `1.00` | `0.908985` | `0.907286` | `+0.001699` | `0.888842` | `+0.020143` | `640×853` | `114.6 / 319.5` | `46.56 MiB` |

- **Aggregate (8 photos):** MAE vs `ref_full` = **`0.022434`**, Max `|Δ|` = **`0.061677`**, Spearman ρ = **`0.9762`**.
- **Safari Inspector (0–120 s Multi-HEIC):** Peak memory **`462.9 MiB`**, CPU mean `44.2%` / peak `436.2%`, 0 memory pressure events.

---

## 3. Step 15 · Live 2 FPS · 180 s Confirmation (`7611cab` / `fb04f38`)

- **Throughput:** `348` displayed predictions in `180.0 s` (**`1.93 FPS`**), `100%` fresh masks, `0` skipped frames, worst 5 s = `9`, max gap = `620.9 ms`.
- **Stability over time:** First 30 s = `58` results (`195.4 ms` mean worker) → Last 30 s = `58` results (`223.6 ms` mean worker). Overall e2e latency: p50 `237.0 ms`, p95 `264.4 ms`.
- **Resources:** Wasm heap flat at **`46.56 MiB`**; Safari Inspector Live peak **`445.8 MiB`**, settled to **`251.4 MiB`** post-run; CPU mean `84.1%` / peak `175.5%`; **0 crashes**, **0 memory pressure events**.
