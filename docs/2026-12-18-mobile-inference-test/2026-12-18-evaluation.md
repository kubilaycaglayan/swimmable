# Phase 4 Evaluation & Decision · iPhone 13 Pro Trial · 18 December 2026

**Session ID:** `753f736a-75b5-4221-bd0d-1c0352c825f2` (11:29:16–13:24:22 UTC, `finish` confirmed at batch 545 / seq 1032).
**Device & conditions:** iPhone 13 Pro, iOS 18.7, installed standalone PWA (`crossOriginIsolated=true`), Low Power Mode **off**, **plugged in**, **Wi-Fi**, thermal impression **normal** except **mild-to-hot** during the back-to-back 3-minute live runs through the end.
**Builds observed during session:** `999c223` (11:29) → `1e5e72a` (11:59) → `12d73b0` (12:12) → `da8a3a5` (12:54) → **`7611cab`** (13:01, deployed live to fix the MT Wasm `simpleomp` spin-barrier race).
**Runtime binaries:** MT 2-thread SIMD (`ncnn-worker-mt.wasm`, no Relaxed SIMD on iOS 18.7) and ST 1-thread control (`ncnn-worker-st.wasm`).
**Data completeness:** 527/545 batches received (998/1032 events, 0 attachments, 5 logged `evidence_gap` markers across page reloads, `lost=5`). All 4 Safari Inspector recordings are valid and contain both Memory and CPU timelines covering UI steps 1–13, 14–16, 18–31, and 33–37 (step 32 was Inspector-off by design; step 17 Reverse 1 FPS 180 s was skipped).

---

## Decision · Phase 4 CLOSED (PASS · 21 December 2026)

**Verdict: PASS — Adopt 1024 px HEIC stills, close Phase 4, and proceed to Phase 5.**
- **21 Dec follow-up completed ([2026-12-21-multi-heic-evaluation.md](2026-12-21-multi-heic-evaluation.md)):**
  - Confirmed one clean uninterrupted 3-minute 2 FPS Live run on `7611cab`/`fb04f38` (`348` results / `1.93 FPS`, 0 crashes, 0 memory pressure events, flat `46.56 MiB` Wasm heap, Safari settled `251.4 MiB`).
  - Tested 8 Display P3 HEICs at 640 px (`fb04f38`) and 1024 px (`d8186ed`); 1024 px improved MAE `0.0224 → 0.0203`, max `|Δ|` `0.0617 → 0.0467`, brought `02-original.HEIC` to `+0.0176` (PASS), kept ρ `0.9762` and flat `46.56 MiB` Wasm heap with no latency penalty (`346.7 ms` median e2e).
- **Accepted by owner:** Sustained 2 FPS counts of `344`, `341`, and `348` (`1.89–1.93 FPS`) and 1024 px HEIC accuracy are accepted. Ready for **Phase 5** (cleanup, redeploy, and short phone acceptance check).

---

## Acceptance Gate Scorecard

| Gate | Requirement | Result | Status |
|---|---|---|---|
| Reference JPEG (`01-reference.jpg`) | `0.581` ± `0.010` | `0.583093` (15/15 identical, Δ `0.0021`) | **PASS** |
| Small & No-water controls | `03-small` within `0.010`; `04-no-water` exact | `0.477488` (2/2 identical); `No water` exact | **PASS** |
| Original HEIC (`02-original.HEIC`) | `0.572122` ± `0.020` (provisional) | `0.596225` at `640×853` (10/10 identical, Δ `0.0241`) | **FAIL** |
| Sustained 2 FPS #1 (Step 15, 180 s) | ≥ 360 displayed (≥ 2.00 FPS) | `344` displayed (`1.91 FPS`, worst 5 s = `9`, maxGap `702.8 ms`) | **FAIL** |
| Sustained 2 FPS #2 (Step 16, 180 s) | ≥ 360 displayed (≥ 2.00 FPS) | `341` displayed (`1.89 FPS`, worst 5 s = `9`, maxGap `954.7 ms`, thermal throttle) | **FAIL** |
| Wasm heap stability | Flat across repeated equal work | Flat: `42.0 MiB` ready, `46.56 MiB` live/HEIC, `81.44 MiB` 12 MP JPEG (0 growth) | **PASS** |
| Safari settled memory | No persistent upward trend on equal work | Capture 1/5/10 idle: `296.7 → 297.8 → 299.6 MiB`; HEIC: `298.8 → 240.0 → 225.1 MiB`; JPEG: `244.7 → 277.3 → 275.2 MiB` | **PASS** |
| No crashes / unexpected reloads | Zero crashes on deployed runtime | 7 `Error: unwind` crashes pre-`7611cab`; **0 crashes** on `7611cab` (5 peak runs), 180 s untested on `7611cab` | **CONDITIONAL** |
| Camera teardown & recovery | Tracks ended, 0 preview inference, clean background return | 10/10 Capture tracks `ended`, 0 preview scores, 86.5 s background return clean, 3/3 recovery cycles completed (1 `page_error` in Cycle 3) | **PASS** |
| CPU & heat | Review CPU and heat together | Cool 2 FPS: `61–70%` CPU; thermally throttled 2nd 180 s: `93%` mean (`127%` last 30 s), mild-to-hot | **WARN** |

---

## Forecast Scoring · Pre-trial Predictions vs Phone Actuals

| Workload | Forecast latency / Wasm heap | Phone actual latency / Wasm heap | Latency error | Band check |
|---|---|---|---|---|
| Live replay, 1 fresh + 2 tracked, MT (Step 34) | `125 ms (90–185)` / `40–55 MiB` | `73.2 ms` mean worker (`33.5 ms` p50, `160.8 ms` p95, `11.53` res/s, `13.94` compute FPS) / `46.56 MiB` | **-41.4%** (faster) | Latency faster than band; heap **in band** |
| Everyday live, fresh mask, MT (Steps 12–15, cool) | `265 ms (200–400)` / `40–55 MiB` | `153.6–165.6 ms` mean worker (`180–191 ms` e2e p50; throttled Step 16: `240.2 ms` mean) / `46.56 MiB` | **-37.5% to -42.0%** (cool) | Cool latency faster than band; heap **in band** |
| 12 MP JPEG, MT (Step 2) | `390 ms (295–590)` / `75–95 MiB` | `181.7 ms` warm mean worker (`176.2 ms` e2e warm med, `335.1 ms` cold) / `81.44 MiB` | **-53.4%** (faster) | Latency faster than band; heap **in band** |
| 12 MP JPEG, ST fallback | `550 ms (365–735)` / `75–95 MiB` | Not tested (ST control was Live 2 FPS 30 s: `371.8 ms` worker / `45.81 MiB` heap) | Unmatched | N/A |

---

## Per-Mode Performance, Memory & CPU Summary

### Startup & Still/Capture Workloads (MT 2T)

| Step / Mode | Count & Dims | Cold / Warm e2e latency (ms) | Warm worker (ms) | Wasm heap (MiB) | Safari Mem peak / post-idle (MiB) | Safari CPU mean / peak |
|---|---|---|---|---|---|---|
| 01 · Setup (cold → cached restart) | gen 1 → gen 2 | `6,325 ms` cold (`4,379 ms` fetch) / `5,521 ms` warm | — | `42.00` | `224.6` / `137.2` (30 s idle) | `4.8%` / `49.0%` |
| 02 · Reference JPEG x10 | 10 (`3024×4032`) | `335.1` / `176.2` med (`221.2` p95) | `181.7` | `81.44` | `323.4` / `275.2` (60 s idle) | `8.4%` / `184.2%` |
| 03 · Original HEIC x10 | 10 (`640×853`) | `466.3` / `297.5` med (`348.4` p95) | `160.0` | `46.56` | `429.4` / `225.1` (60 s idle) | `12.1%` / `346.3%` |
| 04–08 · Alternating & No-water | 5 (`224²` / `12 MP`) | `151.5–279.4` | `149.0–274.0` | `42.0 → 81.44` | `382.9` / `291.7` | `20–33%` / `138.9%` |
| 09 · Capture preview only (30 s) | 0 predictions | — | — | — | `373.4` / `292.4` | `8.3%` / `61.2%` |
| 10 · Capture aim at waves x10 | 10 (`640×1138`) | `203.4` / `183.9` med (`220.8` p95) | `159.9` | `81.44` | `337.9` / `299.6` (60 s idle) | `5.2%` / `90.2%` |
| 29 · Capture after 86.5 s background | 1 (`640×1138`) | `315.5` | `295.9` | `46.56` | `388.0` / `329.0` | `23.3%` / `64.6%` |

### Live, Control & Optional Limits Runs

| Step / Mode | Runtime | Displayed / Active | Avg FPS (Compute FPS) | Worst 5 s / Max gap | e2e p50 / p95 (ms) | Wasm heap (MiB) | Safari Mem peak (MiB) | Safari CPU mean / peak |
|---|---|---|---|---|---|---|---|---|
| 11 · Live preview baseline (30 s) | — | 0 / 30 s | — | — | — | — | `307.5` | `4.1%` / `34.0%` |
| 12 · Live 1 FPS (30 s) | MT 2T | 30 / 30.0 s | `1.00` (`6.62`) | `5` / `1,075.5 ms` | `181.1` / `221.3` | `81.44` | `317.4` | `39.9%` / `100.5%` |
| 13 · Live 2 FPS (30 s) | MT 2T | 58 / 30.0 s | `1.93` (`6.50`) | `9` / `580.1 ms` | `182.4` / `225.2` | `81.44` | `338.2` | `61.0%` / `112.6%` |
| 14 · Live 1 FPS (180 s, completed) | MT 2T | 177 / 180.0 s | `0.98` (`6.61`) | `4` / `1,084.4 ms` | `183.3` / `202.6` | `46.56` | `199.5` | `38.3%` / `154.8%` |
| 15 · Live 2 FPS (180 s) | MT 2T | 344 / 180.0 s | `1.91` (`6.17`) | `9` / `702.8 ms` | `190.8` / `234.1` | `46.56` | `218.4` | `69.5%` / `171.1%` |
| 16 · Live 2 FPS Reverse (180 s) | MT 2T | 341 / 180.0 s | `1.89` (`4.34`) | `9` / `954.7 ms` | `234.3` / `404.4` | `46.56` | `237.0` | `93.2%` / `265.0%` |
| 18 · Interaction (45 s, 2 FPS) | MT 2T | 86 / 45.0 s | `1.91` (`6.37`) | `9` / `628.0 ms` | `179.9` / `195.6` | `46.56` | `287.4` | `63.0%` / `129.8%` |
| 31 · Single thread control (30 s, 2 FPS) | **ST 1T** | 57 / 30.0 s | `1.90` (`2.70`) | `9` / `784.2 ms` | `382.7` / `432.3` | `45.81` | `501.5` (2 MP) | `65.7%` / `164.6%` |
| 32 · Inspector-off control (30 s, 2 FPS) | MT 2T | 57 / 30.0 s | `1.90` (`6.13`) | `9` / `557.1 ms` | `192.1` / `196.5` | `46.56` | *(off)* | *(off)* |
| 33 · Limits · Replay fresh (15 s, `7611cab`) | MT 2T | 90 / 15.0 s | `6.00` (`6.11`) | `29` / `195.1 ms` | `166.4` / `180.4` | `46.56` | `263.6` | `176.8%` / `210.7%` |
| 34 · Limits · Replay 1:2 mixed (15 s, `7611cab`) | MT 2T | 173 / 15.0 s | `11.53` (`13.94`) | `57` / `255.9 ms` | `33.5` / `160.8` | `46.56` | `331.2` (1 MP) | `177.6%` / `192.7%` |
| 35 · Limits · Adaptive 10 FPS (15 s, `7611cab`) | MT 2T | 102 / 15.0 s | `6.80` (`8.67`) | `31` / `261.2 ms` | `158.5` / `187.3` | `46.56` | `169.3` | `70.5%` / `200.3%` |
| 36 · Limits · Adaptive 20 FPS (15 s, `7611cab`) | MT 2T | 100 / 15.0 s | `6.67` (`7.30`) | `29` / `218.0 ms` | `171.7` / `189.3` | `46.56` | `180.0` | `76.2%` / `209.0%` |
| 37 · Limits · Fresh 20 FPS (15 s, `7611cab`) | MT 2T | 90 / 15.0 s | `6.00` (`6.38`) | `28` / `200.0 ms` | `174.3` / `203.2` | `46.56` | `279.0` | `124.0%` / `218.3%` |

*Incremental CPU above preview baseline (`4.1%`):* ~`34%` CPU per result/s at 1 FPS (`34.2% / 0.98`), ~`34%` CPU per result/s at cool 2 FPS (`65.4% / 1.91`), rising to ~`47%` CPU per result/s under thermal throttling (Step 16).

---

## Thermal Drift, Anomalies & Gaps

- **Thermal throttling during back-to-back 180 s runs:** Step 14 (1 FPS) stayed steady (`154.0 → 154.0 ms` worker, `38.5 → 41.5%` CPU). Step 15 (first 2 FPS 180 s) drifted slightly (`157.7 → 189.6 ms` worker, `69.1 → 73.0%` CPU). Step 16 (immediate second 2 FPS 180 s, after 6+ min continuous load) throttled sharply (`164.4 → 330.1 ms` worker, `63.7 → 126.9%` CPU).
- **`Error: unwind` crashes (resolved in `7611cab`):** 7 crashes occurred before `7611cab` (Step 14 ×3, Step 32 ×1, Step 33 ×1, Step 35 ×2) with zero Safari `memoryPressureEvents` preceding them—confirming a threading/Wasm race rather than OOM. After `7611cab` fixed the `simpleomp` spin-barrier use-after-return race, 0 crashes occurred across all 5 high-load Limits runs.
- **Memory pressure events:** 2 `critical` events fired near the end of Step 31 (ST 1T control, `501.5 MiB` peak) and 1 fired at the very end of Step 34 (Replay 1:2, `331.2 MiB`), without crashing or reloading the page.
- **Evidence gaps & skipped step:** 5 `evidence_gap` markers (18 missing batch numbers, `lost=5`) correspond to the 5 mid-session page reloads/deployments. Step 17 (Reverse 1 FPS 180 s, exempt from 2 FPS threshold) was skipped. One `page_error` occurred in Cycle 3 Live (Step 27, 3.8 s gap, block still completed).
