# Phase 3 Online Research & Experiment Log

Log every online research query, discovered clue (GitHub issues, Emscripten docs, WebKit/Safari blogs, forums), hypothesis, and measured before/after result (RAM, peak, accumulation, latency, CPU, parity) here. **Rules:** do not stop at a single clue; test every relevant clue **one by one in isolation**; record exact results for all trials; **adopt every clue that improves RAM without regressing CPU, latency, stability, or parity (`|Δscore| ≤ 0.01`)**.

---

## Planned Research Tracks

| Track | Target Questions / Search Queries | Sources to Check |
| --- | --- | --- |
| **A. ncnn Wasm & SegFormer RAM** | Why does `segformer-b0` spike +197 MiB in ncnn? Effect of `use_fp16_storage`, `use_packing_layout`, `use_local_pool_allocator`, `opt.lightmode`, and `ncnnoptimize` graph fusion on peak activation RAM | `Tencent/ncnn` GitHub issues/discussions/wiki, PNNX issues |
| **B. ncnn Weight Loading Memory** | `load_model(const unsigned char*)` vs `DataReader` vs `ncnn2mem`: can raw weight buffers be freed after `create_pipeline` packing, or does zero-copy avoid duplication? | `Tencent/ncnn` source & GitHub issues |
| **C. Emscripten Allocator & Heap Growth** | `-sMALLOC=emmalloc` vs `dlmalloc` vs `mimalloc`, `-sMEMORY_GROWTH_LINEAR_STEP`, `-sSTACK_SIZE`, `-sPTHREAD_POOL_SIZE` overhead, and avoiding permanent Wasm heap high-water marks | Emscripten docs/issues, WebAssembly GitHub |
| **D. iOS Safari WebKit Wasm RAM** | Safari `SharedArrayBuffer` / Web Worker / pthreads memory overhead, WebContent vs GPU process memory, Jetsam limits on 3–4 GB iOS devices | WebKit blog/bugzilla, StackOverflow, HN/dev forums |

---

## Findings & Experiment Ledger

| # | Date | Clue / Hypothesis | Source URL | Tried? | Before → After (Heap / Peak / Latency / ΔScore) | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | — | *(To be populated by Phase 3 agent during Step 0 & iterations)* | — | Pending | — | — |
