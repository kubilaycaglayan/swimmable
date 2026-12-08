# Memory measurements in server

Measured: 2026-12-08, 16:22 UTC.

## Machine

| Component | Details |
| --- | --- |
| CPU | Intel Core i7-8750H @ 2.20 GHz; 6 cores, 12 logical CPUs |
| System RAM | 30.69 GiB |
| GPU | NVIDIA GeForce GTX 1050; 4,096 MiB VRAM |
| NVIDIA driver | 580.196.07 |
| OS | Ubuntu 26.04.1 LTS; Linux 7.0.0-44-generic; x86_64 |
| Container runtime | Python 3.14.10; ONNX Runtime GPU 1.26.0 |

## Measurement

- Production fast-v2.2 CUDA pipeline, four inference threads, diagnostic image writes enabled.
- Input: `IMG_7792.HEIC`, 3024 × 4032 pixels, 665,474 bytes.
- Ten predictions using reused model sessions; all returned waviness **0.572122**.
- RAM is the isolated inference process's RSS, including resident shared mappings. It excludes other services, the sampler, supervisor, and GPU VRAM; it is **not total system RAM**.
- RAM sampling: median **1.11 ms**, p99 **1.50 ms**, maximum gap **4.03 ms**.
- CPU: approximately 50 ms windows from 10 ms accounting ticks; **100% = one logical CPU**. Peaks shorter than the sampling windows may be missed.

## Results

| Phase | Duration | CPU average | CPU peak, ~50 ms | Peak RAM | RAM after idle |
| --- | ---: | ---: | ---: | ---: | ---: |
| Startup and warm-up | 4,500 ms | 149% | 1,149% | 1,034 MiB | 1,034 MiB |
| Prediction 1 | 439 ms | 150% | 356% | 1,240 MiB | 1,094 MiB |
| Prediction 2 | 346 ms | 159% | 376% | 1,264 MiB | 1,077 MiB |
| Prediction 3 | 361 ms | 147% | 379% | 1,283 MiB | 1,096 MiB |
| Prediction 4 | 340 ms | 141% | 334% | 1,301 MiB | 1,114 MiB |
| Prediction 5 | 350 ms | 151% | 398% | 1,318 MiB | 1,131 MiB |
| Prediction 6 | 373 ms | 145% | 336% | 1,318 MiB | 1,131 MiB |
| Prediction 7 | 375 ms | 160% | 380% | 1,336 MiB | 1,149 MiB |
| Prediction 8 | 357 ms | 140% | 334% | 1,336 MiB | 1,149 MiB |
| Prediction 9 | 346 ms | 144% | 374% | 1,353 MiB | 1,166 MiB |
| Prediction 10 | 357 ms | 143% | 315% | 1,353 MiB | 1,166 MiB |

Idle periods were one second between predictions and 30 seconds after prediction 10.

**Peak RSS: 1,353 MiB.** Final idle RSS remained **1,166 MiB**, approximately **133 MiB above the warmed baseline**. This run establishes memory retention, not its cause. Median prediction duration: **357 ms**.

The separate sampler averaged **46% of one CPU core**, excluded from the table. Instrumentation may affect timings.

## Reproduction and artifacts

Run `bash scripts/measure-server-resources.sh` from the repository root.

Original artifacts: `.private/experiments/server-resources-20261208T162237Z/` (`summary.json`, `samples.csv`, `cpu-50ms.csv`, `events.jsonl`, `timeline.png`, and `host-metadata.json`).
