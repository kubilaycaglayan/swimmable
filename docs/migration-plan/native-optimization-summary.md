# Native ncnn Worker Optimization Summary

## Overall (`3e842b5` → `79e516e`)

| Workload          | Median Latency                                 | Avg CPU / req                     | Peak RSS (VmHWM)              | Idle RSS                     |
| ----------------- | ---------------------------------------------- | --------------------------------- | ----------------------------- | ---------------------------- |
| JPEG/MPO (10 req) | 415.6 → 295.9 ms (**-28.8%**)                  | 1,343–1,365 → 997.2 ms (**-27%**) | 204.4 → 201.5 MiB (**-1.4%**) | 54.8 → 47.5 MiB (**-13.3%**) |
| HEIC (10 req)     | 704.3 / 846.2 → 452.8 ms (**-35.7% / -46.5%**) |                                   | 216.3 → 211.4 MiB (**-2.3%**) | 74.0 → 64.2 MiB (**-13.4%**) |

## Chronological Changes

| #  | Commit    | Optimization                                   | Latency (JPEG/MPO)    | Latency (HEIC)        | CPU                              | Peak RSS (JPG / HEIC)  | Idle RSS (JPG / HEIC)      |
| -: | --------- | ---------------------------------------------- | --------------------- | --------------------- | -------------------------------- | ---------------------- | -------------------------- |
| 0  | `3e842b5` | Baseline (initial ncnn worker)                 | 415.6 ms              | 846.2 ms (704.3 init) | 1,343 ms/req                     | 204.4 / 216.3 MiB      | 54.8 / 74.0 MiB            |
| 1  | `3e842b5` | Post-request `malloc_trim(0)`                  |                       |                       |                                  | 215.5 MiB HEIC (-0.4%) | 65.1 MiB HEIC (**-12.0%**) |
| 2  | `1c5af88` | Parallel HEIC tiles + `MALLOC_ARENA_MAX=1`     |                       | 513.7 ms (**-39.3%**) |                                  | 216.7 MiB HEIC (-0.1%) | ~66.5 MiB HEIC (steady)    |
| 3  | `94a7b7b` | Overlap diagnostic JPEG write with regression  | 401.0 ms (**-7.6%**)  | 485.2 ms (**-3.4%**)  |                                  |                        |                            |
| 4  | `c872f6e` | Tiled JPEG/MPO EXIF rotation (32-row)          | 394.4 ms (**-1.8%**)  |                       | 83.3 ms scanline (**-8.6%**)     |                        |                            |
| 5  | `764d766` | FP16 model execution                           | 417.1 ms (**-7.4%**)  |                       |                                  | 204.9 MiB (-0.5%)      | 48.2 MiB (**-2.4%**)       |
| 6  | `e8b6703` | Direct RGB-to-ncnn tensor normalization        | 410.3 ms (**-3.4%**)  |                       |                                  | 201.5 MiB (-1.5%)      | 47.7 MiB (**-2.8%**)       |
| 7  | `ff4dad1` | In-memory model JPEG round-trip                |                       |                       |                                  |                        |                            |
| 8  | `4eae762` | Skip RGB buffer zero-fill                      | 419.9 ms (**-3.8%**)  |                       |                                  |                        |                            |
| 9  | `57fbe90` | Batched JPEG scanlines & specialized transpose | 382.2 ms (**-9.4%**)  |                       | 1,329 ms/req (-1.1%; dec -30.7%) |                        |                            |
| 10 | `268d509` | Pipelined JPEG decode + transpose thread       | 369.2 ms (**-3.2%**)  |                       | 1,313 ms/req (+1.0%)             |                        |                            |
| 11 | `79e516e` | Request-scoped 48 MiB mmap activation pool     | 295.9 ms (**-21.5%**) | 452.8 ms (**-10.7%**) | 997.2 ms/req (**-27.0%**)        |                        |                            |
