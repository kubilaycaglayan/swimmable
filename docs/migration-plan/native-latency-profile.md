# Native latency profile — 2026-12-09

## Method

An opt-in `SWIMMABLE_PROFILE_LATENCY=1` build records wall and process CPU time
for every inference stage on stderr. The JSON Lines result contract is unchanged.
`scripts/native-latency-profile.py` ran a warmed persistent native server on the
local Intel i7-8750H, with four ncnn/OpenCV threads, pinned ncnn artifacts, and
production diagnostics. Each main result below is the median of 20 repeated
requests after three warm-up requests, using the same 12 MP photo. Private
reports and original images are under `.private/native-latency/`.

The main table uses one exclusive outer stage per row. Nested timings, such as
HEIF pixel decoding within image decoding, must not be added to the outer
stages. Medians of separate stages do not necessarily sum to the median total.

| Wall time, median | HEIF | JPEG | MPO |
| --- | ---: | ---: | ---: |
| Whole request | 836.0 ms | 434.2 ms | 430.8 ms |
| Decode original | 524.5 ms | 107.3 ms | 111.0 ms |
| Segmentation model | 235.6 ms | 241.1 ms | 238.2 ms |
| Segmentation resize and normalization | 11.7 ms | 19.2 ms | 12.1 ms |
| Crop selection and preparation | 7.8 ms | 7.9 ms | 7.8 ms |
| Diagnostic source JPEG | 24.1 ms | 25.4 ms | 25.4 ms |
| Diagnostic mask PNGs | 2.9 ms | 2.9 ms | 2.9 ms |
| Regression model | 22.5 ms | 22.5 ms | 22.6 ms |

The HEIF request is dominated by original-image decoding (about 63%) and
segmentation (about 28%). JPEG/MPO requests are dominated by segmentation
(about 55%) and original-image decoding (about 25%). The model-input JPEG
round-trip is about 1 ms; the crop selection and Lanczos resize are about
3.6–3.7 ms and 4.0 ms respectively. Protocol and post-request allocator
trimming are under 1 ms each.

## Decode detail

- HEIF: `heif_decode_image` pixel decoding takes **490.9 ms median** (326.6–624.3
  ms across 20 requests). RGB allocation is 17.0 ms, decoder release 6.8 ms,
  RGB copy 3.5 ms, and `malloc_trim` 4.4 ms. Container reading is 1.6 ms.
- JPEG: scanline decode plus RGB/orientation conversion takes **90.2 ms**;
  RGB allocation takes 17.0 ms. MPO uses the same JPEG decoder and takes
  93.6 ms for scanlines.
- HEIF has substantial request-to-request variation: total request range
  **664–987 ms**, mainly tracking pixel decoding. JPEG's range is **422–466 ms**.
  HEIF pixel decoding uses about 532 ms of process CPU for 491 ms wall time;
  ncnn segmentation uses about 885 ms of process CPU for 236 ms wall time.

## Segmentation detail

An isolated ncnn build with `NCNN_BENCHMARK=ON` measured eight requests after
two warm-ups on the JPEG fixture. It found 228 segmenter layers: **233.9 ms**
median summed layer time versus **235.7 ms** for the enclosing extraction.
The largest layer-type totals were convolution **53.5 ms**, attention **43.4 ms**,
reshape **33.8 ms**, concat **27.3 ms**, GEMM **19.0 ms**, and permute **17.7 ms**.
The two largest individual layers were `convrelu_0` **39.4 ms** and `cat_0`
**27.3 ms**. This is a separate profiling build; its per-layer times should
not be substituted for the normal build's whole-request timings.

GNU gprofng also sampled 30 HEIF requests. Its call stacks independently
located CPU activity in libde265, ncnn matrix/convolution functions, and
OpenMP worker code. The system's `perf_event_paranoid=4` blocks `perf`, so
gprofng was used instead. The sampled profile is exploratory; the timed
stages above are the source for wall-time attribution.

## Cross-checks and limits

The HEIF profile produced score `0.5721224546432495` and the exact known CPU
model-input JPEG hash `25611a5dee08e47160ab2b109b4660f2f9e5eefc7e3683376413a641846ceef1`.
The JPEG and MPO model-input JPEGs also matched their saved CPU goldens.
An uninstrumented 20-request HEIF run had a **746.5 ms** median, within the
large HEIF run-to-run range. An alternating diagnostics-on/off run found a
**27.7 ms** median paired difference after subtracting each request's decode
time; the direct diagnostic stages totaled about **26.4 ms**. Diagnostics
are not the cause of the HEIF/JPEG latency gap.

These measurements cover one 12 MP HEIF, one JPEG and one MPO image on the host,
not a packaged worker or the whole supported-format range. HEIF decoder library
internals are not symbolized well enough here to attribute its 491 ms pixel
decode further. The previous 704 ms matched HEIF benchmark and the present
836 ms median differ with HEIF decode variability and run conditions; they
agree on the dominant stages. Retain the unmodified production benchmark for
acceptance comparisons.

## Diagnostic JPEG overlap — 2026-12-09

After the parallel HEIC tile change, the source diagnostic JPEG write and
regression inference are independent once the crop is prepared. The native
server now starts the diagnostic write asynchronously, runs the model-input
round trip and regression, then joins the write before responding. The source
image remains alive until the write completes. With diagnostics disabled, it
is released immediately after crop preparation as before.

Matched, diagnostics-enabled host runs used `MALLOC_ARENA_MAX=1`, the same pinned
models and photo inventory, and persistent servers. Each HEIC run repeated the
same 12 MP photo 20 times. The second pair reversed the build order:

| Run | Serial diagnostic median | Overlapped median | Difference |
| --- | ---: | ---: | ---: |
| HEIC pair 1 | 502.5 ms | 485.2 ms | 17.3 ms faster |
| HEIC pair 2 | 495.5 ms | 487.5 ms | 8.0 ms faster |
| Ten historical JPEG/MPO photos | 434.0 ms | 401.0 ms | 33.0 ms faster |

An opt-in stage profile of the overlapped HEIC path, after three warm-ups and
over 20 requests, measured **480.3 ms** median total. The source diagnostic
JPEG took 27.5 ms and regression took 23.6 ms as concurrent stages; do not add
these to estimate total wall time. HEIC decode took 185.6 ms and segmentation
took 232.2 ms. The two HEIC pairs had native process high-water RSS of
216.8 versus 216.8 MiB and 217.2 versus 216.6 MiB (serial versus overlap).
The ten-photo run measured 203.5 versus 205.0 MiB. All 250 output files
compared byte-for-byte across paired runs, and all scores matched exactly.

Reports are under `.private/native-latency/overlap-*`. These are host native
server measurements; packaged worker latency and memory acceptance remain open.
