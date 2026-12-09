# Native inference implementation

Status: native tensor, crop and photo parity pass on the historical corpus. Worker integration, supported-format coverage, packaged memory and latency acceptance remain open.

`dependencies.json` pins ncnn and the converter binary. `comparison.json` freezes
comparison tolerances before native measurements. Private photographs, tensors,
model weights and converted artifacts stay under `.private/`.

Reference capture uses the existing worker image in a separate container:

```sh
python3 scripts/native-inventory.py --output .private/native-reference/inventory-001.json
docker run --rm --network none -v "$PWD:/app" -w /app swimmable-worker \
  python scripts/native-reference.py \
  --inventory .private/native-reference/inventory-001.json \
  --output .private/native-reference/capture-full-001
```

Use fresh output paths on every run. The captured image ID and package versions
are in `docs/migration-plan/native-reference-results.json`. Reference tracing
adds disk writes and overhead; its timing fields are not benchmark results.

Conversion:

```sh
python3 scripts/convert-native.py \
  --converter .private/native-tools/lib/python3.12/site-packages/pnnx/pnnx \
  --models .private/model-fast-v2.2 \
  --output .private/native-conversion/pinned-001
```

The converter does not support the segmenter's final ArgMax and uint8 cast.
`src/mask_layers.h` implements these specific pinned graph semantics. This
must pass exact mask comparison; successful conversion alone proves nothing.

Build ncnn at the locked revision with CPU execution and install it to a private
prefix before configuring this project. This checkout's local OpenCV 5.0.0
build is at revision `40738fb16ceddb5fb3fea747585f7ce6abb0605b` and is
installed under the same prefix; the exact minimal packaged build flags are
in `backend/Dockerfile.worker-native`:

```sh
cmake -S .private/native-tools/ncnn -B .private/native-tools/ncnn-build \
  -DCMAKE_BUILD_TYPE=Release -DNCNN_VULKAN=OFF -DNCNN_BUILD_TOOLS=OFF \
  -DNCNN_BUILD_EXAMPLES=OFF -DNCNN_BUILD_BENCHMARK=OFF -DNCNN_BUILD_TESTS=OFF
cmake --build .private/native-tools/ncnn-build -j 4
cmake --install .private/native-tools/ncnn-build --prefix "$PWD/.private/native-install"
cmake -S native -B .private/native-build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$PWD/.private/native-install"
cmake --build .private/native-build -j 4
```

The probe accepts raw little-endian float32 tensors. The parity runner converts
saved NumPy tensors and runs each model in a separate process:

```sh
.private/native-tools/bin/python scripts/native-model-parity.py \
  --reference .private/native-reference/capture-full-001 \
  --models .private/native-conversion/pinned-001 \
  --probe .private/native-build/model-probe \
  --output .private/native-parity/run-001
```

A standalone photo run is now available:

```sh
SWIMMABLE_MMAP=1 .private/native-build/swimmable-infer \
  .private/native-conversion/pinned-001 photo.jpg output.jpg diagnostics-dir
```

`SWIMMABLE_MMAP=1` uses the Linux activation allocator. It is a host adapter;
the core can use another allocator in WebAssembly. The CLI currently supports
JPEG/MPO, PNG and the tested HEIF fixture. HEIF decoding uses libheif with the
libde265 plugin, one codec thread and a Linux allocator trim after each decode.
Set `SWIMMABLE_HEIF_DECODER=ffmpeg` to compare the FFmpeg plugin. AVIF can be
decoded with the dav1d plugin, but its RGB pixels differ from Pillow on the
new fixture; see `docs/migration-plan/native-avif-gap.json`. Additional
API-recognized formats require codec adapters.
Diagnostic PNG pixels match the Python reference; PNG bytes differ.

The persistent server uses version 1 JSON Lines and verifies its pinned param/bin
hashes before readiness. The Python worker selects it with
`INFERENCE_RUNTIME=native`; `INFERENCE_RUNTIME=onnx` remains the default and
rollback switch. The server binary must be built inside the target worker image
or a compatible build environment, since the current host binary uses newer
Linux system libraries than the existing Debian worker image.

Run the diagnostics-enabled, reused-process local check with:

```sh
PYTHONPATH=. python3 scripts/native-server-benchmark.py \
  --inventory .private/native-reference/inventory-001.json \
  --reference .private/native-reference/capture-full-001 \
  --executable .private/native-build/swimmable-server \
  --models .private/native-conversion/pinned-001 \
  --output .private/native-benchmark/diagnostics-10-001
```

The first ten historical photos produced matching JPEGs and diagnostic pixels;
see `docs/migration-plan/native-server-benchmark.json`. This run does not
establish the plan's matched-input latency or memory acceptance thresholds.

For the recorded matched HEIF photo, the ten-repeat diagnostics-enabled run is
in `docs/migration-plan/native-matched-benchmark.json`. The score agrees with
the pinned CPU and CUDA reference within 5e-7, decoded RGB pixels match
Pillow exactly, and the saved model-input JPEG matches the fresh CPU reference
byte-for-byte. Peak RSS is 216.32 MiB and median request time is 704.33 ms;
both exceed the plan's relative acceptance thresholds. The historical score
for this photo is from an older model and is excluded from pinned-model parity.

The opt-in image is defined in `backend/Dockerfile.worker-native` and
`compose.native.yaml`. Build it with
`docker compose -f compose.yaml -f compose.native.yaml build worker`.
Its native artifacts are mounted read-only at `/native-models`; the server
checks their pinned hashes before readiness. Keep the original Compose worker
image for rollback. The native image build and packaged parity must pass before
replacing a running worker. For rollback, select the original Compose file,
set `INFERENCE_RUNTIME=onnx`, and run `docker compose up -d --no-deps worker`.
