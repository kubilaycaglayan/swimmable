# Native core boundary for a later installed PWA

The current Linux build separates model execution (`native/src/models.cpp`), crop
selection (`native/src/crop_selector.cpp`), image transforms
(`native/src/preprocess.cpp`), and orchestration (`native/src/inference.cpp`)
from JSON Lines and process supervision (`native/src/server.cpp`,
`backend/native_inference_service.py`). The inference functions take owned RGB
bytes, masks and model tensors; they do not access the database or Python.

A WebAssembly port can expose an asynchronous `initialize(model bytes)` and
`predict(encoded image bytes, diagnostics flag)` API. The browser host would
provide encoded-image decoding, EXIF orientation, output persistence and worker
threading. Model buffers should be fetched once, checked against the pinned
manifest hashes, and retained in a dedicated Web Worker. The result should
contain the same score, timing fields and public error state as the Linux
protocol; diagnostics can be returned as byte buffers or omitted when disabled.

Before that port, split the file-path API in `inference.cpp` into buffer-based
codec and output callbacks. Keep `Image` ownership explicit and use the same
crop selector and tensor transforms. `malloc_trim`, libheif, libjpeg, libpng,
libexif, OpenSSL file hashing, POSIX RSS sampling and subprocess management are
Linux adapter details. OpenCV resizing and ncnn currently compile as native
static libraries; their WebAssembly build size, SIMD behavior and numeric parity
must be measured. Browser codecs may produce different HEIF/JPEG pixels, so
pixel-level fixtures and the saved JPEG round-trip remain required parity gates.

This is an adaptation path, not evidence of browser compatibility. Safari iOS
memory limits, threading support, file-system persistence, model download size,
HEIF availability and cold-start latency need device measurements in the PWA
rewrite. The Linux image decoder currently handles JPEG, PNG and the tested
HEIF fixture; AVIF and the other API-recognized formats need codec adapters and parity
fixtures before the Linux rewrite can claim complete input coverage.
