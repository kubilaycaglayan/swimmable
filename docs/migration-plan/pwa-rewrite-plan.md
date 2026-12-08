# Installed iOS PWA inference rewrite plan

## Objective and baseline

Deliver on-device inference in the installed iOS PWA, preserving prediction
behavior and existing UI/error contracts while meeting the peak memory target
below 100 MiB. Apply [the migration constraints](constrains.md). The
[local-machine rewrite](rewrite-plan.md) is the first implementation milestone;
its completion does not establish iOS compatibility, parity or memory compliance.

Verified on December 8, 2026: the running PWA configuration selects fast-v2.2
with these model hashes:

| Artifact | SHA-256 |
| --- | --- |
| Regressor | `a1a8f65500d88debe2980c900ccc55b2b8b6d46f6492d3b3ddf2a6b7ad3eb8e4` |
| Water segmenter | `96410800203e3f19b7dab26980ea6413f6f9369bb868e23bfa7f14eca6681fda` |

PWA model configuration was added on December 3, 2026. Pin these weights for the
rewrite. The newer Hugging Face v23 regressor is a separate upgrade requiring a
new baseline and accuracy evaluation; the fast-v2.2 filename alone does not
identify weights.

The 91 matching historical backend predictions described in the local-machine
plan provide a shared photo/result comparison corpus. They do not establish
PWA output parity: capture current PWA reference outputs separately and report
any browser-versus-backend drift before evaluating the rewrite. Keep private
photo names and storage paths out of published plans and reports.

## Implementation and validation

- Inspect `frontend/src/lib/mobile-inference.ts` and the existing mobile memory
  documents. Establish reference outputs and memory measurements on real iOS
  devices in the installed PWA before choosing the replacement runtime.
- Probe whether the native core and both ncnn models can run through WebAssembly
  within iOS constraints. Validate operators, codec support, threading/isolation,
  model loading and browser memory. If unsuitable, evaluate a browser-compatible
  runtime while retaining the same preprocessing and prediction contract.
- Share crop/preprocessing code where demonstrated compatible. Validate browser
  decoding and orientation explicitly; desktop native parity does not establish
  browser pixel parity. Preserve local execution and existing UI/error contracts.
- Measure the complete on-device inference path, including JS/Wasm heaps, model
  loading and image allocations, using documented device instrumentation. State
  measurement limits; a Wasm heap size alone is not total peak RAM.
- Require independent end-to-end parity and peak memory below 100 MiB on the
  supported iOS device/version matrix, including repeat runs and app lifecycle
  transitions. Record remaining compatibility blockers before acceptance.

Deliverable: installed-PWA inference and its own parity/memory evidence. Acceptance
requires the independent device checks above.
