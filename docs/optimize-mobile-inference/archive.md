# ORT WebGPU/WASM PWA Experiment Archive

Before removing `onnxruntime-web` and legacy ORT/v1-isolation paths in Phase 2, both repositories were tagged on GitHub with an annotated archive tag:

| Repository | Tag | Commit |
| --- | --- | --- |
| `swimmable` (parent) | `archive/ort-pwa-experiment` | `825e2a294384c8be2e15962d1e646e2086a2aa25` |
| `wavewatch-pro` (`frontend/`) | `archive/ort-pwa-experiment` | `7cff446e5063727b1ec60c579566aeceb05b7577` |

## Inspect Without Changing Working Tree

```bash
# Parent repo
git show archive/ort-pwa-experiment:deploy/nginx.conf
git show archive/ort-pwa-experiment:compose.yaml

# Frontend submodule
git -C frontend show archive/ort-pwa-experiment:src/lib/mobile-inference.ts
git -C frontend show archive/ort-pwa-experiment:src/lib/mobile-lifecycle.ts
```

## Restore Into a Separate Branch or Worktree

```bash
# Parent repo (detached worktree)
git worktree add ../swimmable-ort-archive archive/ort-pwa-experiment

# Frontend repo (branch from archive tag)
git -C frontend checkout -b restore/ort-pwa-experiment archive/ort-pwa-experiment
```

## Restore Individual Files Into Current Branch

```bash
git -C frontend checkout archive/ort-pwa-experiment -- \
  src/lib/mobile-inference.ts \
  src/lib/mobile-lifecycle.ts \
  src/test/mobile-isolation.test.ts \
  src/test/mobile-lifecycle.test.ts
```
