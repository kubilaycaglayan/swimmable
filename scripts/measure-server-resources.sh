#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
output=${1:-"$repo/.private/experiments/server-resources-$(date -u +%Y%m%dT%H%M%SZ)"}
mkdir -p "$output"
output=$(realpath "$output")
image=$(docker inspect swimmable-worker-1 --format '{{.Image}}')
docker run --rm --network none --device nvidia.com/gpu=all \
  --env "EXPERIMENT_WORKER_IMAGE=$image" \
  --mount "type=bind,source=$repo/scripts/measure-server-resources.py,target=/measure.py,readonly" \
  --mount "type=bind,source=$repo/IMG_7792.HEIC,target=/sample.HEIC,readonly" \
  --mount "type=bind,source=$repo/.private/model-fast-v2.2,target=/models,readonly" \
  --mount "type=bind,source=$output,target=/experiment" \
  --entrypoint python "$image" /measure.py --repeats 10 --final-idle-seconds 30 \
  2>&1 | tee "$output/run.log"
