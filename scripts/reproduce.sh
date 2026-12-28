#!/usr/bin/env bash
# Run one method and backbone per process. All paths are relative to the caller.
set -euo pipefail
: "${IMAGENET_C:?Set IMAGENET_C to the ImageNet-C root}"
method="${1:-eva-0}"
arch="${2:-vit_base}"
setting="${3:-single}"
corruption="${4:-15c}"
source_args=()
if [[ "$method" != tent ]]; then
    source_args=(--data "${IMAGENET:?Set IMAGENET to the ImageNet root}")
fi

python "$(dirname "$0")/../main.py" \
    --method "$method" --arch "$arch" --setting "$setting" \
    --corruption "$corruption" --level 5 --batch-size 64 --seed 2020 \
    --data-corruption "$IMAGENET_C" "${source_args[@]}" --profile \
    --output "${OUTPUT_DIR:-outputs}/${method}_${arch}_${setting}_${corruption}.json"
