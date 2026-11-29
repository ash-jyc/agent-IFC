#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
scratch=${IFC_SCRATCH:-/dev/shm}
work="$scratch/ifc-vllm"
export UV_CACHE_DIR="$scratch/uv-cache" TMPDIR="$work/tmp" UV_LINK_MODE=hardlink
mkdir -p "$TMPDIR"
uv venv --python 3.12 --allow-existing "$work/env"
# Frozen prebuilt runtime for dense Qwen BF16 on SM80, without the nvcc package.
uv pip sync --python "$work/env/bin/python" --only-binary :all: "$here/runtime-linux-x86_64-py312.txt"
