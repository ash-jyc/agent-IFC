#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=${IFC_SCRATCH:-/dev/shm}/ifc-vllm
export UV_CACHE_DIR="${IFC_SCRATCH:-/dev/shm}/uv-cache" TMPDIR="$work/tmp"
export VLLM_CACHE_ROOT="$work/cache" TRITON_CACHE_DIR="$work/triton" TORCHINDUCTOR_CACHE_DIR="$work/inductor" XDG_CACHE_HOME="$work/xdg" CUDA_CACHE_PATH="$work/cuda" FLASHINFER_WORKSPACE_BASE="$work/flashinfer"
export PYTHONPATH="$here${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 TOKENIZERS_PARALLELISM=false
export MODEL=${MODEL:-"$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"}
mkdir -p "$TMPDIR"
exec uv run --no-project --python "$work/env/bin/python" "${IFC_PILOT:-$here/pilot.py}" "$@"
