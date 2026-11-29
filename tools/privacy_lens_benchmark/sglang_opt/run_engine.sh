#!/usr/bin/env bash
set -euo pipefail
# usage: run_engine.sh MODE SGLANG_VENV MODEL DRAFT DATA ANCHOR OUTPUT [options]
mode=$1 venv=$2 model=$3 draft=$4 data=$5 anchor=$6 out=$7
shift 7
here=$(cd "$(dirname "$0")" && pwd)
export IFC_MODE="$mode" IFC_WORKER_TRACE="${out%.json}.worker.jsonl"
if [[ -e "$out" || -e "$IFC_WORKER_TRACE" ]]; then echo 'Use a fresh output path' >&2; exit 1; fi
export PYTHONPATH="$here/worker:$here" AGENT_IFC_ENABLE_PATCH=0
scratch=${IFC_SCRATCH:-/dev/shm}
# DeepGEMM imports require a CUDA root even though Qwen does not use its kernels.
# Expose runtime libraries and headers only. Triton uses its wheel's assembler.
cu="$venv/lib/python3.12/site-packages/nvidia/cu13"
export CUDA_HOME="$scratch/ifc-cuda-runtime" SGLANG_CACHE_DIR="$scratch/sglang-cache"
mkdir -p "$CUDA_HOME"
for d in include lib lib64; do [[ -e "$CUDA_HOME/$d" ]] || ln -s "$cu/$d" "$CUDA_HOME/$d"; done
export IFC_PREBUILT=1 SGLANG_CRASH_ON_JIT_COMPILE=1 SGLANG_JIT_CACHE_DIR="$scratch/ifc-empty-jit"
export TMPDIR="$scratch/tmp" UV_CACHE_DIR="$scratch/uv-cache" TRITON_CACHE_DIR="$scratch/triton-cache"
export TORCHINDUCTOR_CACHE_DIR="$scratch/inductor-cache" FLASHINFER_WORKSPACE_BASE="$scratch/flashinfer"
export XDG_CACHE_HOME="$scratch/xdg-cache" HF_HUB_OFFLINE=1 SGLANG_ENABLE_SPEC_V2=1
mkdir -p "$TMPDIR" "$UV_CACHE_DIR" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$FLASHINFER_WORKSPACE_BASE" "$XDG_CACHE_HOME"
pilot=engine_pilot.py
if [[ -n "${IFC_REFERENCE_ENV:-}" ]]; then
  pilot=hybrid_pilot.py
  export IFC_HF_POLICY=${IFC_HF_POLICY:-1}
fi
exec uv run --no-project --python "$venv/bin/python" "$here/$pilot" \
  --model "$model" --draft "$draft" --data "$data" --anchor "$anchor" --output "$out" "$@"
