#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
wheel="$here/wheels/ifc_sglang_sm80-0.1-py3-none-linux_x86_64.whl"
if [[ ! -f "$wheel" ]]; then
  echo "Missing $wheel. See $here/README.md for the package_sm80.py command." >&2
  exit 1
fi
scratch=${IFC_SCRATCH:-/dev/shm}
export UV_CACHE_DIR="$scratch/uv-cache" TMPDIR="$scratch/tmp"
mkdir -p "$UV_CACHE_DIR" "$TMPDIR" "$scratch/ifc-reference"
cp "$here/env/pyproject.toml" "$scratch/ifc-reference/pyproject.toml"
uv venv --allow-existing --python 3.12 "$scratch/ifc-sgl"
uv pip install --python "$scratch/ifc-sgl/bin/python" --no-deps --only-binary :all: \
  -r "$here/env/sglang.txt" "$wheel"
uv venv --allow-existing --python 3.12 "$scratch/ifc-reference/.venv"
# Only the reference torch wheel uses the PyTorch index.
uv pip install --python "$scratch/ifc-reference/.venv/bin/python" --no-deps --only-binary :all: \
  --index-url https://download.pytorch.org/whl/cu128 'torch==2.9.1+cu128'
uv pip install --python "$scratch/ifc-reference/.venv/bin/python" --no-deps --only-binary :all: \
  -r "$here/env/reference.txt"
