#!/bin/zsh
# One-time setup: Python env with the pinned oMLX build + the model weights (~17 GB).
# Apple Silicon only. Needs Python 3.11-3.13 (python3.12 preferred), git, and the `hf` CLI
# (pip install -U huggingface_hub) or it falls back to the venv's copy.
set -euo pipefail
cd "${0:A:h}/.."

OMLX_REF="e1c1b368cf6b281f93383748c55c600cbc665fd4"   # oMLX 0.8.3 (the build the patches were measured on)
PY=${PYTHON:-$(command -v python3.12 || command -v python3.11 || command -v python3)}

if [[ ! -x .venv/bin/python ]]; then
  "$PY" -m venv .venv
fi
.venv/bin/python -m pip install -U pip
.venv/bin/python -m pip install "omlx @ git+https://github.com/jundot/omlx.git@${OMLX_REF}"

# Model: mlx-community/Inkling-2-Mini-oQ4e-mtp (Apache-2.0, 16.8 GB; includes the DSpark draft for MTP).
# HF_HUB_DISABLE_XET=1 avoids stalled Xet downloads on slow links.
export HF_HUB_DISABLE_XET=1
.venv/bin/python -m pip install -U huggingface_hub
.venv/bin/hf download mlx-community/Inkling-2-Mini-oQ4e-mtp --local-dir models/Inkling-2-Mini-oQ4e-mtp

echo "done. start the server with:  .venv/bin/python serve.py"
