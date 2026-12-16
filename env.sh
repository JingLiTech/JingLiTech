#!/usr/bin/env bash
# Source this file before running Python from a fresh shell.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT" || return 1
if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x "$ROOT/.venv/bin/python" ]]; then
    PYTHON="$ROOT/.venv/bin/python"
  else
    PYTHON=/mnt/hdd/hzx/Conda_env/minimind/bin/python
    [[ -x "$PYTHON" ]] || PYTHON=python3
  fi
fi
if [[ -z "${JLLAMA_CACHE:-}" ]]; then
  JLLAMA_CACHE=/mnt/nvme0/hzx_jllama_vision_cache
  [[ -w /mnt/nvme0 || -w "$JLLAMA_CACHE" ]] || JLLAMA_CACHE="$ROOT/.cache"
fi
export PYTHON JLLAMA_CACHE PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$JLLAMA_CACHE/huggingface" HF_DATASETS_CACHE="$JLLAMA_CACHE/huggingface/datasets"
export MODELSCOPE_CACHE="$JLLAMA_CACHE/modelscope" TMPDIR="$JLLAMA_CACHE/tmp"
export TORCH_HOME="$JLLAMA_CACHE/torch" TORCHINDUCTOR_CACHE_DIR="$JLLAMA_CACHE/inductor"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
mkdir -p "$TMPDIR" "$HF_HOME" logs out
