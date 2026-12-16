#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
mkdir -p logs .cache
case "${1:-}" in
  -h|--help)
    printf '%s\n' \
      'Usage: ./prepare_datasets.sh [--sft-t2t /path/to/sft_t2t.jsonl] [--download-only]' \
      '       ./prepare_datasets.sh --status' \
      'Use --foreground as the first argument to run without nohup. Default log: logs/dataset-job.log.'
    exit 0
    ;;
  --status)
    if [[ -f logs/dataset-job.log ]]; then tail -n 15 logs/dataset-job.log; fi
    if [[ -f logs/recipe-progress.log ]]; then tail -n 8 logs/recipe-progress.log; fi
    if [[ -f logs/recipe-build.log ]]; then tail -n 8 logs/recipe-build.log; fi
    exit 0
    ;;
esac

if pgrep -f '^python3 -u .cache/run_named_recipe.py$' >/dev/null; then
  echo "A dataset job is already running. See logs/recipe-progress.log and logs/recipe-build.log"
  exit 0
fi
if [[ "${1:-}" != --foreground ]]; then
  if ! flock -n .cache/dataset-job.lock true; then
    echo "A dataset job is already running. See logs/dataset-job.log"
    exit 0
  fi
  nohup bash "$PWD/prepare_datasets.sh" --foreground "$@" >> logs/dataset-job.log 2>&1 </dev/null &
  echo "Dataset job PID $! · logs/dataset-job.log"
  exit 0
fi
shift

exec 9>.cache/dataset-job.lock
flock -n 9 || { echo "A dataset job is already running" >&2; exit 1; }
export JLLAMA_CACHE="${JLLAMA_CACHE:-$PWD/.cache}"
export PYTHON="${PYTHON:-python3}" CUDA_VISIBLE_DEVICES="" TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
if ! "$PYTHON" -c 'import sys; raise SystemExit(sys.version_info < (3, 10))'; then
  echo "Dataset preparation requires Python 3.10 or newer. Set PYTHON to that interpreter." >&2
  exit 1
fi
runtime="$JLLAMA_CACHE/data_tools"
export PYTHONPATH="$PWD:$runtime/libs${PYTHONPATH:+:$PYTHONPATH}"
if ! "$PYTHON" -c 'import ijson, numpy, pyarrow, PIL, torch, transformers; from scripts.build_vlm_datasets import main' >/dev/null 2>&1; then
  mkdir -p "$runtime"
  if [[ ! -s "$runtime/pip.pyz" ]]; then
    curl -fsSL --retry 3 https://bootstrap.pypa.io/pip/pip.pyz -o "$runtime/pip.pyz.part"
    mv "$runtime/pip.pyz.part" "$runtime/pip.pyz"
  fi
  if ! "$PYTHON" -c 'import torch' >/dev/null 2>&1; then
    "$PYTHON" "$runtime/pip.pyz" install --index-url https://download.pytorch.org/whl/cpu       --target "$runtime/libs" 'torch==2.6.0+cpu'
  fi
  "$PYTHON" "$runtime/pip.pyz" install --index-url https://pypi.org/simple --target "$runtime/libs"     'transformers==4.57.6' 'huggingface_hub>=0.34,<1' 'numpy>=1.26' 'Pillow>=10' 'pyarrow>=15' ijson
fi
exec "$PYTHON" -m scripts.dataset_job.run "$@"
