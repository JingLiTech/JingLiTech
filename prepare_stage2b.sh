#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source env.sh
mkdir -p .cache
export CUDA_VISIBLE_DEVICES=""
if [[ -d "$PWD/.cache/data_tools/libs" ]]; then
  export PYTHONPATH="$PYTHONPATH:$PWD/.cache/data_tools/libs"
fi
if [[ "$JLLAMA_CACHE" != "$PWD/.cache" && -d "$JLLAMA_CACHE/data_tools/libs" ]]; then
  export PYTHONPATH="$PYTHONPATH:$JLLAMA_CACHE/data_tools/libs"
fi
exec 9>.cache/dataset-job.lock
flock -n 9 || { echo 'A dataset preparation job is already running.' >&2; exit 75; }
exec "$PYTHON" -m scripts.prepare_stage2b "$@"
