#!/usr/bin/env bash
set -euo pipefail
# shellcheck source=env.sh
source "$(dirname "$0")/env.sh"
if ! flock -n logs/train.lock true; then echo "Training already running" >&2; exit 1; fi
nohup bash trainer/run_train.sh "$@" >>logs/jllama_vision_train.log 2>&1 </dev/null &
echo "Launcher PID $! • logs/jllama_vision_train.log"
