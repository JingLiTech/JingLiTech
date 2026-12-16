#!/usr/bin/env bash
set -euo pipefail
# shellcheck source=env.sh
source "$(dirname "$0")/env.sh"
if flock -n logs/train.lock true; then echo "No active run"; exit 0; fi
touch logs/stop.request
echo "Stop requested. Waiting for the next optimizer boundary and an atomic checkpoint."
