#!/usr/bin/env bash
set -euo pipefail
# shellcheck source=env.sh
source "$(dirname "$0")/env.sh"
exec "$PYTHON" eval_vlm.py "$@"
