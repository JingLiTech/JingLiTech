#!/usr/bin/env bash
set -euo pipefail
# shellcheck source=env.sh
source "$(dirname "$0")/env.sh"
exec "$PYTHON" -m scripts.build_vlm_datasets "$@"
