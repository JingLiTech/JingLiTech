#!/usr/bin/env bash
set -euo pipefail
# shellcheck source=env.sh
source "$(dirname "$0")/../env.sh"
out="${OUTPUT_DIR:-$ROOT/out}"
src="${SFT_FROM:-vlm_sft_2b}"
base=$("$PYTHON" -m trainer.stage_weights "$out" "$src")
dir="$out/vlm_dpo_lr_sweep"
mkdir -p "$dir"
for lr in 5e-8 1e-7 2e-7 5e-7; do
  "$PYTHON" -m trainer.train --stage 3 --save_dir "$dir" --checkpoint_dir "$dir/ckp" \
    --from_weight "$base" --save_weight "vlm_dpo_lr_$lr" --from_resume 0 \
    --data_path dataset/vlm_dpo_tune_5k.jsonl --learning_rate "$lr" --eval_interval 80 \
    2>&1 | tee "$dir/$lr.log"
done
