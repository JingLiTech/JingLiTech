#!/usr/bin/env bash
set -euo pipefail
# shellcheck source=env.sh
source "$(dirname "$0")/../env.sh"
exec 9>logs/train.lock
flock -n 9 || { echo "A training process is already running" >&2; exit 1; }

# Isolate 928M runs from the old language-only experiment.
ckpt="${CHECKPOINT_DIR:-$ROOT/checkpoints}/928m"
out="${OUTPUT_DIR:-$ROOT/out}"
data="${DATASET_DIR:-$ROOT/dataset}"
export JLLAMA_STOP="$ROOT/logs/stop.request"
stage3_from=""
if [[ $# == 2 && "$1" == --stage3-from && ( "$2" == best || "$2" == last ) ]]; then
  stage3_from="$2"
elif [[ $# == 1 && "$1" == --fresh ]]; then
  # Preserve old weights and checkpoints instead of deleting them.
  stamp="$(date +%Y%m%d_%H%M%S)"
  if [[ -d "$ckpt" ]]; then mv "$ckpt" "$ckpt.$stamp"; fi
  mkdir -p "$out/history/$stamp"
  for file in "$out"/vlm_{pretrain,sft_2a,sft_2b,sft_2c,dpo}{,_best}_1024.{pth,selection.json}; do
    if [[ -f "$file" ]]; then mv "$file" "$out/history/$stamp/"; fi
  done
elif [[ $# -gt 0 ]]; then
  echo "Usage: $0 [--fresh | --stage3-from {best|last}]" >&2
  exit 2
fi
mkdir -p "$ckpt" "$out"
rm -f "$JLLAMA_STOP"
echo "$$" > logs/train.pid
trap 'rm -f logs/train.pid' EXIT
plan="${ENABLE_2C:-0}"
if [[ -e "$ckpt/plan" && "$(cat "$ckpt/plan")" != "$plan" ]]; then
  echo "ENABLE_2C changed. Use the same run plan or start a separate run." >&2
  exit 1
fi
echo "$plan" > "$ckpt/plan"
previous=""
run_stage() {
  local stage="$1" name="$2"
  shift 2
  local last="$out/${name}_1024.pth"
  local marker="$ckpt/.done_$stage"
  [[ ! -e "$JLLAMA_STOP" ]] || exit 75
  if [[ -e "$marker" ]]; then
    [[ -s "$last" ]] || { echo "Missing stage output: $last" >&2; exit 1; }
    echo "Stage $stage complete, skipping"
  else
    if [[ -n "$previous" ]]; then set -- --from_weight "$previous" "$@"; fi
    echo "Starting Stage $stage"
    (
      if [[ "$stage" == 2b ]]; then
        # PyTorch 2.9.1 reads this variable for expandable segments.
        export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
      fi
      exec "$PYTHON" -m trainer.train --stage "$stage" --checkpoint_dir "$ckpt" --save_dir "$out" \
        --dataset_dir "$data" "$@"
    )
    [[ -s "$last" ]] || exit 1
    touch "$marker"
  fi
  previous=$("$PYTHON" -m trainer.stage_weights "$out" "$name")
}
sft_stage=2b
if [[ "$plan" == 1 ]]; then sft_stage=2c; fi
if [[ -z "$stage3_from" ]]; then
  run_stage 1 vlm_pretrain
  run_stage 2a vlm_sft_2a
  run_stage 2b vlm_sft_2b
  if [[ "$sft_stage" == 2c ]]; then run_stage 2c vlm_sft_2c; fi
  echo "Stopped after Stage $sft_stage. Compare the SFT weights, then pass --stage3-from best or last."
  exit 0
fi
if [[ "${STOP_AFTER_SFT:-0}" == 1 ]]; then
  echo "Unset STOP_AFTER_SFT before starting Stage 3." >&2
  exit 2
fi
if [[ ! -f "$ckpt/.done_$sft_stage" ]]; then
  echo "Complete Stage $sft_stage before starting Stage 3." >&2
  exit 1
fi
sft_name="vlm_sft_$sft_stage"
previous=$("$PYTHON" -m trainer.stage_weights "$out" "$sft_name")
if [[ "$stage3_from" == last ]]; then
  previous="$out/${sft_name}_1024.pth"
elif [[ "$previous" != "$out/${sft_name}_best_1024.pth" ]]; then
  echo "No verified best weights for Stage $sft_stage." >&2
  exit 1
fi
echo "Stage 3 source weights: $previous"
run_stage 3 vlm_dpo --learning_rate "${DPO_LR:-2e-7}"
echo "Training completed: $previous"
