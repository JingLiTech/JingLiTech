# Jllama-Vision

**English** · [简体中文](README_CN.md)

## Overview

Jllama-Vision is a 928M-parameter vision-language model designed for single-GPU training. It combines a SigLIP2 vision encoder, a multimodal projector, and Qwen3-0.6B.

- Targets visual question answering, optical character recognition (OCR), document understanding, and defect localization.
- Supports dataset preparation, staged training, and resuming from checkpoints.
- Provides local image-and-text inference, task-specific evaluations, and export to Hugging Face format.

## Requirements

Python 3.10 is recommended. GPU training uses CUDA with BF16 support. The Stage 1 example was validated on an RTX 4090.

## Installation

```bash
git clone https://github.com/JingLiTech/Jllama-vision.git Jllama-Vision
cd Jllama-Vision
python3 -m venv .venv
source env.sh
"$PYTHON" -m pip install -r requirements.txt
"$PYTHON" -m scripts.download_vision_tower
```

The download script fetches and verifies the base weights for [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) and [SigLIP2-Large-Patch16-384](https://huggingface.co/google/siglip2-large-patch16-384).

## Usage

### Quick check

Run this check from the repository root to verify the base weights and gradient flow.

```bash
source env.sh
"$PYTHON" -m scripts.check_pretrained
```

#### Run Stage 1 on synthetic data

```bash
demo="$JLLAMA_CACHE/demo"
"$PYTHON" -m scripts.make_demo_data --directory "$demo/raw"
./build_datasets.sh --raw_vlm_dir "$demo/raw" --out_dir "$demo/data" --val_ratio 0.25
"$PYTHON" -m trainer.train --stage 1 --dataset_dir "$demo/data" \
  --save_dir "$demo/out" --checkpoint_dir "$demo/checkpoints" --from_resume 0 \
  --batch_size 1 --accumulation_steps 2 --num_workers 0 --eval_interval 1 --eval_max_batches 1
./run_eval.sh --checkpoint "$demo/out/vlm_pretrain_best_1024.pth" \
  --image "$demo/raw/0.png" --prompt "What color is the square?"
```

### Training and inference

Prepare the data using the [dataset guide](docs/datasets.md), then run `./start_train.sh` to start or resume training. Use the resulting checkpoint with `./run_eval.sh` for vision-language inference or with `./export_hf.sh` to export the model.

## Documentation (Chinese)

[Model architecture](docs/architecture.md) · [Dataset preparation](docs/datasets.md) · [Training and resuming](docs/training.md) · [Evaluation and export](docs/evaluation.md)
