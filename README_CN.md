# Jllama-Vision

[English](README.md) · **简体中文**

## 项目概述

Jllama-Vision 是一个面向单卡训练的视觉语言模型项目。模型由 SigLIP2 视觉编码器、多模态投影器和 Qwen3-0.6B 组成，共约 928M 参数。

- 面向视觉问答、文字识别（OCR）、文档理解和缺陷定位。
- 支持数据构建、分阶段训练和断点续跑。
- 提供本地图文推理、专项评测和 Hugging Face 格式导出。

## 系统要求

建议使用 Python 3.10。GPU 训练使用支持 BF16 的 CUDA 环境，项目已在 RTX 4090 上完成样例验证。

## 安装

```bash
git clone https://github.com/JingLiTech/Jllama-vision.git Jllama-Vision
cd Jllama-Vision
python3 -m venv .venv
source env.sh
"$PYTHON" -m pip install -r requirements.txt
"$PYTHON" -m scripts.download_vision_tower
```

下载脚本会准备并校验 [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) 和 [SigLIP2-Large-Patch16-384](https://huggingface.co/google/siglip2-large-patch16-384) 的基础权重。

## 使用说明

### 快速验证

在项目目录检查基础权重和梯度。

```bash
source env.sh
"$PYTHON" -m scripts.check_pretrained
```

#### 用合成样例试跑 Stage 1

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

### 训练与推理

按[数据规范](docs/datasets.md)准备数据后，运行 `./start_train.sh` 启动或恢复训练。用训练所得的检查点运行 `./run_eval.sh` 做图文推理，或通过 `./export_hf.sh` 导出模型。

## 技术文档

[模型架构](docs/architecture.md) · [数据准备](docs/datasets.md) · [训练与恢复](docs/training.md) · [评测与导出](docs/evaluation.md)
