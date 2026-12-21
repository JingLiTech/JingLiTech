# Jllama-Vision

Jllama-Vision 的 **943M 工业版**使用 [SigLIP2-Large-Patch16-384](https://huggingface.co/google/siglip2-large-patch16-384) 和 [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)，面向中英日文转录、整页读字、成衣破洞与污渍定位及视觉问答。两套主干全程冻结。

## 943M 工业版快速开始

[4090 操作手册](docs/industrial943.md) · [数据清单及指纹](docs/industrial943-data.json) · [A/B 选型依据](docs/joint-validation-results.md)

远端已准备好数据和 B 组第 4,096 步权重。以下命令只做数据校验、前向、反向与抽样评测，成功时输出 `CHECK_OK 942914574 parameters, optimizer steps=0`。正式训练及产线验收成绩待测。

```bash
cd /root/Jllama-Vision
bash start_943.sh --check-only
```

| 操作 | 命令或路径 |
|---|---|
| 新建三阶段后台训练 | `bash start_943.sh` |
| 只启动第一阶段 | `bash start_943.sh --until 1` |
| 断点续跑或继续后续阶段 | `bash start_943.sh --resume` |
| 查看进度 | `tail -f logs/industrial943/latest/run.log` |
| 查看状态 | `cat logs/industrial943/latest/status` |
| 最终增量权重 | `logs/industrial943/latest/stage3/best.pth` |

遇到 `REVIEW_REQUIRED` 时，先按[复核条件](docs/industrial943.md#检查点选择与评测)检查预测和指标。评测用 `scripts.eval_943`，推理用 `scripts.infer_943`。两者均需原始双塔和 B 组运行文件。

## 模型

| 模块 | 结构与来源 | 参数量 |
|---|---|---:|
| 语言主干 | 原生 Qwen3，1024 维、28 层、GQA 16Q/8KV、共享输出头 | 596,049,920 |
| 视觉塔 | SigLIP2，384×384 输入，24 层，去掉文本塔和池化头 | 303,688,704 |
| 投影器 | L16/L24 门控融合，2×2 滑窗、步长 1，每个视图 576 个视觉位置 | 28,475,392 |
| 视觉语言底座小计 | 通用版和工业版共享的参数规模 | 928,214,016 |
| 空间分支 | 独立特征融合、文字行及成衣检测头 | 14,700,558 |
| **943M 工业版合计** | **按独立参数计数** | **942,914,574** |

工业版依次训练三语转录、空间定位和多任务联合能力。单行转录和问答由语言模型生成，检测头输出连续坐标和置信度。训练集包含 40,942 张真实来源的 OCR 裁片、520 张带框页面和 615 件有缺陷的成衣。工业面料良品与高品相二手成衣候选分别统计，尚缺本厂验收良品。

模型的模块树和各层组成见 [模型结构](docs/architecture.md#模型结构)。图像和文本的张量形状、占位符替换及解码流程见 [前向数据流](docs/architecture.md#前向数据流)。

## 版本与权重

| 版本 | 用途 | 入口 |
|---|---|---|
| 943M 工业版 | 当前三阶段方案，增量检查点 | [运行与推理](docs/industrial943.md) |
| 928M 通用版 | 原图文预训练、SFT、可选 DPO 和 HF 导出 | [通用版训练](docs/training.md#训练阶段) |
| 975M 历史原型 | CTC、定位及小目标实验 | [第一轮结果](docs/industrial-pilot.md) · [真实数据实验](docs/industrial-real.md) |

## 928M 通用版

以下安装、样例、训练和导出命令用于原通用版。Stage 2A 解冻全部 Qwen3，2B 再解冻视觉塔最后六层及末尾 LayerNorm。2C 可选。第三阶段可执行 DPO。

### 安装与准备

在项目目录使用 Bash。本机可沿用 minimind 环境，其他环境用 `PYTHON` 指定 Python 解释器。建议 Python 3.10、PyTorch 2.6 和匹配显卡的 CUDA 版本。所有脚本共用 `env.sh`，本机缓存默认在 `/mnt/nvme0/hzx_jllama_vision_cache`，可提前设置 `JLLAMA_CACHE`。已存在的软链接不会随环境变量自动迁移。

```bash
source env.sh
"$PYTHON" -m pip install -r requirements.txt
"$PYTHON" -m scripts.download_vision_tower
# 已有完整的上游文件时可离线重新校验、提取
"$PYTHON" -m scripts.download_vision_tower --offline
```

下载器同时准备 Qwen3 和 SigLIP2，校验固定版本的 safetensors 摘要。训练阶段从本地读取，缺失权重会报错。请保留 Qwen3 原生词表、模板和配置。

### 快速验证

以下命令在独立的 `demo` 目录生成 8 张合成图片，构建数据并运行一轮 Stage 1。两次运行会复用该目录，正式训练请另用目录。只检查预训练权重和梯度时，运行前两行即可。

```bash
source env.sh
"$PYTHON" -m scripts.check_pretrained
demo="$JLLAMA_CACHE/demo"
"$PYTHON" -m scripts.make_demo_data
./build_datasets.sh --raw_vlm_dir "$demo/raw" --out_dir "$demo/data" --val_ratio 0.25
"$PYTHON" -m trainer.train --stage 1 --dataset_dir "$demo/data" \
  --save_dir "$demo/out" --checkpoint_dir "$demo/checkpoints" --from_resume 0 \
  --batch_size 1 --accumulation_steps 2 --num_workers 0 --eval_interval 1 --eval_max_batches 1
./run_eval.sh --checkpoint "$demo/out/vlm_pretrain_best_1024.pth" \
  --image "$demo/raw/0.png" --prompt "What color is the square?"
```

### 数据与训练

先按 [数据规范](docs/datasets.md) 准备本地标注及图片。可先运行小样例验证流程。样例只用于检查数据接口，不用于正式训练。构建器不会自动下载全部上游数据集。

```bash
source env.sh
"$PYTHON" -m scripts.build_benchmark_holdout
./build_datasets.sh --raw_vlm_dir "$JLLAMA_CACHE/raw_vlm"
"$PYTHON" -m scripts.benchmark_vram --stage 1 --steps 3 --batch_size 1
./start_train.sh
tail -f logs/jllama_vision_train.log
./stop_train.sh
# 恢复或继续 SFT，默认在 Stage 2B 结束后停住
./start_train.sh
```

Stage 2B 完成后，先用 [固定 600 条专项集](docs/evaluation.md#stage-2b-专项评测) 对比最佳权重和轮末权重，再用 `./start_train.sh --stage3-from best` 或 `./start_train.sh --stage3-from last` 启动 DPO。

首次启动前请检查 `dataset/val/build_report.json` 和显卡空闲容量。阶段交接保留可训练参数的 FP32 精度，CUDA 冻结参数仍按 BF16 保存。导出 Hugging Face 模型时统一转换为 BF16。请将同阶段的权重和 `.selection.json` 选择记录一起保留。断点在优化器步边界落盘，训练参数和数据须保持一致。启用可选 2C 时在第一次启动及恢复时均设置 `ENABLE_2C=1`。

### 使用已训练的模型

```bash
./run_eval.sh --image /path/to/photo.jpg --prompt "图片里有什么？"
./run_eval.sh --prompt "请介绍一下杭州"
./export_hf.sh
source env.sh
"$PYTHON" -m streamlit run scripts/web_demo_vlm.py
"$PYTHON" -m unittest discover -v
```

项目根目录可用 `"$PYTHON" -m unittest discover -s tests` 运行全套测试，覆盖阶段交接、监督掩码、断点恢复、工业分支和批量推理。使用 pytest 时先安装 `requirements-dev.txt`。

推理默认选择最近已完成阶段的最佳或轮末权重，也可以显式传入 `--checkpoint`。导出包含自定义模型代码，加载说明见 [评测与导出](docs/evaluation.md)。

## 技术文档

| 文档 | 用途 |
|---|---|
| [架构](docs/architecture.md) | 模块层级、编码器和解码器块、参数复算、前向数据流 |
| [943M 操作手册](docs/industrial943.md) | 4090 启动、暂停复核、续跑、整页 OCR 与缺陷定位 |
| [数据](docs/datasets.md) | 数据来源、JSONL 协议、回放、验证集与去重 |
| [训练](docs/training.md) | 阶段、解冻策略、显存预算、恢复及 LoRA |
| [损失](docs/loss.md) | 监督掩码、分块交叉熵、DPO 与累积归一化 |
| [评测](docs/evaluation.md) | 双轨验证、视觉依赖测试、基准和导出 |
| [消融实验](docs/ablation.md) | 可复现实验设计和验收条件 |

## 928M 通用版验证范围

本机使用 RTX 4090、PyTorch 2.6.0 和 Transformers 4.57.6。Stage 1 样例短训包含 7 条训练样本、1 条验证样本和 4 次优化器更新。完整模型在 Stage 2A、2B、2C 和 3 分别通过了 GPU 前向与反向检查、CPU 单步 AdamW 更新检查，详见[实测范围](docs/training.md#本机验证)。单卡完整训练时长、下游任务分数和合适的批量需用实际训练集测量。上游模型、数据和代码各自适用原始许可，发布前请检查所用子集的条款。
