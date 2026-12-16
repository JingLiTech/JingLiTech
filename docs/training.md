# Jllama-Vision 训练与单卡显存预算

## 训练阶段

从两份预训练权重开始，跳过纯语言预训练和 SFT。所有学习率和批量是实验起点，按验证结果调整。各阶段默认一轮。

| Stage | 语言塔 | 投影器 | 视觉塔 | 可训参数 | 长度 | 通用配置微批 × 累积 | 峰值 LR，按投影 / 语言 / 视觉顺序 |
|---|---|---|---|---:|---:|---:|---|
| 1 | 冻结 | 训练 | 冻结 | 28,475,392 | 640 | 8 × 16 | 1e-3 / — / — |
| 2A | 训练 | 训练 | 冻结 | 624,525,312 | 2048 | 2 × 48 | 1e-4 / 1e-5 / — |
| 2B | 训练 | 训练 | L19～24 及 PostLN | 700,104,704 | 2048 | 1 × 96 | 2e-5 / 5e-6 / 2e-6 |
| 2C 可选 | 训练 | 训练 | 全量 | 928,214,016 | 2048 | 1 × 96 | 1e-5 / 2e-6 / 5e-7 |
| 3 | 训练 | 训练 | 冻结共享 | 624,525,312 | 2048 | 1 × 32 对 | 2e-7 / 2e-7 / — |

Stage 1 只对视觉塔使用 no_grad。冻结的 Qwen3 仍须向投影器反传。开启激活重算时使用非重入检查点，避免前置冻结层切断梯度。2C 默认关闭，验证与显存允许时才启用，默认使用 2B 精调集。Stage 3 的参考模型固定为 DPO 启动前的 SFT，恢复训练时仍用同一参考权重。参考模型共享冻结的视觉塔，普通线性层权重在 CUDA 上按 BF16 保存，旋转频率、归一化参数和与输出头绑定的词嵌入权重保留 FP32，以匹配策略模型的混合精度计算。

`--learning_rate` 设置所有可训练参数组的峰值学习率。显式传入的 `--lr_proj`、`--lr_llm`、`--lr_vit` 各自优先。全局和分组参数都未指定时，沿用表中分组值。冻结范围始终由阶段决定。

## 本机验证

在 RTX 4090 上用合成输入检查了 928M 模型。Stage 1 单图、微批 1、长度 640 的两步压测中，PyTorch 峰值分配约 2.34 GiB，峰值预留约 2.54 GiB。合成图文短训还验证了在第 1 次优化后暂停并恢复至第 4 次更新。切换到新掩码后还完成了两步样例短训，在第 1 步后搬迁权重和断点目录，从新目录恢复并完成第 2 步。运行步骤见 [README](../README.md#快速验证)。

Stage 2A、2B、2C、3 分别用一个图文微批在 GPU 执行前向和反向。另在 CPU 上从同一份 Stage 1 样例权重分别启动各阶段，执行一次 FP32 AdamW 更新，比较更新前后的代表性权重。这些独立检查不衡量逐阶段训练后的模型质量。

| 阶段 | GPU 上收到梯度的视觉参数量 | CPU 上视觉末层 MLP 有更新 | CPU 上视觉 Patch 嵌入有更新 |
|---|---:|---|---|
| 2A | 0 | 否 | 否 |
| 2B | 75,579,392 | 是 | 否 |
| 2C | 303,688,704 | 是 | 是 |
| 3 | 0 | 否 | 否 |

四个阶段抽查的投影器和语言末层 MLP 权重均有更新。策略与参考取相同权重时，DPO 初始奖励差为 0，偏好项损失约 0.693147。多步更新和验证循环另用缩小模型测试。

## 服务器 CUDA 环境

服务器使用项目目录内的 `.venv`。启动脚本优先使用其中的 Python，已有 `PYTHON` 环境变量时采用显式指定的解释器。重建环境可用下列命令。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install torch==2.9.1 -r requirements.txt ijson
source env.sh
"$PYTHON" -m pip check
"$PYTHON" -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
```

## RTX 4090 48 GiB 配置

训练器识别到 RTX 4090 且 CUDA 可见显存至少为 46 GiB 时自动使用下表。每次优化器更新的名义样本数仍是 Stage 1 的 128、Stage 2 的 96 和 Stage 3 的 32 对。命令行的微批、累积和显存相关参数可以覆盖默认值。

| 阶段 | 微批 × 累积 | 每微批切片上限 | 同一批样本复测吞吐 | PyTorch 峰值预留显存 |
|---|---:|---:|---:|---:|
| 1 | 16 × 8 | 16 | 50.31 条/秒 | 20.30 GiB |
| 2A | 4 × 24 | 20 | 21.24 条/秒 | 33.84 GiB |
| 2B | 4 × 24 | 20 | 12.72 条/秒 | 40.94 GiB |
| 2C 可选 | 2 × 48 | 10 | 9.12 条/秒 | 30.52 GiB |
| 3 | 2 × 16 | 10 | 9.27 对/秒 | 34.96 GiB |

该配置使用 8 个数据加载进程和 512 个位置的词表分块，关闭激活重算。峰值取全长合成输入和真实训练样本中的较大值。Stage 1 复测 128 条，其余阶段各复测 96 条或偏好对。另用 Stage 2B 的 288 条真实样本连续执行 3 次优化器更新，峰值预留 39.15 GiB。表中的吞吐只覆盖数据加载和前向、反向，适用于候选配置对比。训练期验证和落盘需要额外时间。

服务器保留 `logs/gpu-environment.log`、`logs/gpu-model-assets.log`、`logs/gpu-tuning.log` 和 `logs/gpu-tuning-paired.log`。以下命令可单独复查 2B 的长图文微批，压测只在内存中更新模型。

```bash
source env.sh
"$PYTHON" -m scripts.benchmark_vram --stage 2b --batch_size 4 --max_tiles_per_microbatch 20 \
  --chunk_size 512 --llm_grad_checkpoint 0 --warmup_steps 1 --steps 3
```

## 资源预算

CUDA 训练使用 BF16 自动混合精度。可训参数按 FP32 权重、梯度、AdamW 两份动量合计 16 字节，冻结参数按 BF16 两字节估计。下表只含参数状态，不含临时激活、优化器工作区和 CUDA 上下文。

| Stage | 静态显存约 GiB |
|---|---:|
| 1 | 2.10 |
| 2A | 9.87 |
| 2B | 10.86 |
| 2C | 13.83 |
| 3，含冻结参考副本 | 11.33 |

训练仅对有效目标位置投影词表，反向时按块重算。动态分桶按批次最长输入向上补齐，单样本最多 6 片。通用配置使用 128 个位置的词表分块，每微批最多 12 片。CUDA 数据加载启用固定页内存，并采用非阻塞复制。

```bash
source env.sh
"$PYTHON" -m scripts.benchmark_vram --stage 2b --batch_size 1 --steps 100
"$PYTHON" -m trainer.train --stage 1 --batch_size 1 --accumulation_steps 1 --max_steps 2
```

压测使用合成输入，不写入正式权重。短训命令会写断点，单独测试应指定 `--save_dir` 和 `--checkpoint_dir`。限制步数只用于单阶段试跑。

## 启动与恢复

```bash
./start_train.sh
./stop_train.sh
./start_train.sh
# 前台执行
bash trainer/run_train.sh
```

前台与后台入口共用排他锁。暂停请求在当前累积窗口结束后保存断点。已完成阶段用完成标记和同目录的 `.selection.json` 核对本轮文件。SFT 阶段之间优先交接通过核对的最佳权重，否则取轮末权重。旧目录同时含两者且缺少记录时，会告警并选择轮末文件。通过 `DATASET_DIR`、`OUTPUT_DIR` 和 `CHECKPOINT_DIR` 指定数据、权重和断点根目录。训练脚本在断点根目录下使用 `928m/` 子目录。DPO 学习率可通过 `DPO_LR` 指定。

默认流程跑完 Stage 2B 后停止。用 [固定 600 条专项集](evaluation.md#stage-2b-专项评测) 对比 `vlm_sft_2b_best_1024.pth` 和 `vlm_sft_2b_1024.pth`，再选择下面一条命令。`best` 要求最佳权重通过保存记录校验，`last` 选用轮末权重。同一次 DPO 续训沿用原选择，训练器会校验上游权重摘要。

```bash
# 二选一
./start_train.sh --stage3-from best
./start_train.sh --stage3-from last
```

显式启用 `ENABLE_2C=1` 的运行在 2C 完成后停止，比较时用 `--best` 和 `--last` 指定 2C 文件，启动和恢复 DPO 时沿用 `ENABLE_2C=1`。

Stage 2 使用默认的 SFT 训练集时，会一并加载数据目录下的 `model_identity_sft.jsonl`。该补充集包含中英文身份问答，统一使用模型名 Jllama-Vision 和开发方名称「晶力技术」及 `jingli-electric`。训练启动时会记录加载条数，断点校验也会检查该文件。

Stage 2B 使用默认训练清单时，还会混入 `stage2b_specialized/train.jsonl` 中的 Synth-JDoc 日文 OCR 和 LUSITANOv2 布匹瑕疵定位样本。可选 Stage 2C 复用 2B 训练集时也会加载。准备方法见 [Stage 2B 专项数据](datasets.md#stage-2b-专项数据)。如果已有使用旧数据的 2B 断点，从同一份 2A 权重用新的输出和断点目录开始 2B。

也可运行 `python -m trainer.train --stage 2b --from_weight /path/to/sft_2a.pth`。单阶段命令直接使用 `--checkpoint_dir` 指定的目录。参数文件、数据目录、分词器目录和微批配置见 `--help`。断点含优化器状态、训练位置和配置校验。保持同一数据、批次、随机种子和上游权重续训。输出与断点目录可以搬迁。移动时保留同组权重、选择记录及文件修改时间。训练数据与分词器仍按路径、大小和修改时间校验，上一阶段权重按内容摘要校验。新监督掩码与旧训练断点的损失定义不同，请用新目录启动新训练。旧版完整模型权重仍可显式加载。

最佳与轮末 `.pth` 都按训练时的参数精度保存，CUDA 上可训练参数为 FP32，冻结参数为 BF16。2C 全量训练每份权重约 3.46 GiB。断点另含优化器状态。导出和推理时按需降精度。旧语言断点不可迁移。

## 可选 LoRA

加载已训练的完整 VLM 后可训练领域适配器，仅保存低秩参数和缩放系数。推理与导出使用同一份基础权重，`--lora` 根据适配器内记录的层名和矩阵合并权重，保留原始基础文件。LoRA 不参与默认训练链路。

```bash
source env.sh
base=/path/to/vlm_sft_2b_best_1024.pth
"$PYTHON" -m trainer.train_vlm_lora --data_path /path/to/domain.jsonl --from_weight "$base"
./run_eval.sh --checkpoint "$base" --lora out/lora_domain_1024.pth --image /path/to/test.jpg --prompt "读出图中文字"
./export_hf.sh --checkpoint "$base" --lora out/lora_domain_1024.pth --output_dir ./domain-model
```
