# Jllama-Vision 数据准备

语言基座由 Qwen3-0.6B 提供。无需构建纯文本预训练二进制流或先训练语言 SFT。混合微调使用可选的原始文本对话回放，统一由 Qwen3 分词。旧 uint16 打包文件无法表示 Qwen3 词元 ID。

## 当前实装训练集清单

下表为当前训练服务器已构建并投入训练的全部数据集（对应 `dataset/` 下的正式文件与 `dataset/val/build_report.json`、`dataset/stage2b_specialized/report.json`）。Stage 2A / 2B 启动时会自动并入 `model_identity_sft.jsonl`，Stage 2B（及可选 2C）还会自动并入 `stage2b_specialized/train.jsonl`。

| 阶段 | 文件 | `source` 标签 | 样本数 | 数据来源与用途 |
|---|---|---|---:|---|
| 1 | `vlm_pretrain_train.jsonl` | `cc3m_595k_bilingual` | 292,014 | Chinese-LLaVA + CC3M-595K 双语图像描述 |
| 1 | `vlm_pretrain_train.jsonl` | `minimind_v_pretrain_i2t` | 241,167 | MiniMind-V 单图描述对齐 |
| 1 | `vlm_pretrain_train.jsonl` | `sharegpt4v_pt` | 145,370 | ShareGPT4V-PT 详细描述 |
| **1 合计** | | | **678,551** | 对应验证集 `val/vlm_pretrain_val.jsonl`（2,000） |
| 2A | `vlm_sft_2a_train.jsonl` | `tallyqa` | 164,136 | TallyQA 计数与视觉问答 |
| 2A | `vlm_sft_2a_train.jsonl` | `llava_300k_zh` | 143,119 | 中文/双语 LLaVA 多轮指令 |
| 2A | `vlm_sft_2a_train.jsonl` | `llava_instruct_150k` | 143,119 | 原版 LLaVA-Instruct 英文指令 |
| 2A | `vlm_sft_2a_train.jsonl` | `refcoco` | 75,174 | RefCOCO 空间指代框定位 |
| 2A | `vlm_sft_2a_train.jsonl` | `vqav2` | 58,604 | VQAv2 通用视觉问答 |
| 2A | `vlm_sft_2a_train.jsonl` | `sharegpt4v_instruct` | 50,433 | ShareGPT4V-Instruct 细粒度指令 |
| 2A | `vlm_sft_2a_train.jsonl` | `docvqa` | 38,105 | DocVQA 文档理解 |
| 2A | `vlm_sft_2a_train.jsonl` | `rects_zh_ocr` | 19,488 | ReCTS 中文场景文字 OCR |
| 2A | `vlm_sft_2a_train.jsonl` | `llavar_ocr` | 19,164 | LLaVAR 文字密集图像微调 |
| 2A | `vlm_sft_2a_train.jsonl` | `chartqa` | 17,292 | ChartQA 图表理解与数值问答 |
| 2A | `vlm_sft_2a_train.jsonl` | `sft_t2t` | 86,416 | 纯文本 SFT 回放（与 `coig_cqia` 合计占 15.0%） |
| 2A | `vlm_sft_2a_train.jsonl` | `coig_cqia` | 42,166 | COIG-CQIA 中文纯文本回放 |
| 2A / 2B | `model_identity_sft.jsonl` | `model_identity_sft` | 256 | 中英文模型身份问答（默认 SFT 自动加载） |
| **2A 合计** | | | **857,472** | 主训练集 857,216 + 身份集 256；验证集 `val/vlm_sft_val.jsonl`（2,000）+ `val/llm_sft_val.jsonl`（1,964） |
| 2B | `vlm_sft_2b_train.jsonl` | `refcoco` | 75,174 | 高分辨率框定位子集 |
| 2B | `vlm_sft_2b_train.jsonl` | `docvqa` | 38,105 | 高分辨率文档理解子集 |
| 2B | `vlm_sft_2b_train.jsonl` | `rects_zh_ocr` | 19,488 | 中文场景 OCR 子集 |
| 2B | `vlm_sft_2b_train.jsonl` | `llavar_ocr` | 19,164 | 英文密集文字子集 |
| 2B | `vlm_sft_2b_train.jsonl` | `chartqa` | 17,292 | 图表理解子集 |
| 2B | `vlm_sft_2b_train.jsonl` | `sft_t2t` | 15,568 | 纯文本回放（与 `coig_cqia` 合计占 15.0%） |
| 2B | `vlm_sft_2b_train.jsonl` | `coig_cqia` | 14,295 | 中文纯文本回放 |
| 2B 专项 | `stage2b_specialized/train.jsonl` | `lusitano_v2_defect_box` | 17,505 | LUSITANOv2 布匹瑕疵定位（专项验证 4,999） |
| 2B 专项 | `stage2b_specialized/train.jsonl` | `synth_jdoc_ja_ocr` | 17,054 | Synth-JDoc 日文文档 OCR（专项验证 898） |
| **2B 合计** | | | **233,901** | 主训练集 199,086 + 专项 34,559 + 身份集 256；另含固定评测抽样 `stage2b_eval_600.jsonl`（600） |
| 3 | `vlm_dpo_train.jsonl` | `rlaif_v` | 40,510 | RLAIF-V 图文偏好对 |
| 3 | `vlm_dpo_train.jsonl` | `ultrafeedback` | 6,395 | UltraFeedback 英文纯文本偏好对 |
| 3 | `vlm_dpo_train.jsonl` | `ultrafeedback_zh` | 6,382 | UltraFeedback 中文纯文本偏好对 |
| 3 | `vlm_dpo_train.jsonl` | `rlhf_v` | 5,072 | RLHF-V 图文偏好对 |
| **3 合计** | | | **58,359** | 纯文本偏好对占 21.9%；另含调参集 `vlm_dpo_tune_5k.jsonl`（5,000）与验证集 `val/vlm_dpo_val.jsonl`（846） |

评测防泄露隔离集位于 `dataset/benchmark_holdout/`，覆盖 `chartqa`、`docvqa`、`mathvista`、`mmbench_cn`、`ocrbench`、`pope`、`refcoco`（本轮构建共拦截 103,879 张重合图像和 10 条纯文本）。缓存目录 `$JLLAMA_CACHE/raw_vlm/sources/` 中保留的早期分片（如 `llava_cot`、`ai2d`、`st_vqa`、`synthdog_zh_ocr`、`replay_en`）未合入上述最终训练集。

## 本地输入

在 `$JLLAMA_CACHE/raw_vlm` 或 `--raw_vlm_dir` 指定的目录中准备下列文件，图像路径相对于该目录。每行是一个 JSON 对象，UTF-8 编码。数据构建器读取本地文件，表中的公开数据需要先下载或转换。

| 文件 | 内容 |
|---|---|
| `stage1.jsonl` | 单图描述，冻结双塔对齐 |
| `stage2.jsonl` | 通用问答、OCR、图表、定位和多轮对话，2B 优先使用高分辨率任务 |
| `dpo.jsonl` | 图文或纯文本偏好对，chosen/rejected 共享相同上下文 |
| `text.jsonl` | 可选纯文本 SFT 对话，也可通过 `--text_replay_jsonl` 指定外部文件 |

```json
{"id":"s1","images":["a.jpg"],"source":"caption","conversations":[{"role":"user","content":"<image>\n描述图片。"},{"role":"assistant","content":"桌上放着一个蓝色杯子。"}]}
```

```json
{"id":"s2","images":["b.jpg","c.jpg"],"source":"ocr","conversations":[{"role":"user","content":"<image>\n<image>\n分别读出两张图里的数字。"},{"role":"assistant","content":"分别是 42 和 56。"}]}
```

```json
{"id":"d1","images":["a.jpg"],"source":"preference","chosen":[{"role":"user","content":"<image>杯子是什么颜色？"},{"role":"assistant","content":"蓝色。"}],"rejected":[{"role":"user","content":"<image>杯子是什么颜色？"},{"role":"assistant","content":"红色。"}]}
```

只有用户消息可以包含 `<image>`，数量与图片一一对应。完全省略时自动添加到首个用户消息。纯文本使用 `"images":[]`。不要手工写入 Qwen3 视觉占位符或角色头。DPO 对话最后一轮必须是不同的助手回答，前缀完全相同。构建与训练共用 [编码逻辑](../dataset/encoding.py)，拒绝超长、缺图、无有效监督和不匹配的样本。推理采用同一聊天模板和图像处理。

## 通用构建接口与预算参考

下表列出数据构建器与转换脚本默认识别的基础目录与建议来源（不含上文混合配方与 Stage 2B 专项补充，具体实装清单以「当前实装训练集清单」为准）：

| 阶段 | 构建器支持的来源 | 说明 |
|---|---|---|
| 1 | [MiniMind-V](https://huggingface.co/datasets/jingyaogong/minimind-v_dataset) | 可直接读取 `minimind-v_dataset/pretrain_i2t.parquet`，256×256 图片只作单切片对齐 |
| 1 | [Chinese-LLaVA](https://huggingface.co/datasets/LinkSoul/Chinese-LLaVA-Vision-Instructions) | 将对应 CC3M 标注放入 `Chinese-LLaVA-Vision-Instructions/chat_translated.json`，与 [CC3M-595K](https://huggingface.co/datasets/liuhaotian/LLaVA-CC3M-Pretrain-595K) 解压到 `LLaVA-CC3M-Pretrain-595K/images/` 的 GCC 图片匹配 |
| 2 | LLaVA-Instruct、[LLaVA-CoT](https://huggingface.co/datasets/Xkev/LLaVA-CoT-100k)（可选，当前未合入） | 识别 `LLaVA-Instruct-150K/llava_v1_5_mix665k.json` 和 `LLaVA-CoT-100k/train.jsonl`，图源放入 `coco_and_mix_images/` |
| 2 | ChartQA、DocVQA、RefCOCO、中文场景文字 | 先转为 stage2.jsonl，保留任务来源和原图语言。中文提问不代表图中包含汉字 |
| 3 | RLAIF-V、RLHF-V、UltraFeedback | 先转为 dpo.jsonl，纯文本偏好对建议约占 20% |

建议先用小样本检查匹配率。构建时将图片转为 RGB JPEG，长边最多保留 768 像素，短边小于 16 像素或长宽比超过 8 的图片须先处理。正式预算可从 65～75 万条描述、85～100 万条混合指令、5～6 万对偏好开始规划。各规模是目标，实际以清洗报告为准。合成中文表格通过 `--synth_zh_ocr_count` 启用，要求可用的中文字体。2B 按 `source` 的完整标签选取 OCR、图表、表格和定位等子集，也接受显式含框标记的对话。可用下划线或连字符分隔标签，例如 `garment_ocr`、`defect_box` 和 `llava-cot`。`background`、`inbox`、`stable`、`cotton` 不会被子串误判。切换到新规则后重新构建训练集，缺少这些来源时会告警并复用 2A 的图文数据。可选文本回放目标占各 SFT 阶段训练条数的 15%，数量不足时按实际计入。上游标注和底层图像可能分别授权，使用前请核对原始条款。

## 已下载的公开 Parquet

`scripts.prepare_public_vlm` 在 CPU 上读取 `$JLLAMA_CACHE/raw_vlm/sources/` 下已下载的分片，生成 `stage2.jsonl`、`dpo.jsonl`、`text.jsonl` 和评测排除索引。它支持 The Cauldron 的 `vqav2`、`ai2d`、`docvqa`、`st_vqa`，以及 `chartqa`、`refcoco`、`synthdog_zh_ocr`、过滤版 `llava_cot`。偏好分片放入 `rlaif_v`、`rlhf_v` 或 `ultrafeedback`。文本回放读取 `replay_en` 下的 UltraFeedback SFT 分片及 `replay_zh` 下的 COIG-CQIA JSONL。

```bash
source env.sh
"$PYTHON" -m scripts.prepare_public_vlm --raw "$JLLAMA_CACHE/raw_vlm"
./build_datasets.sh --raw_vlm_dir "$JLLAMA_CACHE/raw_vlm"
```

## 指定来源的混合训练集

`./prepare_datasets.sh` 在后台下载并构建指定训练集。服务器已有文本回放样本时可直接运行；新目录可以传入 `--sft-t2t /path/to/sft_t2t.jsonl`。脚本使用 Python 3.10 或更新版本，所需 CPU 依赖放在项目缓存中。下载和构建可从中断处继续，启动前会检查是否已有数据任务运行。

```bash
./prepare_datasets.sh --sft-t2t /path/to/sft_t2t.jsonl
./prepare_datasets.sh --status
tail -f logs/dataset-job.log
```

只下载时加 `--download-only`。构建日志是 `logs/recipe-build.log`，逐文件校验日志是 `logs/recipe-verify.log`。校验通过后，结果发布到 `dataset/`，报告位于 `dataset/val/build_report.json`。如果服务器已有早先启动的后台任务，`--status` 也会显示其 `logs/recipe-progress.log`。

`scripts.prepare_recipe_data` 读取分阶段准备的两份输入。 `--base` 指向已转换的 MiniMind-V、Chinese-LLaVA CC3M、ChartQA、DocVQA、RefCOCO、图文偏好及 COIG-CQIA。 `--sources` 指向补充下载目录。 `--raw` 指向最终交给构建器的输入目录。

| 阶段 | 新增或调整的来源 |
|---|---|
| 1 | ShareGPT4V-PT，使用匹配到的 COCO 与 LAION-CC-SBU 图像 |
| 2A / 2B | 双语 LLaVA、原版 LLaVA-Instruct、ShareGPT4V-Instruct、LLaVAR 微调集、ReCTS 和 TallyQA |
| 2A / 2B 文本回放 | 从 `sft_t2t.jsonl` 抽样，与 COIG-CQIA 混合 |
| 3 | RLAIF-V、RLHF-V，以及中英两种 UltraFeedback 偏好对 |

两份 LLaVA 语料中图像和英文对话均相同的样本会合并。Stage 2 的视觉指令不足预算时，从现有 VQAv2 加入样本。各来源经过图像匹配、评测去重和长度过滤，训练条数以 `val/build_report.json` 为准。ShareGPT4V 与 LLaVA-Instruct 可以共用 COCO 图包。导入 ShareGPT4V 的大 JSON 标注需要 `ijson`。

## 划分和审计

先将评测集 JSONL 和配图放到 `dataset/benchmark_holdout/`，执行 `python -m scripts.build_benchmark_holdout`。可选 `--pull_online 1` 尝试拉取部分公开评测集，须检查日志是否有跳过的来源。缺少评测集指纹时无法保证公开基准隔离。

`./build_datasets.sh` 按上游 ID、字节和 RGB 缩略摘要、64 位 dHash 对图像归组，同一多图样本关联的图也在同一组。采用簇级划分，跨阶段共享验证集隔离。纯文本按首个用户提示划分。对纯文本回放与纯文本偏好样本，如果某个用户问题归一化后至少有 16 个字符，且抽取的 13 字符片段均命中评测索引，则过滤该样本。报告中的 `text_holdout_blocked` 记录过滤条数。近似哈希和片段匹配存在误判及漏检风险。上游预训练语料不在本工具审计范围内。

训练文件为 `vlm_pretrain_train.jsonl`、`vlm_sft_2a_train.jsonl`、`vlm_sft_2b_train.jsonl`、`vlm_dpo_train.jsonl`，调参子集为 `vlm_dpo_tune_5k.jsonl`。验证文件与 `build_report.json` 位于 `dataset/val/`。一次构建会重新生成全部这些文件，缺少数据的阶段会写入空文件。小规模试验请指定独立的 `--out_dir`。没有样本的阶段无法开训。更换分词器或样本预算后重新构建数据。

## Stage 2B 专项数据

| 来源 | 训练任务 |
|---|---|
| [Synth-JDoc](https://huggingface.co/datasets/llm-jp/Synth-JDoc) | 用横排和竖排合成日文文档做原文转录，保留整页上下文。来源为 LLM-jp，数据按 CC BY 4.0 发布。 |
| [LUSITANOv2](https://zenodo.org/records/22150068) | 用真实产线布匹图片做单类瑕疵定位，包含良品图。发布者为 Carrilho 等，数据按 CC BY 4.0 发布。YOLO 框转换为本项目的 `0–1000` 坐标和框标记。 |

脚本在 CPU 上下载并转换两套数据，校验固定版本的文件大小和 SHA-256。下载约 62.4 GB，分段下载合并时还需临时空间。Synth-JDoc 按原始图像划分约 5% 验证集。LUSITANOv2 使用官方训练和验证划分，官方测试图像保留给独立测试。布匹定位输出统一类别「瑕疵」。沿用 [LUSITANOv2 论文](https://www.mdpi.com/2079-9292/15/19/4403) 的单类迁移评测筛选规则，整张排除含类别 `0` 以外框的图片，并在报告中记录数量。

```bash
cd /root/Jllama-Vision
mkdir -p logs
nohup ./prepare_stage2b.sh >> logs/stage2b-prepare.log 2>&1 &
tail -f logs/stage2b-prepare.log
```

任务中断后，用同一条命令继续下载。原始文件默认存于 `$JLLAMA_CACHE/stage2b_open_sources/`，也可用 `--cache-dir` 指定位置。`--download-only` 只下载，`--build-only` 使用缓存中已准备好的归档。构建完成后，`dataset/stage2b_specialized/train.jsonl` 由后续训练自动加载。同目录下的 `val.jsonl` 用于独立验证，`report.json` 记录来源、版本及实际行数。发布或复用这些数据时保留作者、数据链接和 [CC BY 4.0 署名信息](https://creativecommons.org/licenses/by/4.0/)。

训练结束后的权重比较复用 [固定 600 条专项评测清单](evaluation.md#stage-2b-专项评测)。该清单单独保存在 `dataset/stage2b_eval_600.jsonl`，从专项验证集抽取。

如果服务器无法访问 Zenodo，可在能下载的机器获取原始归档后传到缓存的 `lusitano_v2/` 目录。服务器任务使用 `--wait-for-lusitano` 时会先下载 Synth-JDoc，再等待并校验传入的布匹归档，随后自动转换。

上传较慢时，也可以在下载机器执行 `./prepare_stage2b.sh --cache-dir /path/to/raw-cache --pack-lusitano /path/to/LUSITANOv2_stage2b.tar`，上传生成的 TAR 和 `.sha256` 到服务器的 `stage2b_open_sources/`。服务器用 `--wait-for-lusitano-pack`，先转换日文集，再校验并合入训练包。布匹训练图按项目的 768 像素长边规格存储，框坐标仍使用归一化格式，官方训练和验证划分照原样保留。
