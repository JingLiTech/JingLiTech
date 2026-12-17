# Jllama-Vision 评估与导出

> 状态：下列公开基准是评测计划，尚无正式训练后的得分。

---

## 一、为什么不能仅看验证集 PPL 与 DPO 偏好准确率？

训练期固定验证集的 Teacher-Forcing 困惑度（`val_mm_ppl` / `val_text_ppl`）与 `pref_acc` 具有便于在训练中定期统计的优点，但无法充分检验 VLM 的真实能力：
1. **语言先验捷径（Language-Prior Shortcutting）**：即便完全不看图片，语言模型也能凭高频句式在开放式描述上取得较低的 PPL；
2. **细粒度事实与数值敏感度缺失**：OCR 看错一个数字、图表算错正负号、边界框偏移半个机身，在整句平均交叉熵上仅体现为微小波动，但在实际任务中属于完全错误；
3. **生成期长程幻觉**：自回归自由生成（Free-form Generation）时的累积暴露偏差无法由 Teacher-Forcing PPL 反映。

因此，本项目建立 **“四层递进评估体系”**：**训练在线监控 → 视觉依赖度三元组盲测 → 标准公开视觉任务基准 → 纯文本能力保持审计**。

---

## 二、第 1 层：训练期在线双轨监控指标

1. 以原始 Qwen3-0.6B 为语言基线，固定聊天模板和验证样本，单独记录微调前的纯文本表现。
2. Stage 1 和 Stage 2 输出 `[Val PPL]`。其中 `mm` 按全部多模态有效监督词元计算，`vqa`、`ocr`、`box`、`cot` 由来源字段中的完整标签划分。计算 PPL 和视觉对照 NLL 时排除模板自动添加的空思考前缀，比较旧模型时需使用同一套新掩码重新评测。Stage 2 有纯文本验证样本时还计算 `text`。选择最佳权重时，使用 0.85 × 图文平均损失 + 0.15 × 文本平均损失。没有文本验证集时只比较图文平均损失。
3. Stage 3 按验证集的 `dpo_loss` 选最佳权重。日志输出总体 `pref_acc`、图文 `mm_pref_acc`、纯文本 `text_pref_acc`。优选回答比劣选更长的一组记作 `long_acc`，其余记作 `short_acc`。没有样本的分组不输出。

---

## 三、第 2 层：视觉依赖度三元组盲测（Visual Reliance Sanity Probe）

为定量检验模型是否真正利用了视觉特征而非依赖文本先验猜答案，`scripts/eval_visual_reliance.py` 对同一批确定性视觉问答样本（默认最多 500 道）分别在三种图像输入条件下执行推理：

1. **真实原图组**（$I_{\text{orig}}$）：正常输入对应测试图片；
2. **块乱序破坏组**（$I_{\text{shuf}}$）：将原图切为 $8 \times 8$ 块后随机打乱空间排列（保留色彩统计分布，破坏空间结构与文字可读性）；
3. **空白均值图组**（$I_{\text{blank}}$）：输入全 `(128, 128, 128)` 中性灰空白图（完全剥夺视觉信息）。

**核心诊断判据**：
- **视觉准确率增益**：$\Delta \text{Acc}_{\text{vis}} = \text{Acc}(I_{\text{orig}}) - \max\!\big(\text{Acc}(I_{\text{shuf}}), \, \text{Acc}(I_{\text{blank}})\big)$；
- **视觉条件似然增益**：$\Delta \mathcal{L}_{\text{vis}} = \mathcal{L}_{\text{NLL}}(I_{\text{blank}}) - \mathcal{L}_{\text{NLL}}(I_{\text{orig}})$。
- 若某类任务上 $\text{Acc}(I_{\text{orig}}) \approx \text{Acc}(I_{\text{blank}})$，应检查任务是否确实依赖图片、样本量和识别准确率，再分析模型是否走语言捷径。

---

## 四、第 3 层：标准公开视觉任务基准矩阵（单卡 RTX 4090 离线可跑）

下表为正式评测计划。固定提示、推理设置和随机种子，记录软硬件版本。`scripts/eval_vlm_benchmarks.py` 已提供本地 JSONL 预测及 `exact`、`relaxed`、`anls`、`box` 四种评分。各基准的下载、数据转换与专用官方评测器需另行准备。

| 评估能力维度 | 标准公开评测集 | 评测子集 / 规模 | 核心评估指标 | 重点考察内容 |
| :--- | :--- | :---: | :--- | :--- |
| **中文综合视觉理解** | **`MMBench-CN`** | `dev` (`~4.3K` 题) | CircularEval **Accuracy (%)** | 中文语境下的属性识别、空间关系、常识与逻辑推理（抗选项顺序偏置） |
| **通用视觉问答** | **`VQAv2`** / **`SEED-Bench-Img`** | `val` 抽样 / 全量多选 | VQA **Accuracy (%)** | 自然场景物体识别、动作判断与基础计数 |
| **中英文综合 OCR** | **`OCRBench`** | 全量 `1,000` 题 | **Total Score (`/1000`)** | 场景中英文识别、手写字、艺术字与键值信息抽取 |
| **文档理解** | **`DocVQA`** | `val` | **ANLS** *(平均归一化编辑距离)* | 扫描文档、表单与排版文字精确读取（重点检验 `Dynamic AnyRes` 收益） |
| **图表理解与算术** | **`ChartQA`** | `test` (`human` + `augmented`) | **Relaxed Accuracy (±5%)** | 柱状图/折线图/饼图数值读取与 `<think>` 增幅比例计算 |
| **空间指代框定位** | **`RefCOCO / RefCOCO+ / RefCOCOg`** | `val` | **`Acc@IoU >= 0.5` (%)** | 解析 `<\|box_start\|>[x1,y1,x2,y2]<\|box_end\|>` 还原原图坐标计算交并比 |
| **视觉物体幻觉** | **`POPE`** | `Random / Popular / Adversarial` (`9,000` 题) | **F1 Score (%)** + `Yes-Ratio` | 考察模型是否顺从诱导性提问捏造不存在的高频共现物体 |
| **多模态数学推理** | **`MathVista`** | `testmini` (`1,000` 题) | **Accuracy (%)** | 几何图形、函数图像与科学图表推理（对比开启/关闭 `--open_thinking`） |

---

## 五、第 4 层：纯文本语言能力保持审计（防遗忘回归测试）

固定原始 Qwen3-0.6B 权重、分词器、聊天模板、思考开关、测试集及解码方式。对各阶段的纯文本输出进行配对比较。下列阈值是目标。

| 纯文本评估项 | 评测集与方法 | 对比基线 | 目标退化率约束 |
| :--- | :--- | :--- | :--- |
| **中文学科与常识知识** | **`C-Eval` (`val`)** + **`CMMLU` (`dev/test` 子集)** 5-shot / 0-shot 准确率 | 原始 Qwen3-0.6B | 相对退化率 $\le 3.0\%$ |
| **通用双语指令拟合度** | 固定纯文本验证集 `val_text_ppl` | 原始 Qwen3-0.6B | `PPL` 增幅 $\le 5.0\%$ |
| **工具调用协议稳定性** | 工具调用专项测试集（JSON 参数合法性 + 函数名精确匹配率） | 原始 Qwen3-0.6B | 格式合法率与匹配率退化 $\le 2.0\%$ |

PPL 增幅按（微调后 PPL / 原始 PPL − 1）计算。准确率类相对退化率定义为：

$$
\text{Relative Degradation} = \frac{\text{Score}(\text{Qwen3-0.6B}) - \text{Score}(\text{Stage 2B / 3})}{\max(\text{Score}(\text{Qwen3-0.6B}), 10^{-6})} \times 100\%
$$

若退化率超出阈值，优先在下一轮微调中将纯文本回放占比从 `15%` 上调至 `20%~25%` 或下调语言主干学习率（详见 [ablation.md](./ablation.md)）。

## Stage 2B 专项评测

从 `dataset/stage2b_specialized/val.jsonl` 固定抽取 600 条。日文 OCR、有瑕疵布匹、良品各 200 条，组内用种子 `42` 和样本 ID 的 SHA-256 排序。抽样清单默认存到 `dataset/stage2b_eval_600.jsonl`，包含原图相对路径、提问和参考答案。下次评估直接复用此文件。

```bash
source env.sh
"$PYTHON" -m scripts.eval_stage2b sample
# Stage 2B 完成后运行
"$PYTHON" -m scripts.eval_stage2b compare
```

两份权重按同一清单贪心解码。仅日文 OCR 开启 OCR 切片，最多生成 2,048 个 token，布匹最多生成 512 个。总序列上限设为 3,072，给整页识别留出切片和输出空间。

| 指标 | 计算方法 |
|---|---|
| 日文 CER | 字符编辑距离总和除以参考字符总数。统一 Unicode NFC，去除首尾空白，保留正文标点、空格和换行。 |
| 布匹多框定位 | 有瑕疵图上，解析全部标记框，在 IoU ≥ 0.5 时做一对一最大匹配，报告汇总精确率、召回率和 F1，并单列含多个真实框的子集。重复框、未匹配框及无效框计入误检。 |
| 良品误报率 | 200 张良品图中，输出了有效框或疑似框的图像比例。标记残缺的框、越界框和裸坐标框都作为误报处理。同时报告「未见瑕疵。」的精确回答率。 |

汇总写入 `logs/stage2b-eval/comparison.json`，逐条预测保存在同目录的 `best.jsonl` 和 `last.jsonl`。报告保留抽样清单的 SHA-256。比较后按 [训练交接流程](training.md#启动与恢复) 显式选择 Stage 3 的初始权重。复测其他权重时可用 `--best` 和 `--last` 指定两份文件，并用 `--output-dir` 保留独立报告。

## 六、本地评测与交付

```bash
source env.sh
"$PYTHON" -m scripts.eval_vlm_benchmarks --data_path /path/to/benchmark.jsonl --metric exact
"$PYTHON" -m scripts.eval_visual_reliance --data_path /path/to/vqa.jsonl
./export_hf.sh --output_dir ./Jllama-Vision-928M
```

本地评测接受每行含 `question`、`answer`（或 `answers`）和可选 `image` 的 JSONL，图像相对标注目录定位。工具提供通用评分和扰动对照。正式报告仍须采用对应基准的题目划分、答案抽取和官方计分协议，不能用通用精确匹配替代 CircularEval 等专用评测。

批量调用 `model.generate` 支持左右填充，内部统一使用左填充解码，返回值保留传入的前缀布局。可显式提供二维 `attention_mask`。

导出目录包含 BF16 权重、配置、原生 tokenizer 及多模态 Python 模型代码。仅对自己已审阅的本地目录启用自定义模型代码。以下示例已在 Transformers 4.57.6 上测试，分词器按原始 Qwen3 规则加载。

```python
from transformers import AutoModel, AutoTokenizer

path = "./Jllama-Vision-928M"
tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, fix_mistral_regex=False)
model = AutoModel.from_pretrained(path, local_files_only=True, trust_remote_code=True, dtype="auto").eval()
```

多模态调用需准备与训练一致的占位符、切片和槽位。图片编码示例见 [推理入口](../eval_vlm.py)。
