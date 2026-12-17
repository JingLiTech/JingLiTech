# Jllama-Vision 训练损失

## 一、Qwen3 监督位置与大词表开销

直接使用后训练版 Qwen3。训练样本经原生对话模板编码，在未移位的 labels 上标记助手正文及结束符，随后只将目标移位一次。先取有效位置的末层隐藏向量，再分块计算共享输出头和 FP32 交叉熵。训练时返回逐位置对数概率和有效计数，不保留完整词表 Logits。

## 二、多模态序列掩码准则（贯穿 Stage 1 ~ Stage 3）

对于包含 $M$ 张图像（第 $m$ 张图像分配 $K_m \in \{1, 3, 5\}$ 个切片，占 $144 K_m$ 个 `<|image_pad|>`）的多模态输入序列，各区间的嵌入来源与损失掩码严格定义如下：

| 序列片段 | Token 表示 | 输入嵌入 $e_t$ 来源 | 移位前监督标签 `labels` | 掩码 $m_{t-1}$ | 说明 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| 视觉起始符 | `<\|vision_start\|>` (`ID=151652`) | `embed_tokens(151652)` | `-100` | `0` | 仅作视觉边界提示上下文 |
| **连续视觉块** | `<\|image_pad\|>` (`ID=151655`) $\times 144 K_m$ | **投影器输出** $Z_{\text{vis}}$ | **`-100`** | **`0`** | **连续软特征非离散词元，不计算词表交叉熵** |
| 视觉结束符 | `<\|vision_end\|>` (`ID=151653`) | `embed_tokens(151653)` | `-100` | `0` | 仅作视觉边界提示上下文 |
| 用户提问 / 工具返回 | `system / user / tool` 文本 | `embed_tokens(x_t)` | `-100` | `0` | 多模态条件上下文前缀 |
| 助手角色头 | `<\|im_start\|>assistant\n` | `embed_tokens(x_t)` | `-100` | `0` | 推理时由模板自动拼接 |
| 模板空思考前缀 | 紧跟角色头的 `<think>\n\n</think>\n\n` | `embed_tokens(x_t)` | `-100` | `0` | 与关闭思考时预填充的提示一致 |
| **助手回复与结束符** | 正文、非空思考及 `<\|box_start\|>` + `<\|im_end\|>\n` | `embed_tokens(x_t)` | **`x_t`** | **`1`** | **唯一参与梯度反传监督的目标区间** |
| 右侧填充区 | `<\|endoftext\|>` (`ID=151643`) | `embed_tokens(151643)` | `-100` | `0` | 因果掩码保证前文不会关注到右侧 PAD |

---

空思考前缀保留在输入中。按当前分词器编码精确匹配，非空推理和正文中的标签不受影响。SFT、LoRA、DPO 的偏好评分与 NLL、验证和视觉依赖评测共用此掩码。

移位后 $m_t$ 由位置 $t+1$ 的标签是否有效决定。

## 三、Stage 1：跨模态特征空间对齐损失与梯度路径

### 1. 损失定义

令视觉塔参数 $\theta_{\text{vit}}^0$（预加载 `SigLIP2-Large`）与语言主干参数 $\theta_{\text{llm}}^0$（加载 Qwen3-0.6B）全部冻结，仅优化跨模态投影器参数 $\phi$。设输入图像集合为 $I$，双层视觉特征为 $(H_{16}(I), H_{24}(I))$，融合嵌入序列为：

$$
e_t(\phi) = \begin{cases}
P_\phi\!\left(H_{16}(I), \, H_{24}(I)\right)_{t \in \mathcal{I}_{\text{vis}}}, & x_t = \texttt{<|image\_pad|>} \\[6pt]
\text{Embed}_{\theta_{\text{llm}}^0}(x_t), & x_t \neq \texttt{<|image\_pad|>}
\end{cases}
$$

最小化冻结语言主干条件下的图像描述文本负对数似然：

$$
\mathcal{L}_{\text{Stage1}}(\phi) = -\frac{1}{\sum_{b=1}^{B}\sum_{t=1}^{T-1} m_{b,t}} \sum_{b=1}^{B}\sum_{t=1}^{T-1} m_{b,t} \cdot \log P_{\theta_{\text{llm}}^0}\!\left(x_{b, t+1} \;\middle|\; e_{b, 1}(\phi), \dots, e_{b, t}(\phi)\right)
$$

### 2. 反向传播梯度路径分析

由链式法则，投影器参数 $\phi$ 的梯度完全经由冻结语言主干的 28 层注意力矩阵回传至视觉位置 $s \in \mathcal{I}_{\text{vis}}$：

$$
\frac{\partial \mathcal{L}_{\text{Stage1}}}{\partial \phi} = \sum_{b=1}^{B} \sum_{s \in \mathcal{I}_{\text{vis}}^{(b)}} \left(\frac{\partial \mathcal{L}_{\text{Stage1}}}{\partial e_{b, s}}\right)^{\!\top} \frac{\partial P_\phi(H_{16}^{(b)}, H_{24}^{(b)})_s}{\partial \phi}
$$

这从数学上解释了 [training.md](./training.md) 中的实现约束：
- $H_{16}, H_{24}$ 对 $\phi$ 为常量输入，故 `VisionTower` 前向可安全置于 `torch.no_grad()` 内；
- $\partial \mathcal{L}_{\text{Stage1}} / \partial e_{b, s}$ 依赖语言主干前向激活图，故 `Qwen3Model` 只能设 `requires_grad_(False)`（省去参数梯度 $\partial \mathcal{L} / \partial \theta_{\text{llm}}^0$ 与优化器状态），**不能**置于 `torch.no_grad()` 内。

---

## 四、Stage 2A / 2B / 2C：渐进式混合模态联合 SFT 损失

### 1. 混合模态统一目标函数

数据集中混合图文样本（$I^{(b)} \neq \varnothing$）与约 `15%` 纯文本回放样本（$I^{(b)} = \varnothing$，此时 $\mathcal{I}_{\text{vis}}^{(b)} = \varnothing$，退化为纯文本前向）：
- **Stage 2A** 优化参数集 $\Theta_{\text{2A}} = \{\phi, \, \theta_{\text{llm}}\}$（冻结 $\theta_{\text{vit}}^0$）；
- **Stage 2B** 优化参数集 $\Theta_{\text{2B}} = \{\theta_{\text{vit}}^{\text{L19..L24}}, \, \phi, \, \theta_{\text{llm}}\}$（冻结视觉塔前 18 层 $\theta_{\text{vit}}^{\text{L1..L18}}$）。

2B 还解冻视觉末尾 LayerNorm。可选 2C 解冻视觉塔全部层。各子阶段均最小化全批次有效助手监督词元加权交叉熵：

$$
\mathcal{L}_{\text{Stage2}}(\Theta) = -\frac{1}{\sum_{b=1}^{B}\sum_{t=1}^{T-1} m_{b,t}} \sum_{b=1}^{B}\sum_{t=1}^{T-1} m_{b,t} \cdot \log P_{\Theta}\!\left(x_{b, t+1} \;\middle|\; x_{b, \le t}, \, I^{(b)}\right)
$$

每个累积窗口按有效监督词元总数归一化。对各微批次的交叉熵求和反传，更新前将所有梯度除以该窗口有效词元总数，再裁剪梯度。尾窗按实际计数计算。这样短回答与长回答按词元权重参与优化。

### 2. 参数组同步余弦退火学习率

对各可训参数组 $g \in \{\text{proj}, \text{llm}, \text{vit\_top}\}$ 按优化器更新步数 $s \in [1, S_{\text{total}}]$（预热步数 $W = \max(1, \lfloor r_{\text{warmup}} S_{\text{total}} \rfloor)$）同步调度：

$$
\text{lr}_g(s) = \begin{cases}
\eta_{\max, g} \cdot \dfrac{s}{W}, & 1 \le s \le W \\[8pt]
\eta_{\max, g} \cdot \left(0.1 + 0.45\left(1 + \cos\dfrac{\pi(s - W)}{\max(1, S_{\text{total}} - W)}\right)\right), & W < s \le S_{\text{total}}
\end{cases}
$$

---

## 五、Stage 3：反幻觉与偏好对齐 VLM-DPO 损失（修正归一化版）

### 1. 原始序列对数似然与偏好评分分离定义

给定偏好样本四元组 $(I^{(i)}, x^{(i)}, y_w^{(i)}, y_l^{(i)})$（纯文本偏好对 $I^{(i)} = \varnothing$），共享冻结视觉塔单次提取特征 $H^{(i)} = (H_{16}(I^{(i)}), H_{24}(I^{(i)}))$。

为彻底避免开启长度归一化时对 NLL 锚定项造成**二次长度归一化**，严格区分以下两个量：

1. **未经平均的助手序列总对数似然** $S(\cdot)$ **与有效词元数** $N_y$：

   $$
   S_\theta(y \mid x, H) = \sum_{t=1}^{T-1} m_t \cdot \log P_\theta(y_t \mid x, y_{<t}, H), \qquad N_y = \sum_{t=1}^{T-1} m_t
   $$

2. **仅用于 DPO 偏好比较的评分函数** $S_{\text{pref}}(\cdot)$：

   $$
   S_{\text{pref}, \theta}(y \mid x, H) = \begin{cases}
   \dfrac{S_\theta(y \mid x, H)}{\max(N_y, 1)}, & \text{当开启长度归一化 }(\texttt{--length\_norm 1}) \\[10pt]
   S_\theta(y \mid x, H), & \text{默认不开启长度归一化 }(\texttt{--length\_norm 0})
   \end{cases}
   $$

   参考模型 $\pi_{\text{ref}}$ 同理定义 $S_{\text{pref}, \text{ref}}(y \mid x, H)$。

### 2. DPO + NLL 联合目标函数

仅对最后候选回复评分，历史助手消息作为上下文。对累积窗口内优选与劣选两侧监督均非空（$N_{w, i} > 0$ 且 $N_{l, i} > 0$）的有效样本索引集 $\mathcal{V}$，定义隐式奖励差（Margin）：

$$
\Delta r_i = \beta \Big[\big(S_{\text{pref}, \theta}(y_w^{(i)} \mid x^{(i)}, H^{(i)}) - S_{\text{pref}, \text{ref}}(y_w^{(i)} \mid x^{(i)}, H^{(i)})\big) - \big(S_{\text{pref}, \theta}(y_l^{(i)} \mid x^{(i)}, H^{(i)}) - S_{\text{pref}, \text{ref}}(y_l^{(i)} \mid x^{(i)}, H^{(i)})\big)\Big]
$$

最终 Stage 3 损失由 **Bradley-Terry 偏好项**（基于 $S_{\text{pref}}$）与 **优选回答 Token 平均 NLL 流畅度锚定项**（始终基于未单句平均的原始和 $S_\theta$）相加组成：

$$
\mathcal{L}_{\text{Stage3}}(\theta) = \underbrace{-\frac{1}{|\mathcal{V}|} \sum_{i \in \mathcal{V}} \log \sigma(\Delta r_i)}_{\mathcal{L}_{\text{DPO}}} \;+\; \lambda_{\text{nll}} \cdot \underbrace{\left(-\frac{1}{\sum_{i \in \mathcal{V}} N_{w, i}} \sum_{i \in \mathcal{V}} S_\theta\!\left(y_w^{(i)} \;\middle|\; x^{(i)}, H^{(i)}\right)\right)}_{\mathcal{L}_{\text{NLL}}}
$$

- **超参数说明**：$\beta = 0.15$、$\lambda_{\text{nll}} = 0.05$ 及 `length_norm = 0` 为初始基线设定；由于开启 `length_norm = 1` 时单步对数概率均值量级约为总和的 $1 / \bar{N}_y$，若切换 `length_norm = 1`，需在 `5k` 调参子集上同步重新标定 $\beta$（例如上调至 $1.5 \sim 2.5$），具体对照矩阵见 [ablation.md](./ablation.md)。
