# Visio 可编辑方案主图与附图绘制规范（严格满足任务书“非 Agent/AIGC 生成”要求）

任务书明确要求：
> 正文与附件内附**方案主图与附图各一张**，将关键机制与子模块阐述清楚，附件包括实验记录报告、**可编辑版本方案图（非 Agent/AIGC 生成），建议采用 Visio 绘制网络框架图**。

请使用 **Microsoft Visio** 参照以下精确模块布局与配色规范手工绘制 `.vsdx` 原图，并同时导出高分辨率 PNG/PDF 放入 `report/latex/figures/` 与附件压缩包中。

---

## 一、方案主图（Figure 1: `CausalGraphRAG-Med` 总体框架图，建议横向宽版 `16:9` 或双栏通栏 `18 cm × 9.5 cm`）

自左向右分为 **四大核心模块泳道（Swimlanes）**：

### 模块 1：多源因果医学知识库与 GraphRAG 索引层（左侧浅蓝底框 `#EFF6FF`，边框 `#2563EB`）
- **输入 1**：外部精准医学图谱 `PrimeKG`（8,091 精炼核心节点、57,504 结构边）
- **输入 2**：EuropePMC 血管-代谢-神经免疫高引文献语料（237 篇，中位被引 303 次）→ LLM 因果抽取（870 条有向因果边）+ 13 条临床排他性约束边（`EXCLUDES_PATHOLOGY`）
- **核心产物**：统一因果异构图 `CausalMedKG`（8,774 实体、58,387 边）
- **双通道索引**：
  - 上分支：**Leiden 层级社区检测**（L0 宏社区 167 / L1 细社区 171）→ `LLM Global Community Summarizer` → 40 个全局机制社区报告 & 1536D 社区向量库
  - 下分支：**Text-Attributed Graph-LLM 编码器**（`1536D 实体医学文本向量` → 2 层关系/极性感知 `TransformerConv` → 128D 高阶结构语义节点嵌入）

### 模块 2：LangGraph 患者级因果推理与冲突反思智能体（中上浅橙底框 `#FFF7ED`，边框 `#EA580C`）
画出 **4 节点有向状态机循环**：
1. `ClinicalProfileParser`（解析患者无标签 EHR 血压/血糖/血脂 + 生物标志物/量表，区分正向病理种子与排他健康种子）
2. `MultiHopCausalRetriever`（Local 2–3 跳因果路径搜索：血压/血糖/血脂 → 血脑屏障/胰岛素抵抗/小胶质细胞炎症 → AD/PD；+ 排他性负边检索；+ Global Top-3 社区检索）
3. `CausalLLMReasoner`（OpenAI LLM 输出：6 维机制风险轴评分 + 冲突分数 $c_i$ + 阶段先验 + 因果链摘要向量 `1536D`）
4. `ConflictReflector`（条件反思分支：若 $c_i \ge 0.55$，如孤立高血压但认知正常 / SWEDD 震颤拟态，触发二次反思重权）

### 模块 3：三模态临床编码与冲突感知门控融合网络（中下浅紫底框 `#F5F3FF`，边框 `#7C3AED`）
- **三路原始临床输入**（与原基线 100% 公平对齐）：
  - `EHR 编码器`（MLP + BN + GELU）
  - `BIO 量表/生标编码器`（MLP + BN + GELU）
  - `3D-MRI 编码器`（固定 `CNN_3D`, $64^3 \to 64\text{D}$）
- **模态感知 Local Graph-LLM 交叉注意力**（引入极性嵌入 $+1/-1$）→ **Conflict-Aware Gate $\alpha_m$**（根据冲突分数 $c_i$ 与排他证据 $e_i$ 动态衰减噪声先验）
- **跨模态协同交互**：`EHR ↔ BIO` 双向交叉注意力 → `MRI ← (EHR+BIO)` 跨尺度对齐
- **Global GraphRAG + Agent 融合门控**：融合社区记忆向量与 Agent 推理向量，经跨模态对比对齐正则与软先验校准头输出最终多分类概率

### 模块 4：可解释因果诊断输出与全队列统计评估（右侧浅绿底框 `#ECFDF5`，边框 `#059669`）
- **输出 1**：疾病分型概率（AD/MCI/NC 或 PD/Control/SWEDD/Prodromal）
- **输出 2**：患者级可追溯因果证据链（血管/代谢因子 → 神经免疫介质 → 诊断依据 + 排他性冲突警告）
- **评估闭环**：4 队列 × 5 随机种子 × 10,000 次配对 Bootstrap/置换检验 + 参数/算力/Token 气泡图

---

## 二、方案附图（Figure 2: 核心子模块机制详图，建议单栏或双栏 `16 cm × 8 cm`）

建议采用 **左右双联子图结构**，精确拆解两个最具创新性的微架构：

### 左子图 (a)：Text-Attributed Graph-LLM 与多跳因果检索微结构
- 展示实体文本属性 `Text(v)` 经 `text-embedding-3-small (1536D)` 投影为 $h_v^{(0)}$；
- 展示带关系类型嵌入 $e_r$ 与因果极性嵌入 $e_{\text{sign}} \in \{+1, -1\}$ 的 2 层 `TransformerConv` 消息传递公式：
  $$h_v^{(l+1)} = \text{LayerNorm}\Big(h_v^{(l)} + \text{MultiHeadAttn}\big(h_v^{(l)}, \{h_u^{(l)}, e_r + e_{\text{sign}}\}_{u \in \mathcal{N}(v)}\big)\Big)$$
- 标注自监督双目标损失：$\mathcal{L}_{\text{G-LLM}} = \mathcal{L}_{\text{CausalMargin}} + \lambda \mathcal{L}_{\text{TextAlign}}$。

### 右子图 (b)：Conflict-Aware Uncertainty Gate（冲突感知不确定性门控）与反思闭环
- 画出输入张量：`Modality Feature` $f_m$、`Retrieved KG Context` $k_m$、以及来自 Graph Agent 的二维冲突元数据 $[c_{\text{conflict}}, e_{\text{excl}}]$；
- 经拼接与门控 MLP + Sigmoid 输出通道级权重 $g_m \in (0, 1)^D$，执行残差注入 $\tilde{f}_m = \text{LN}(f_m + g_m \odot k_m)$；
- 在下方用 2 个对比小框直观展示机制效果：
  - **高冲突案例（如 SWEDD / 健康人伴孤立高血压）**：$c_{\text{conflict}} \uparrow \Rightarrow g_m \downarrow$，阻断误注入病理先验；
  - **低冲突因果一致案例（如高血压+糖尿病+APOE+认知下降）**：$c_{\text{conflict}} \downarrow \Rightarrow g_m \uparrow$，放大神经免疫多跳因果信号。
