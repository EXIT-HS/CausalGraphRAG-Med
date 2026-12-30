# 《知识图谱与认知智能》（2026秋）大作业附件：CausalGraphRAG-Med 全流程实验记录报告

> 本 Markdown 文档与同目录编译版 PDF（`Appendix_Experimental_Record.pdf`）内容保持一致，便于 GitHub 在线审阅与本地归档。

## 1. 软硬件与可复现环境锁定

| 配置项 | 实测规格 |
| :--- | :--- |
| 操作系统 | Windows 11 x64 (PowerShell 5.1) |
| 本地计算 GPU | NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM, CUDA 11.8) |
| Python 与深度学习框架 | Python 3.13.2, PyTorch 2.7.0+cu118, PyTorch Geometric 2.8.1 |
| 图谱与智能体依赖 | NetworkX, igraph, leidenalg, LangGraph, OpenAI Python SDK 2.41.0 |
| 神经影像解析 | NiBabel 5.5.0（零拷贝读取 153 GB 原始 `.nii` 磁共振数据） |
| 推理大模型矩阵 | `gpt-4o-mini`, `gpt-4.1-mini`（主）, `gpt-4o`（Val 缩放档）, `text-embedding-3-small` |
| 全栈工程与实验存档 | 12 核心流水线脚本 + 9 核心模块 + 单测（**5,393 行核心代码**），240 轮五随机种子评估，**556 份 CSV**（共 597 份存档） |
| 全项目 OpenAI API 支出 | **\$10.8784 USD**（12,316 次调用、16,282,520 Tokens，远低于 \$25.00 预算上限） |

## 2. 四队列多模态数据对齐、分层划分与防泄露审计

| 队列 | 总样本 (独立患者) | Train / Val / Test | 特征维 (EHR/MRI/Bio) | 全量类别分布 | 验证集类别分布 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **PPMI** | 404 (198) | 258 / 65 / 81 | 4 / 64 / 37 | `{0:120, 1:132, 2:72, 3:80}` | `{0:19, 1:21, 2:12, 3:13}` |
| **AIBL** | 516 (516) | 329 / 83 / 104 | 2 / 64 / 5 | `{0:358, 1:86, 2:72}` | `{0:58, 1:14, 2:11}` |
| **ADNI** | 837 (837) | 535 / 134 / 168 | 14 / 64 / 39 | `{0:211, 1:475, 2:151}` | `{0:34, 1:76, 2:24}` |
| **NACC** | 3,708 (3,708) | 2,372 / 594 / 742 | 53 / 64 / 43 | `{0:2116, 1:879, 2:713}` | `{0:339, 1:141, 2:114}` |

- **100% 基线对齐验证**：四个队列共 876 例验证样本的 `val_record_id` 与真实标签 `y_true` 均与任务 4 基线（`PrimeKG`、`DementiaHKG`）实现 100.0% 逐行一致。
- **零标签泄露单元测试**：`tests/test_pipeline_integrity.py` 全部通过（`[ALL 3 INTEGRITY TESTS PASSED]`），验证：（1）`*_clinical_records.json` 零标签列；（2）`CausalMedKG` 节点/边/社区嵌入完整性；（3）所有 5 组消融模型前向传播无异常且 PCA/Scaler 仅在训练集拟合。

## 3. 外部因果文献抓取与 CausalMedKG 构建统计

- **EuropePMC 高被引因果语料库**（`data/external/pubmed/europepmc_causal_corpus.jsonl`）：237 篇核心文献（1986–2024，中位被引 **303 次**）：血管血压–AD 60 篇、糖代谢/糖尿病–AD 58 篇、血脂/APOE–神经免疫–AD 60 篇、神经免疫–PD/SWEDD 59 篇。
- **LLM 因果三元组抽取**（`data/processed/causal_kg/pubmed_causal_triples.jsonl`）：`gpt-4o-mini` 抽取 986 条原始有向因果三元组（0 解析错误，花费 \$0.0909），标准化去重后入库 870 条。
- **CausalMedKG 统一图谱**（`data/processed/graphrag_index/causal_medkg_edges.csv`）：
  - **节点数**：8,774（均具备 1536D 文本属性嵌入）
  - **总边数**：58,387（PrimeKG 四队列 12 列子图 57,504 + EuropePMC 因果边 870 + 专家审核排除/核心级联边 13）
  - **边方向符号**：正向促病/关联边 58,264，排除/抑制边 123
  - **Leiden 层次社区**：L0 = 167 宏观社区（$Q = 0.3806$），L1 = 171 精细社区（$Q = 0.4837$），Top-40 社区生成 LLM 全局机制报告（`community_reports.json`）。

## 4. 纯零样本 LLM 缩放律与反思闭环触发统计

| 队列 | 推理模型 | Zero-Shot Acc | Zero-Shot F1 | Zero-Shot AUC | 反思闭环触发率 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| PPMI | `gpt-4o-mini` | 0.6000 | 0.4701 | 0.7450 | 0 / 404 (0.0%) |
| PPMI | `gpt-4.1-mini` | 0.6000 | 0.4593 | 0.7441 | 14 / 404 (3.5%) |
| PPMI | `gpt-4o` (Val) | **0.6154** | **0.4814** | **0.7713** | 0 / 65 (0.0%) |
| AIBL | `gpt-4o-mini` | 0.8193 | 0.7083 | 0.8944 | 0 / 516 (0.0%) |
| AIBL | `gpt-4.1-mini` | 0.8193 | 0.7491 | 0.9358 | 1 / 516 (0.2%) |
| AIBL | `gpt-4o` (Val) | **0.8313** | **0.7797** | **0.9454** | 0 / 83 (0.0%) |
| ADNI | `gpt-4o-mini` | 0.6343 | 0.6471 | 0.8942 | 0 / 837 (0.0%) |
| ADNI | `gpt-4.1-mini` | **0.7836** | 0.7747 | 0.9018 | 65 / 837 (7.8%) |
| ADNI | `gpt-4o` (Val) | **0.7836** | **0.7815** | **0.9101** | 0 / 134 (0.0%) |
| NACC | `gpt-4o-mini` | 0.6397 | 0.5080 | 0.7804 | 0 / 3,708 (0.0%) |
| NACC | `gpt-4.1-mini` | 0.7323 | **0.6746** | **0.8685** | 49 / 3,708 (1.3%) |
| NACC | `gpt-4o` (Val) | **0.7424** | 0.6728 | 0.8555 | 8 / 594 (1.3%) |

## 5. 新版任务书三大重点关注事项专项量化审计（`scripts/10_audit_taskspec_highlights.py`）

- **支柱一（提升知识库表现力、降低冗余）**：相对全量 PrimeKG（129,375 节点 / 810 万边），`CausalMedKG` 剪枝 **93.2%** 节点与 **99.3%** 冗余边，跨队列子图去重消除 **43.7%** 重复边（`102,210 → 57,504`），KG 编码器参数量较 PrimeKGL 压缩 **96.4%**（`16.55M → 0.60M`，总模型压缩 **13.4×**），同时将实体 1536D 医学文本语义覆盖率由 0% 提升至 **100%**，新增 **883** 条有向因果与排除约束边（含 123 条 `-1` 排除边）及 **40 份 Leiden 全局报告**（`219.3:1` 抽象压缩）。
- **支柱二（柔性嵌入、知识-数据一致性、避免一刀切）**：`ConflictAwareGate` 在全部四队列上对高冲突病例自动实施 **-19.0% 至 -29.3%** 的柔性图谱先验衰减（5 种子 $r = -0.9979 \sim -0.9995$）；在冲突加权一致性正则下，高冲突队列 PPMI（`0.496 → 0.323`）与 AIBL（`0.574 → 0.485`）实现显著的知识-数据柔性解耦（而取消门控做“一刀切”硬注入导致 AIBL F1 骤降 `-3.93%`）。
- **支柱三（MRI-Clinic 组合数据分布规律与自适应门控）**：定量揭示四队列维度比跨越 **9.14:1**（AIBL `64D:7D`）至 **0.67:1**（NACC `64D:96D`）、临床缺失率跨越 `0.0%` 至 `18.06%`（NACC）、类别不平衡比高达 `4.97:1`（AIBL），且 PPMI 存在 **2.04×** 纵向患者聚簇；`rel_gate_ab_img` 自动学习到完全适配各队列数据分布的模态权重（PPMI `99.0%` MRI+Clinic，ADNI `53.9%` Clean-Clinic，AIBL/NACC 分别保留 `9.5%`/`10.5%` 纯临床保护通道）。
- **专项审计图与 JSON 存档**：`results/figures/fig8_taskspec_three_pillars.png/.pdf`、`results/figures/taskspec_audit_summary.json`。

## 6. 全量实验图表与原始结果索引

- **8 张 300 DPI 高清论文图表**（PNG + 矢量 PDF）：`results/figures/fig1_efficiency_bubble_chart.*` 至 `fig8_taskspec_three_pillars.*`
- **完整 10,000 次配对统计检验表**：`results/final/final_paired_stats_10k.csv`
- **完整 4 队列 SOTA / 消融 / 效率汇总 CSV**：`results/figures/table_sota_4cohorts.csv`, `table_ablation_4cohorts.csv`, `table_efficiency_bubble.csv`
- **4 例真实患者因果推理链 JSON**：`results/figures/case_studies.json`
- **完整 OpenAI API 调用审计台账（12,316 条记录，总花费 \$10.8784）**：`results/efficiency/llm_audit.jsonl`

## 7. Visio 手工绘制方案图提交清单

请作者依据 `report/visio_specs/VISIO_DIAGRAM_BLUEPRINT.md` 在 Microsoft Visio 中手工绘制两份可编辑 `.vsdx` 架构图（非 Agent/AIGC 生成）：
1. `visio_main_arch.vsdx` $\rightarrow$ 导出矢量 PDF 至 `report/latex/figures/visio_main_arch.pdf`
2. `visio_submodule.vsdx` $\rightarrow$ 导出矢量 PDF 至 `report/latex/figures/visio_submodule.pdf`

导出后重新编译 `report/latex/main.tex`，主论文图 1、图 2 将自动无缝替换为手工绘制的高清 Visio 架构图。
