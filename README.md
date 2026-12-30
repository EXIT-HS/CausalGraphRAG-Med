# CausalGraphRAG-Med: Causal GraphRAG, LangGraph Agent, and Text-Attributed Graph-LLM for Multimodal Neurodegenerative Disease Diagnosis

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.7 + CUDA](https://img.shields.io/badge/PyTorch-2.7%2BCUDA-orange.svg)](https://pytorch.org/)
[![PyG 2.8](https://img.shields.io/badge/PyG-2.8-green.svg)](https://pytorch-geometric.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **CausalGraphRAG-Med** re-architects **PrimeKG** and **DemRKG-model** (`PrimeKGL` / `DemRKGL`) by replacing shallow static relational embeddings (DistMult / R-GCN) with **CausalMedKG + Leiden Local-to-Global GraphRAG + LangGraph 4-Node Reflective Causal Agent + Text-Attributed Graph-LLM (`TransformerConv`) + Conflict-Aware Dual-Path Fusion** to model multi-hop causal cascades linking **blood pressure, blood glucose, blood lipids, neuroimmunity, and neuroinflammation** across Alzheimer's (AD/MCI/NC) and Parkinson's (PD/Prodromal/SWEDD/Control) cohorts.

<p align="center">
  <img src="results/figures/fig2_sota_comparison.png" width="96%" alt="4-Cohort Horizontal SOTA Comparison"/>
</p>

---

## Key Highlights

- **CausalMedKG (`8,774` nodes, `58,387` signed directed edges) & 3-Level Compression**:
  - Prunes **93.2%** of nodes and **99.3%** of irrelevant edges vs. full PrimeKG (`8.10M` edges), deduplicates **43.7%** cross-cohort overlap, and compresses KG encoder parameters by **96.4%** (`16.55M -> 0.60M`) while lifting entity medical text semantic coverage from `0%` to **`100%`**.
  - Integrates `870` deduplicated directed causal edges extracted via strict JSON Schema from `237` high-citation EuropePMC papers (median citations = `303`, `0` parsing errors, PMID-grounded) + `13` expert exclusionary constraints (`123` total `-1` inhibitory edges).
- **Local-to-Global Leiden GraphRAG**:
  - Two-level Leiden hierarchy (`L0=167`, $Q=0.3806$; `L1=171`, $Q=0.4837$) synthesized into `40` global mechanism reports (`219.3:1` abstraction ratio), rescuing sparse 7-feature clinical cohorts (removing Global GraphRAG drops AIBL Macro-F1 by **`-4.70%`**).
- **Zero-Leakage LangGraph 4-Node Reflective Causal Agent**:
  - Outputs a "5-risk-up / 1-exclusion-down" 6-axis mechanistic profile + data-knowledge conflict score $c_i$ + auditable causal reasoning chain across all **5,465 patients** (`PPMI`, `AIBL`, `ADNI`, `NACC`).
  - Selective on-demand self-reflection triggers only on **`0.2%–7.8%`** high-conflict cases ($c_i \ge 0.65$), skipping redundant calls for >92% consistent patients and keeping total API expenditure to **`$10.88 USD`** (`12,316` calls, `16.28M` tokens).
- **Text-Attributed Graph-LLM & Conflict-Aware Soft Fusion**:
  - 2-layer polarity-aware `TransformerConv` (`0.60M` KG params, trained in `7.6s` on a single 8GB RTX 4060 Laptop GPU) reaches **`0.9392` 4-cohort mean Macro-AUC** at **`0.45 ms/patient`** and **0 LLM tokens**.
  - Conflict-aware gate acts as a deterministic safety valve ($r = -0.998 \sim -0.999$ with $c_i$, attenuating high-conflict KG injection by `-19.0%` to `-29.3%`), paired with patient-level MRI–Clinic modality reliability routing.
- **10,000-Resample Patient-Clustered Statistical Rigor (5 Fixed Seeds `11, 23, 37, 51, 67`)**:
  - **4-Cohort Mean Macro-F1**: **`0.7721`** vs. DemRKGL `0.6762` (**`+9.60%`**) and PrimeKGL `0.6751` (**`+9.71%`**).
  - **PPMI (5/5 metrics statistically significant after Holm correction)**: Macro-F1 **`+25.70%`** ($p=0.0004$, $p_{\text{Holm}}=0.0020$), Macro-AUC **`+7.32%`** ($p=0.0240$) vs. DemRKGL.
  - **AIBL**: Macro-AUC **`+7.55%`** ($p=0.0152$) and Macro-F1 **`+9.17%`** vs. DemRKGL.
  - **NACC**: Macro-AUC **`+1.28%`** ($p=0.0214$) vs. No-KG; Macro-F1 **`+3.06%`** ($p=0.0188$) vs. R-GCN.

---

## Efficiency–Performance Pareto Frontier

<p align="center">
  <img src="results/figures/fig1_efficiency_bubble_chart.png" width="96%" alt="Efficiency-Performance Pareto Bubble Chart"/>
</p>

---

## 4-Cohort Benchmark Summary (5-Seed Mean ± SD)

| Cohort | Method | Accuracy | Macro-F1 | Macro-AUC | Tokens / Sample | Latency (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **PPMI** (N=404, 4-cls) | No-KG | 0.6492 ± 0.0201 | 0.5265 ± 0.0287 | 0.8417 ± 0.0442 | 0 | 0.06 |
| | PrimeKGL / DemRKGL | 0.6031 / 0.6062 | 0.4788 / 0.4890 | 0.8414 / 0.8475 | 0 | 0.35 / 0.25 |
| | R-GCN + DemRKG | 0.6708 ± 0.0206 | 0.5609 ± 0.0436 | 0.8487 ± 0.0319 | 0 | 0.22 |
| | **Graph-LLM Only (Ours)** | 0.7354 ± 0.0069 | 0.6926 ± 0.0087 | 0.9277 ± 0.0019 | 0 | 0.45 |
| | **CausalGraphRAG-Med (GPT-4.1-mini)** | **0.7692 ± 0.0154** | **0.7460 ± 0.0191** | 0.9207 ± 0.0047 | 1,215 | 4,012 |
| **AIBL** (N=516, 3-cls) | No-KG | 0.8361 ± 0.0183 | 0.7186 ± 0.0335 | 0.9401 ± 0.0080 | 0 | 0.05 |
| | PrimeKGL / DemRKGL | 0.8145 / 0.8096 | 0.6698 / 0.6591 | 0.8651 / 0.8654 | 0 | 0.35 / 0.25 |
| | R-GCN + DemRKG | 0.8386 ± 0.0108 | 0.7258 ± 0.0251 | 0.9375 ± 0.0063 | 0 | 0.17 |
| | **CausalGraphRAG-Med (GPT-4.1-mini)** | **0.8482 ± 0.0066** | **0.7508 ± 0.0105** | **0.9409 ± 0.0032** | 1,104 | 3,820 |
| **ADNI** (N=837, 3-cls) | No-KG | 0.8134 ± 0.0149 | 0.7986 ± 0.0140 | 0.9405 ± 0.0055 | 0 | 0.05 |
| | PrimeKGL / DemRKGL | 0.8209 / 0.8269 | 0.8066 / 0.8126 | 0.9453 / 0.9469 | 0 | 0.35 / 0.25 |
| | R-GCN + DemRKG | 0.8269 ± 0.0226 | 0.8131 ± 0.0219 | 0.9410 ± 0.0059 | 0 | 0.12 |
| | **Graph-LLM Only (Ours)** | **0.8716 ± 0.0062** | **0.8608 ± 0.0064** | 0.9595 ± 0.0007 | 0 | 0.45 |
| | **CausalGraphRAG-Med (GPT-4.1-mini)** | 0.8448 ± 0.0097 | 0.8356 ± 0.0097 | 0.9580 ± 0.0011 | 1,264 | 4,150 |
| | Ours (GPT-4o Val Tier) | 0.8642 ± 0.0062 | 0.8563 ± 0.0056 | **0.9604 ± 0.0018** | 1,182 | 3,020 |
| **NACC** (N=3,708, 3-cls) | No-KG | 0.7953 ± 0.0157 | 0.7374 ± 0.0264 | 0.9119 ± 0.0074 | 0 | 0.04 |
| | PrimeKGL / DemRKGL | 0.8051 / 0.8044 | 0.7451 / 0.7439 | 0.9269 / 0.9273 | 0 | 0.35 / 0.25 |
| | R-GCN + DemRKG | 0.7886 ± 0.0138 | 0.7255 ± 0.0235 | 0.9152 ± 0.0049 | 0 | 0.05 |
| | **Graph-LLM Only (Ours)** | **0.8081 ± 0.0027** | 0.7538 ± 0.0041 | **0.9343 ± 0.0010** | 0 | 0.45 |
| | **CausalGraphRAG-Med (GPT-4.1-mini)** | 0.8054 ± 0.0037 | **0.7561 ± 0.0054** | 0.9246 ± 0.0005 | 1,187 | 3,932 |
| **4-Cohort Mean** | PrimeKGL / DemRKGL | 0.7609 / 0.7618 | 0.6751 / 0.6762 | 0.8947 / 0.8968 | 0 | 0.35 / 0.25 |
| | No-KG / R-GCN | 0.7735 / 0.7812 | 0.6953 / 0.7063 | 0.9086 / 0.9106 | 0 | 0.05 / 0.14 |
| | **Graph-LLM Only (Ours)** | 0.8068 | 0.7486 | **0.9392** | **0** | **0.45** |
| | **CausalGraphRAG-Med (GPT-4.1-mini)** | **0.8169** | **0.7721** | 0.9361 | 1,192 | 3,979 |

---

## Repository Structure

```text
CausalGraphRAG-Med/
├── configs/
│   └── project_config.yaml               # Portable paths, seeds, model tiers & budget guardrails
├── scripts/                              # 12 core reproducible research pipeline scripts
│   ├── 00_verify_env.py                  # Verify CUDA GPU, data paths & OpenAI connectivity
│   ├── 01_fetch_corpora.py               # Fetch 237 high-citation EuropePMC abstracts
│   ├── 02_cache_multimodal_features.py   # Zero-copy 3D-MRI/EHR/Bio alignment & leakage-free records
│   ├── 03_extract_pubmed_causal_kg.py    # JSON-Schema LLM causal triple extraction (986 triples)
│   ├── 04_build_causal_graphrag_index.py # CausalMedKG + Leiden L0/L1 + 40 Global Reports
│   ├── 05_run_baselines_nokg_rgcn.py     # 5-seed No-KG & R-GCN horizontal baselines
│   ├── 06_run_graph_agent.py             # LangGraph 4-Node Reflective Agent execution & cache
│   ├── 07_train_causal_graphllm.py       # Text-Attributed Graph-LLM + Neural Path A + Gate Audit
│   ├── 07b_dual_path_fusion.py           # Dual-Path Fusion + 4 Ablations + 10k Paired Stats
│   ├── 08_generate_figures_and_tables.py # 7 publication figures (300 DPI PNG + vector PDF)
│   ├── 09_export_case_studies.py         # Export verified clinical causal reasoning chains
│   └── 10_audit_taskspec_highlights.py   # 3-pillar quantitative audit (fig8 & JSON summary)
├── src/                                  # 9 modular Python core components
│   ├── agent/causal_graph_agent.py       # LangGraph state machine & reflective causal reasoner
│   ├── eval/protocol.py                  # 10,000-resample patient-clustered Bootstrap/Permutation/Holm
│   ├── models/causal_graphllm_net.py     # PyG TransformerConv, ConflictAwareGate & Modality Router
│   └── utils/llm_client.py               # Budget-guarded OpenAI client with JSONL cost logging
├── tests/
│   └── test_pipeline_integrity.py        # Automated zero-leakage, KG index & ablation tests
├── data/                                 # Public CausalMedKG & EuropePMC artifacts (ZERO patient PHI)
│   ├── external/pubmed/                  # 237 open-access EuropePMC abstracts
│   └── processed/
│       ├── causal_kg/                    # 986 extracted causal triples with PMID provenance
│       └── graphrag_index/               # CausalMedKG (58,387 edges) & 40 Leiden community reports
├── results/
│   ├── figures/                          # All 8 publication figures (fig1–fig8), summary CSVs & cases
│   ├── final/                            # Aggregate 5-seed SOTA/ablation & 10k paired stats CSVs
│   └── efficiency/                       # Full 12,316-call API token/cost & latency audit logs
├── report/
│   ├── latex/                            # IEEE 2-column LaTeX source (main.tex, cross-engine ctex)
│   ├── appendix/                         # Full experimental record (Markdown + LaTeX source)
│   └── visio_specs/                      # Hand-drawn Visio architecture blueprint
├── DATA_ACCESS.md                        # Official DUA data access & ethical governance guide
├── .env.example                          # Safe environment template (NEVER commit .env!)
├── .gitignore
├── requirements.txt
├── LICENSE                               # MIT License
└── README.md
```

---

## Quickstart & Reproduction

### 1. Install Dependencies

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure Credentials & Data Paths Safely

```bash
cp .env.example .env
# Fill in OPENAI_API_KEY and local dataset paths (see DATA_ACCESS.md)
python scripts/00_verify_env.py
```

### 3. Run the End-to-End Pipeline

```bash
python scripts/01_fetch_corpora.py
python scripts/02_cache_multimodal_features.py
python scripts/03_extract_pubmed_causal_kg.py
python scripts/04_build_causal_graphrag_index.py
python scripts/05_run_baselines_nokg_rgcn.py
python scripts/06_run_graph_agent.py --model gpt-4.1-mini --datasets PPMI AIBL ADNI NACC
python scripts/07_train_causal_graphllm.py
python scripts/07b_dual_path_fusion.py
PYTHONPATH=. python tests/test_pipeline_integrity.py
python scripts/08_generate_figures_and_tables.py
python scripts/09_export_case_studies.py
python scripts/10_audit_taskspec_highlights.py
```

### 4. Compile the IEEE LaTeX Report (`<= 10 pages`)

```bash
cd report/latex
xelatex main.tex && bibtex main && xelatex main.tex && xelatex main.tex
```

---

## Citation & License

Released under the [MIT License](LICENSE). See [DATA_ACCESS.md](DATA_ACCESS.md) for clinical dataset governance.

```bibtex
@misc{causalgraphragmed2026,
  title  = {CausalGraphRAG-Med: Causal GraphRAG, LangGraph Agent, and Text-Attributed Graph-LLM for Multimodal Neurodegenerative Disease Diagnosis},
  author = {CausalGraphRAG-Med Authors},
  year   = {2026},
  url    = {https://github.com/EXIT-HS/CausalGraphRAG-Med}
}
```
