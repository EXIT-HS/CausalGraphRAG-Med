# Data Access & Ethical Governance Guide

## 1. Public Artifacts Included Directly in This Repository

To enable immediate inspection and reproducibility without distributing restricted patient data, this repository directly includes all **open-access knowledge graph, literature, and aggregate result artifacts**:

- `data/external/pubmed/europepmc_causal_corpus.jsonl`: 237 high-citation open-access EuropePMC abstracts (1986–2024, median citations = 303).
- `data/processed/causal_kg/pubmed_causal_triples.jsonl`: 986 structured causal triples with direction signs and PMID provenance.
- `data/processed/graphrag_index/causal_medkg_edges.csv`: Complete **CausalMedKG** unified signed graph (`8,774` nodes, `58,387` directed edges).
- `data/processed/graphrag_index/community_reports.json`: All **40 Leiden L0/L1 global mechanism summaries**.
- `results/figures/` & `results/final/`: All 8 publication figures, 4-cohort SOTA/ablation/efficiency tables, 10,000-resample paired statistical test CSV, and anonymized case-study reasoning chains.
- `results/efficiency/llm_audit.jsonl`: Complete 12,316-call API token & cost ledger (`$10.8784 USD` total, zero patient PII).

## 2. Restricted Multimodal Clinical Cohorts (Not Redistributed)

Raw 3D structural MRI volumes (`.nii`, ~153 GB) and patient-level clinical spreadsheets belong to their respective biomedical consortia and **cannot be redistributed** under data use agreements (DUAs). Researchers wishing to reproduce end-to-end training from raw cohorts should apply directly through the official portals:

1. **NACC** (National Alzheimer's Coordinating Center): https://naccdata.org/
2. **ADNI** (Alzheimer's Disease Neuroimaging Initiative): https://adni.loni.usc.edu/
3. **AIBL** (Australian Imaging, Biomarker & Lifestyle Study): https://aibl.org.au/
4. **PPMI** (Parkinson's Progression Markers Initiative): https://www.ppmi-info.org/
5. **PrimeKG & DemRKG-model Baselines**:
   - PrimeKG: https://github.com/mims-harvard/PrimeKG
   - DemRKG-model (`PrimeKGL` / `DemRKGL`): https://github.com/GoqiTea018/DemRKG-model

After obtaining authorized access, configure your local paths in `.env` (see `.env.example`) or `configs/project_config.yaml`, then run `python scripts/00_verify_env.py`.
