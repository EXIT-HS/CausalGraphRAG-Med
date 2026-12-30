"""Automated integrity & zero-leakage tests for CausalGraphRAG-Med."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.models.causal_graphllm_net import CausalGraphRAGFusionNet

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = PROJECT_ROOT / "data" / "processed" / "cohort_cache"
INDEX_DIR = PROJECT_ROOT / "data" / "processed" / "graphrag_index"

FORBIDDEN_LABEL_COLS = {"NC", "MCI", "DE", "COG", "AD", "PD", "FTD", "VD", "DLB", "PDD", "ADD", "OTHER", "Group"}


def test_zero_label_leakage_in_clinical_records():
    for ds in ("PPMI", "AIBL", "ADNI", "NACC"):
        p = CACHE_DIR / f"{ds}_clinical_records.json"
        assert p.is_file(), f"Missing cached clinical records for {ds}"
        recs = json.loads(p.read_text(encoding="utf-8"))
        assert len(recs) > 0
        sample = recs[0]
        all_keys = set(sample["ehr"].keys()) | set(sample["bio"].keys())
        leaked = all_keys & FORBIDDEN_LABEL_COLS
        assert not leaked, f"Label columns leaked into {ds} agent input: {leaked}"


def test_causal_graphrag_index_integrity():
    summary = json.loads((INDEX_DIR / "graphrag_index_summary.json").read_text(encoding="utf-8"))
    assert summary["total_nodes"] >= 8000
    assert summary["total_edges"] >= 58000
    assert summary["edges_by_origin"]["EuropePMC_Causal"] >= 500
    assert summary["edges_by_origin"]["Curated_Causal_Constraint"] >= 10
    embs = np.load(INDEX_DIR / "entity_text_embeddings.npy")
    assert embs.shape == (summary["total_nodes"], 1536)


def test_fusion_net_forward_and_ablations():
    B, L = 8, 16
    x = torch.randn(B, 14 + 64 + 39)
    kg_seq = torch.randn(B, L, 128)
    kg_signs = torch.ones(B, L)
    kg_mask = torch.zeros(B, L, dtype=torch.bool)
    comm_vec = torch.randn(B, 16)
    agent_emb = torch.randn(B, 16)
    agent_scalar = torch.rand(B, 13)
    raw_priors = torch.softmax(torch.randn(B, 3), dim=-1)
    conflict_meta = torch.rand(B, 2)

    for cfg in [
        dict(use_local_graphllm=True, use_global_community=True, use_agent_reasoning=True, use_conflict_gate=True),
        dict(use_local_graphllm=False, use_global_community=True, use_agent_reasoning=True, use_conflict_gate=True),
        dict(use_local_graphllm=True, use_global_community=False, use_agent_reasoning=True, use_conflict_gate=True),
        dict(use_local_graphllm=True, use_global_community=True, use_agent_reasoning=False, use_conflict_gate=True),
        dict(use_local_graphllm=True, use_global_community=True, use_agent_reasoning=True, use_conflict_gate=False),
    ]:
        net = CausalGraphRAGFusionNet(14, 64, 39, num_classes=3, llm_emb_dim=16, **cfg)
        logits, aux = net(x, kg_seq, kg_signs, kg_mask, comm_vec, agent_emb, agent_scalar, raw_priors, conflict_meta, return_aux=True)
        assert logits.shape == (B, 3)
        assert torch.isfinite(logits).all()


if __name__ == "__main__":
    test_zero_label_leakage_in_clinical_records()
    test_causal_graphrag_index_integrity()
    test_fusion_net_forward_and_ablations()
    print("[ALL 3 INTEGRITY TESTS PASSED]")
