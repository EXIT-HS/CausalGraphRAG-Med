"""Extract real representative patient causal reasoning chains & conflict-resolution case studies
from the cached LangGraph Causal Agent reports (Val splits) for the IEEE paper & appendix.
"""
from __future__ import annotations


import os
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
AGENT_DIR = PROJECT_ROOT / "data" / "processed" / "agent_cache"
CACHE_DIR = PROJECT_ROOT / "data" / "processed" / "cohort_cache"
FINAL_DIR = PROJECT_ROOT / "results" / "final"
BASE_ANALYSIS = Path(os.environ.get("CLINICALKG_BASELINE_ANALYSIS", "./data/external/DemRKG-model/clinicalKG/analysis"))
OUT_JSON = PROJECT_ROOT / "results" / "figures" / "case_studies.json"


def load_reports(dataset: str, model: str = "gpt-4_1-mini") -> dict[str, dict]:
    p = AGENT_DIR / f"{dataset}_{model}_agent_reports.jsonl"
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out[rec["record_id"]] = rec
    return out


def pick_cases() -> list[dict]:
    cases = []

    # 1. NACC AD patient with vascular+metabolic+neuroimmune multi-hop causal chain
    nacc_rep = load_reports("NACC")
    nacc_ours = pd.read_csv(FINAL_DIR / "NACC_seeds_11-23-37-51-67_CausalGraphRAG_gpt-4_1-mini_seed_11.csv").set_index("record_id")
    nacc_dem = pd.read_csv(BASE_ANALYSIS / "NACC_seeds_11-23-37-51-67_DementiaHKG_seed_11.csv").set_index("record_id")

    best_nacc_ad = None
    best_nacc_nc_conflict = None
    for rid, row in nacc_ours.iterrows():
        r = nacc_rep.get(rid)
        if not r:
            continue
        ax = r["axis_scores"]
        if int(row["y_true"]) == 2 and int(row["y_pred"]) == 2:
            score = ax["vascular_bp_risk"] + ax["metabolic_glucose_risk"] + ax["lipid_apoe_risk"] + ax["neuroimmune_inflammation_risk"]
            if best_nacc_ad is None or score > best_nacc_ad[0]:
                best_nacc_ad = (score, rid, r, row, nacc_dem.loc[rid])
        if int(row["y_true"]) == 0 and int(row["y_pred"]) == 0 and r["conflict_score"] >= 0.3:
            c_sc = r["conflict_score"] + ax["vascular_bp_risk"] + ax["exclusionary_protective_strength"]
            if best_nacc_nc_conflict is None or c_sc > best_nacc_nc_conflict[0]:
                best_nacc_nc_conflict = (c_sc, rid, r, row, nacc_dem.loc[rid])

    for title, item in [
        ("Case 1 (NACC-AD): Vascular-Metabolic-Neuroimmune Multi-Hop Cascade", best_nacc_ad),
        ("Case 2 (NACC-NC): High-Conflict Isolated Vascular Risk with Exclusionary Protection", best_nacc_nc_conflict),
    ]:
        if item:
            _, rid, r, o_row, d_row = item
            cases.append({
                "title": title,
                "dataset": "NACC",
                "record_id": rid,
                "y_true": int(o_row["y_true"]),
                "ours_pred": int(o_row["y_pred"]),
                "demrkg_pred": int(d_row["y_pred"]),
                "conflict_score": r["conflict_score"],
                "reflected": r["reflected"],
                "axis_scores": r["axis_scores"],
                "pos_paths": [" -> ".join(p["nodes"]) for p in r.get("pos_paths", [])[:3]],
                "excl_paths": [" -> ".join(p["nodes"]) for p in r.get("excl_paths", [])[:2]],
                "causal_chain_summary": r["causal_chain_summary"],
            })

    # 3. PPMI SWEDD case corrected by CausalGraphRAG-Med where DemRKGL failed!
    ppmi_rep = load_reports("PPMI")
    ppmi_ours = pd.read_csv(FINAL_DIR / "PPMI_seeds_11-23-37-51-67_CausalGraphRAG_gpt-4_1-mini_seed_11.csv").set_index("record_id")
    ppmi_dem = pd.read_csv(BASE_ANALYSIS / "PPMI_seeds_11-23-37-51-67_DementiaHKG_seed_11.csv").set_index("record_id")
    best_swedd = None
    for rid, row in ppmi_ours.iterrows():
        r = ppmi_rep.get(rid)
        if not r:
            continue
        if int(row["y_true"]) == 2 and int(row["y_pred"]) == 2 and int(ppmi_dem.loc[rid]["y_pred"]) != 2:
            sc = r["conflict_score"] + r["axis_scores"]["exclusionary_protective_strength"]
            if best_swedd is None or sc > best_swedd[0]:
                best_swedd = (sc, rid, r, row, ppmi_dem.loc[rid])
    if best_swedd:
        _, rid, r, o_row, d_row = best_swedd
        cases.append({
            "title": "Case 3 (PPMI-SWEDD): Exclusionary Conflict Resolution (Corrected from DemRKGL Misclassification)",
            "dataset": "PPMI",
            "record_id": rid,
            "y_true": int(o_row["y_true"]),
            "ours_pred": int(o_row["y_pred"]),
            "demrkg_pred": int(d_row["y_pred"]),
            "conflict_score": r["conflict_score"],
            "reflected": r["reflected"],
            "axis_scores": r["axis_scores"],
            "pos_paths": [" -> ".join(p["nodes"]) for p in r.get("pos_paths", [])[:3]],
            "excl_paths": [" -> ".join(p["nodes"]) for p in r.get("excl_paths", [])[:2]],
            "causal_chain_summary": r["causal_chain_summary"],
        })

    # 4. AIBL MCI case corrected by CausalGraphRAG-Med where DemRKGL failed!
    aibl_rep = load_reports("AIBL")
    aibl_ours = pd.read_csv(FINAL_DIR / "AIBL_seeds_11-23-37-51-67_CausalGraphRAG_gpt-4_1-mini_seed_11.csv").set_index("record_id")
    aibl_dem = pd.read_csv(BASE_ANALYSIS / "AIBL_seeds_11-23-37-51-67_DementiaHKG_seed_11.csv").set_index("record_id")
    best_aibl = None
    for rid, row in aibl_ours.iterrows():
        r = aibl_rep.get(rid)
        if not r:
            continue
        if int(row["y_true"]) == 1 and int(row["y_pred"]) == 1 and int(aibl_dem.loc[rid]["y_pred"]) != 1:
            best_aibl = (1.0, rid, r, row, aibl_dem.loc[rid])
            break
    if best_aibl:
        _, rid, r, o_row, d_row = best_aibl
        cases.append({
            "title": "Case 4 (AIBL-MCI): Feature-Sparse Cohort Disambiguation via GraphRAG Reasoning",
            "dataset": "AIBL",
            "record_id": rid,
            "y_true": int(o_row["y_true"]),
            "ours_pred": int(o_row["y_pred"]),
            "demrkg_pred": int(d_row["y_pred"]),
            "conflict_score": r["conflict_score"],
            "reflected": r["reflected"],
            "axis_scores": r["axis_scores"],
            "pos_paths": [" -> ".join(p["nodes"]) for p in r.get("pos_paths", [])[:3]],
            "excl_paths": [" -> ".join(p["nodes"]) for p in r.get("excl_paths", [])[:2]],
            "causal_chain_summary": r["causal_chain_summary"],
        })

    OUT_JSON.write_text(json.dumps(cases, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(cases, indent=2, ensure_ascii=False))
    return cases


if __name__ == "__main__":
    pick_cases()
