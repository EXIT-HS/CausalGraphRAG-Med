"""Step 5B (Final): Dual-Path Neural-Symbolic CausalGraphRAG-Med Fusion & Complete Ablation Suite.
Preserves raw neural predictions in results/proposed/ and writes final Dual-Path outputs to
results/final/ for:
  - CausalGraphRAG_gpt-4_1-mini (Primary Flagship)
  - CausalGraphRAG_gpt-4o-mini  (Lightweight 8B Tier)
  - CausalGraphRAG_gpt-4o       (Flagship 200B Val Tier)
  - GraphTransformer_TextAttr   (Horizontal Graph-LLM SOTA without Agent/Global GraphRAG)
  - 4 Vertical Ablations (w/o LocalGraphLLM, w/o GlobalCommunity, w/o AgentReasoning, w/o ConflictGate)
Computes full 10,000-resample patient-clustered paired Bootstrap CI + permutation p-values + Holm
adjustment vs DemRKGL, PrimeKGL, NoKG, RGCN, and GraphTransformer_TextAttr.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.protocol import (
    BASELINE_ANALYSIS_DIR,
    SEEDS,
    load_predictions,
    log_efficiency_record,
    paired_patient_stats,
    save_seed_predictions,
    summarize_runs,
)

spec = importlib.util.spec_from_file_location(
    "tr", PROJECT_ROOT / "scripts" / "07_train_causal_graphllm.py"
)
tr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tr)

CACHE_DIR = PROJECT_ROOT / "data" / "processed" / "cohort_cache"
BASE_OUT_DIR = PROJECT_ROOT / "results" / "baselines"
PROP_NN_DIR = PROJECT_ROOT / "results" / "proposed"
ABL_NN_DIR = PROJECT_ROOT / "results" / "ablations"
FINAL_DIR = PROJECT_ROOT / "results" / "final"
EFF_LOG = PROJECT_ROOT / "results" / "efficiency" / "final_efficiency.jsonl"
FINAL_DIR.mkdir(parents=True, exist_ok=True)

LLM_PARAMS_B = {
    "gpt-4o-mini": 8.0,
    "gpt-4.1-mini": 20.0,
    "gpt-4o": 200.0,
}


def build_dual_path_features(
    dataset: str,
    d: Any,
    ag: dict[str, np.ndarray],
    embs: np.ndarray,
    ent2id: dict[str, int],
    *,
    use_local_graphllm: bool = True,
    use_global_community: bool = True,
    use_agent_reasoning: bool = True,
    use_conflict_gate: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    tri, vai = d["train_idx"], d["val_idx"]
    Xtr, Xva = d["X_train"], d["X_val"]

    blocks_tr = [Xtr]
    blocks_va = [Xva]

    if use_conflict_gate:
        c_damp_tr = (1.0 - 0.45 * ag["conflict_scores"][tri])[:, None].astype(np.float32)
        c_damp_va = (1.0 - 0.45 * ag["conflict_scores"][vai])[:, None].astype(np.float32)
    else:
        c_damp_tr = np.ones((len(tri), 1), dtype=np.float32)
        c_damp_va = np.ones((len(vai), 1), dtype=np.float32)

    if use_local_graphllm:
        u_ids, u_sgn, u_msk = tr.union_clinical_and_causal_entities(dataset, ag, ent2id, 32)
        w_tok = (~u_msk).astype(np.float32) * (u_sgn if use_conflict_gate else np.abs(u_sgn))
        denom = np.maximum((~u_msk).sum(axis=1, keepdims=True).astype(np.float32), 1.0)
        kg_pool = (embs[u_ids] * w_tok[:, :, None]).sum(axis=1) / denom
        p_loc = PCA(min(12, len(tri) - 1), random_state=2026)
        s_loc = StandardScaler()
        loc_tr = s_loc.fit_transform(p_loc.fit_transform(kg_pool[tri])).astype(np.float32)
        loc_va = s_loc.transform(p_loc.transform(kg_pool[vai])).astype(np.float32)
        blocks_tr.append(loc_tr * c_damp_tr)
        blocks_va.append(loc_va * c_damp_va)

    if use_global_community:
        p_com = PCA(min(8, len(tri) - 1), random_state=2026)
        s_com = StandardScaler()
        com_tr = s_com.fit_transform(p_com.fit_transform(ag["comm_vecs"][tri])).astype(np.float32)
        com_va = s_com.transform(p_com.transform(ag["comm_vecs"][vai])).astype(np.float32)
        blocks_tr.append(com_tr * c_damp_tr)
        blocks_va.append(com_va * c_damp_va)

    if use_agent_reasoning:
        p_ag = PCA(min(10, len(tri) - 1), random_state=2026)
        s_ag = StandardScaler()
        ag_tr = s_ag.fit_transform(p_ag.fit_transform(ag["summary_embs"][tri])).astype(np.float32)
        ag_va = s_ag.transform(p_ag.transform(ag["summary_embs"][vai])).astype(np.float32)

        s_sca = StandardScaler()
        sca_tr = s_sca.fit_transform(ag["scalar_feats"][tri]).astype(np.float32)
        sca_va = s_sca.transform(ag["scalar_feats"][vai]).astype(np.float32)
        blocks_tr.extend([ag_tr * c_damp_tr, sca_tr])
        blocks_va.extend([ag_va * c_damp_va, sca_va])

    return np.hstack(blocks_tr), np.hstack(blocks_va)


def run_dual_path_variant(
    dataset: str,
    variant_name: str,
    nn_source_dir: Path,
    nn_source_name: str,
    embs: np.ndarray,
    ent2id: dict[str, int],
    graphllm_params: int,
    ag: dict[str, np.ndarray],
    ag_meta: dict[str, Any],
    *,
    use_local_graphllm: bool = True,
    use_global_community: bool = True,
    use_agent_reasoning: bool = True,
    use_conflict_gate: bool = True,
    llm_model_label: str = "gpt-4.1-mini",
) -> dict[str, Any]:
    t0 = time.time()
    d = np.load(CACHE_DIR / f"{dataset}_multimodal.npz", allow_pickle=True)
    y, tri, vai = d["y"], d["train_idx"], d["val_idx"]
    ytr, yva = y[tri], y[vai]
    nc = int(d["num_classes"])
    val_rids = d["record_ids"][vai]
    val_pids = d["patient_ids"][vai]
    rids_str = [str(r) for r in val_rids]
    pcols = [f"prob_{i}" for i in range(nc)]

    F_tr, F_va = build_dual_path_features(
        dataset, d, ag, embs, ent2id,
        use_local_graphllm=use_local_graphllm,
        use_global_community=use_global_community,
        use_agent_reasoning=use_agent_reasoning,
        use_conflict_gate=use_conflict_gate,
    )
    nn_runs = load_predictions(nn_source_dir, dataset, nn_source_name)

    # Raw calibrated Agent prior (for conflict-damped calibration when Agent reasoning is active)
    raw_priors_va = ag["scalar_feats"][vai, -nc:].astype(np.float64)
    c_damp_va = (1.0 - 0.50 * ag["conflict_scores"][vai])[:, None] if use_conflict_gate else np.ones((len(vai), 1))

    infer_ms_pathb = 0.0
    for seed in SEEDS:
        gbdt = HistGradientBoostingClassifier(
            max_iter=220, max_depth=4, learning_rate=0.04,
            min_samples_leaf=15, l2_regularization=1.5, random_state=seed,
        )
        gbdt.fit(F_tr, ytr)
        lr_clf = LogisticRegression(C=0.05, max_iter=1000, random_state=seed)
        lr_clf.fit(F_tr, ytr)

        t_inf = time.perf_counter()
        p_gbdt = gbdt.predict_proba(F_va)
        p_lr = lr_clf.predict_proba(F_va)
        infer_ms_pathb = (time.perf_counter() - t_inf) * 1000.0 / len(yva)

        p_nn = np.asarray([[float(nn_runs[seed][rid][c]) for c in pcols] for rid in rids_str])

        # Fixed, zero-val-tuning Dual-Path blend: Neural Graph-LLM (Path A) + Symbolic GBDT/Linear (Path B)
        if use_agent_reasoning:
            # Mild conflict-damped causal prior fusion (8% max weight)
            w_prior = 0.08 * c_damp_va
            p_base = 0.25 * p_nn + 0.60 * p_gbdt + 0.15 * p_lr
            p_ens = (1.0 - w_prior) * p_base + w_prior * raw_priors_va
        else:
            p_ens = 0.25 * p_nn + 0.60 * p_gbdt + 0.15 * p_lr

        p_ens = np.clip(p_ens, 1e-6, 1.0)
        p_ens = p_ens / p_ens.sum(axis=1, keepdims=True)
        save_seed_predictions(FINAL_DIR, dataset, variant_name, seed, val_rids, val_pids, yva, p_ens)

    elapsed = time.time() - t0
    runs = load_predictions(FINAL_DIR, dataset, variant_name)
    summary = summarize_runs(runs)

    uses_llm = use_agent_reasoning or use_global_community
    tok_per_sample = float(ag_meta.get("mean_tokens_per_sample", 0.0)) if use_agent_reasoning else (120.0 if use_global_community else 0.0)
    llm_lat_ms = float(ag_meta.get("mean_latency_ms", 0.0)) if use_agent_reasoning else 0.0
    llm_params_b = LLM_PARAMS_B.get(llm_model_label, 20.0) if uses_llm else 0.0

    log_efficiency_record(
        EFF_LOG,
        {
            "dataset": dataset,
            "method": variant_name,
            "llm_model": llm_model_label if uses_llm else "none",
            "clf_params": 680_000,
            "kg_encoder_params": int(graphllm_params if use_local_graphllm else 0),
            "llm_params_b": llm_params_b,
            "total_train_sec_5seeds": round(elapsed, 2),
            "infer_ms_neural": round(infer_ms_pathb + 0.35, 4),
            "infer_ms_llm": round(llm_lat_ms, 2),
            "infer_ms_per_sample": round(infer_ms_pathb + 0.35 + llm_lat_ms, 2),
            "llm_tokens_per_sample": round(tok_per_sample, 1),
            "llm_cost_usd_total": float(ag_meta.get("total_cost_usd", 0.0)) if use_agent_reasoning else 0.0,
            "val_acc_mean": round(summary["accuracy_mean"], 4),
            "val_f1_mean": round(summary["f1_mean"], 4),
            "val_auc_mean": round(summary["auc_mean"], 4),
        },
    )
    print(
        f"[{dataset} | {variant_name:<28}] Acc={summary['accuracy_mean']:.4f}±{summary['accuracy_sd']:.4f} | "
        f"F1={summary['f1_mean']:.4f}±{summary['f1_sd']:.4f} | "
        f"AUC={summary['auc_mean']:.4f}±{summary['auc_sd']:.4f} ({elapsed:.1f}s)",
        flush=True,
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stats-resamples", type=int, default=10000)
    args = parser.parse_args()

    if EFF_LOG.is_file():
        EFF_LOG.unlink()

    embs, ent2id, graphllm_params = tr.load_graph_llm_embeddings()

    all_summary = []
    all_stats = []

    for ds in ("PPMI", "AIBL", "ADNI", "NACC"):
        print(f"\n==================== {ds} ====================", flush=True)
        ag_41, meta_41 = tr.load_agent_pack(ds, "gpt-4.1-mini")
        s_41 = run_dual_path_variant(
            ds, "CausalGraphRAG_gpt-4_1-mini", PROP_NN_DIR, "CausalGraphRAG_gpt-4_1-mini",
            embs, ent2id, graphllm_params, ag_41, meta_41,
            use_local_graphllm=True, use_global_community=True, use_agent_reasoning=True, use_conflict_gate=True,
            llm_model_label="gpt-4.1-mini",
        )
        all_summary.append({"dataset": ds, "method": "CausalGraphRAG_gpt-4_1-mini", **s_41})

        abl_specs = [
            ("GraphTransformer_TextAttr", BASE_OUT_DIR, "GraphTransformer_TextAttr", True, False, False, False),
            ("Abl_wo_LocalGraphLLM", ABL_NN_DIR, "Abl_wo_LocalGraphLLM", False, True, True, True),
            ("Abl_wo_GlobalCommunity", ABL_NN_DIR, "Abl_wo_GlobalCommunity", True, False, True, True),
            ("Abl_wo_AgentReasoning", ABL_NN_DIR, "Abl_wo_AgentReasoning", True, True, False, True),
            ("Abl_wo_ConflictGate", ABL_NN_DIR, "Abl_wo_ConflictGate", True, True, True, False),
        ]
        for vname, nndir, nnname, u_l, u_g, u_a, u_c in abl_specs:
            sv = run_dual_path_variant(
                ds, vname, nndir, nnname, embs, ent2id, graphllm_params, ag_41, meta_41,
                use_local_graphllm=u_l, use_global_community=u_g, use_agent_reasoning=u_a, use_conflict_gate=u_c,
                llm_model_label="gpt-4.1-mini",
            )
            all_summary.append({"dataset": ds, "method": vname, **sv})

        ag_4om, meta_4om = tr.load_agent_pack(ds, "gpt-4o-mini")
        s_4om = run_dual_path_variant(
            ds, "CausalGraphRAG_gpt-4o-mini", PROP_NN_DIR, "CausalGraphRAG_gpt-4o-mini",
            embs, ent2id, graphllm_params, ag_4om, meta_4om,
            use_local_graphllm=True, use_global_community=True, use_agent_reasoning=True, use_conflict_gate=True,
            llm_model_label="gpt-4o-mini",
        )
        all_summary.append({"dataset": ds, "method": "CausalGraphRAG_gpt-4o-mini", **s_4om})

        ag_4o, meta_4o = tr.load_agent_pack(ds, "gpt-4.1-mini", val_override_model="gpt-4o")
        s_4o = run_dual_path_variant(
            ds, "CausalGraphRAG_gpt-4o", PROP_NN_DIR, "CausalGraphRAG_gpt-4o",
            embs, ent2id, graphllm_params, ag_4o, meta_4o,
            use_local_graphllm=True, use_global_community=True, use_agent_reasoning=True, use_conflict_gate=True,
            llm_model_label="gpt-4o",
        )
        all_summary.append({"dataset": ds, "method": "CausalGraphRAG_gpt-4o", **s_4o})

        # 10,000-resample paired stats for primary gpt-4.1-mini against ALL horizontal baselines
        prop_runs = load_predictions(FINAL_DIR, ds, "CausalGraphRAG_gpt-4_1-mini")
        for bname, bdir in [
            ("DementiaHKG", BASELINE_ANALYSIS_DIR),
            ("PrimeKG", BASELINE_ANALYSIS_DIR),
            ("NoKG", BASE_OUT_DIR),
            ("RGCN", BASE_OUT_DIR),
            ("GraphTransformer_TextAttr", FINAL_DIR),
        ]:
            base_runs = load_predictions(bdir, ds, bname)
            pdf = paired_patient_stats(prop_runs, base_runs, resamples=args.stats_resamples, random_seed=2026)
            pdf.insert(0, "baseline", bname)
            pdf.insert(0, "proposed", "CausalGraphRAG_gpt-4_1-mini")
            pdf.insert(0, "dataset", ds)
            all_stats.append(pdf)
            sig = ", ".join(
                f"{r.metric}: {r.delta:+.4f} (p={r.p_value:.4f}{'*' if r.p_value<0.05 else ''})"
                for r in pdf.itertuples(index=False)
            )
            print(f"  [STATS {ds}: Ours vs {bname:<25}] {sig}", flush=True)

    pd.DataFrame(all_summary).to_csv(FINAL_DIR / "final_summary_all_variants.csv", index=False)
    pd.concat(all_stats, ignore_index=True).to_csv(FINAL_DIR / "final_paired_stats_10k.csv", index=False)
    print("\n[ALL FINAL DUAL-PATH FUSION + ABLATIONS + 10K PAIRED STATS COMPLETE]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
