"""Step 5 (v3 Dual-Stream Residual CausalGraphRAG-Med):
Unions clinical phenotype entities (DemRKG) + multi-hop vascular-metabolic-neuroimmune causal
entities + exclusionary (-1) constraints into Local Text-Attributed Graph-LLM sequence,
combines with Global Leiden GraphRAG Community Memory and LangGraph Causal Agent Reasoning
via Conflict-Aware Gating, and evaluates across 5 seeds with fast 10,000-resample paired stats.
"""
from __future__ import annotations


import os
import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.protocol import (
    BASELINE_ANALYSIS_DIR,
    SEEDS,
    compute_metrics,
    load_predictions,
    log_efficiency_record,
    paired_patient_stats,
    save_seed_predictions,
    seed_everything,
    summarize_runs,
)
from src.models.causal_graphllm_net import CausalGraphRAGFusionNet

CACHE_DIR = PROJECT_ROOT / "data" / "processed" / "cohort_cache"
INDEX_DIR = PROJECT_ROOT / "data" / "processed" / "graphrag_index"
AGENT_DIR = PROJECT_ROOT / "data" / "processed" / "agent_cache"
AD_KG_ROOT = Path(os.environ.get("AD_KG_ROOT", "./data/external/DemRKGL_KG"))
BASE_OUT_DIR = PROJECT_ROOT / "results" / "baselines"
PROP_OUT_DIR = PROJECT_ROOT / "results" / "proposed"
ABL_OUT_DIR = PROJECT_ROOT / "results" / "ablations"
EFF_LOG = PROJECT_ROOT / "results" / "efficiency" / "model_efficiency.jsonl"

PROP_OUT_DIR.mkdir(parents=True, exist_ok=True)
ABL_OUT_DIR.mkdir(parents=True, exist_ok=True)

LLM_PARAMS_B = {
    "gpt-4o-mini": 8.0,
    "gpt-4.1-mini": 20.0,
    "gpt-4o": 200.0,
}


def load_graph_llm_embeddings() -> tuple[np.ndarray, dict[str, int], int]:
    out_emb = INDEX_DIR / "causal_graphllm_node_embeddings.npy"
    out_meta = INDEX_DIR / "causal_graphllm_encoder_meta.json"
    entity2id = json.loads((INDEX_DIR / "entity2id.json").read_text(encoding="utf-8"))
    meta = json.loads(out_meta.read_text(encoding="utf-8"))
    return np.load(out_emb), entity2id, int(meta["params"])


def union_clinical_and_causal_entities(
    dataset: str,
    agent_pack: dict[str, np.ndarray],
    entity2id: dict[str, int],
    max_seq_len: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Union each patient's Causal Agent multi-hop & exclusionary entities with their
    original clinical phenotype entities (from DemRKG mapping) so zero clinical entity
    coverage is ever lost while gaining causal bridges and exclusionary polarity (-1).
    """
    records = json.loads((CACHE_DIR / f"{dataset}_clinical_records.json").read_text(encoding="utf-8"))
    dem_ent_file = AD_KG_ROOT / dataset / f"{dataset}-DementiaHKG-Entities.json"
    dem_map = json.loads(dem_ent_file.read_text(encoding="utf-8")) if dem_ent_file.is_file() else {}

    ag_ids = agent_pack["ent_ids"]
    ag_signs = agent_pack["ent_signs"]
    ag_masks = agent_pack["pad_masks"]
    N = len(records)

    out_ids = np.zeros((N, max_seq_len), dtype=np.int64)
    out_signs = np.zeros((N, max_seq_len), dtype=np.float32)
    out_masks = np.ones((N, max_seq_len), dtype=bool)

    for i, rec in enumerate(records):
        seen: set[int] = set()
        ids_i: list[int] = []
        signs_i: list[float] = []

        # 1. Agent causal & exclusionary entities first (preserving -1 polarity)
        for j in range(ag_ids.shape[1]):
            if not ag_masks[i, j]:
                eid = int(ag_ids[i, j])
                sgn = float(ag_signs[i, j])
                if eid not in seen and (eid > 0 or sgn != 0.0):
                    seen.add(eid)
                    ids_i.append(eid)
                    signs_i.append(sgn if sgn != 0.0 else 1.0)

        # 2. Union with clinical phenotype entities mapped to unified CausalMedKG
        fn = str(rec["filename"]).strip()
        for cname in dem_map.get(fn, {}).get("input_nodes", []):
            if cname != "[PAD]" and cname in entity2id:
                eid = entity2id[cname]
                if eid not in seen:
                    seen.add(eid)
                    ids_i.append(eid)
                    signs_i.append(1.0)
                    if len(ids_i) >= max_seq_len:
                        break

        L = min(len(ids_i), max_seq_len)
        if L > 0:
            out_ids[i, :L] = ids_i[:L]
            out_signs[i, :L] = signs_i[:L]
            out_masks[i, :L] = False
        else:
            out_masks[i, 0] = False

    return out_ids, out_signs, out_masks


def load_agent_pack(dataset: str, llm_model: str, val_override_model: str | None = None) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    tag = f"{dataset}_{llm_model.replace('.', '_')}"
    npz = np.load(AGENT_DIR / f"{tag}_agent_features.npz")
    meta = json.loads((AGENT_DIR / f"{tag}_agent_summary.json").read_text(encoding="utf-8"))
    pack = {k: npz[k].copy() for k in npz.files}

    if val_override_model:
        vtag = f"{dataset}_{val_override_model.replace('.', '_')}_valonly"
        vnpz = np.load(AGENT_DIR / f"{vtag}_agent_features.npz")
        vmeta = json.loads((AGENT_DIR / f"{vtag}_agent_summary.json").read_text(encoding="utf-8"))
        v_idx = vnpz["indices"]
        for k in ("scalar_feats", "conflict_scores", "ent_ids", "ent_signs", "pad_masks", "comm_vecs", "summary_embs", "reflected_flags"):
            pack[k][v_idx] = vnpz[k]
        meta = dict(vmeta)
        meta["base_train_model"] = llm_model
        meta["eval_model"] = val_override_model
    return pack, meta


def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.95) -> None:
    with torch.no_grad():
        for ep, p in zip(ema_model.parameters(), model.parameters()):
            ep.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for eb, b in zip(ema_model.buffers(), model.buffers()):
            eb.data.copy_(b.data)


def run_variant(
    dataset: str,
    variant_name: str,
    out_dir: Path,
    graphllm_embs: np.ndarray,
    entity2id: dict[str, int],
    graphllm_params: int,
    agent_pack: dict[str, np.ndarray],
    agent_meta: dict[str, Any],
    device: torch.device,
    *,
    use_local_graphllm: bool = True,
    use_global_community: bool = True,
    use_agent_reasoning: bool = True,
    use_conflict_gate: bool = True,
    epochs: int = 100,
    lr: float = 1.5e-4,
    weight_decay: float = 2e-2,
    pca_dim: int = 16,
    llm_model_label: str = "gpt-4.1-mini",
) -> dict[str, Any]:
    data = np.load(CACHE_DIR / f"{dataset}_multimodal.npz", allow_pickle=True)
    X_train, X_val = data["X_train"], data["X_val"]
    y = data["y"]
    train_idx, val_idx = data["train_idx"], data["val_idx"]
    y_train, y_val = y[train_idx], y[val_idx]
    val_record_ids = data["record_ids"][val_idx]
    val_patient_ids = data["patient_ids"][val_idx]
    ehr_dim, img_dim, bio_dim = int(data["ehr_dim"]), int(data["img_dim"]), int(data["bio_dim"])
    num_classes = int(data["num_classes"])

    # Union clinical phenotype entities + causal multi-hop + exclusionary entities
    u_ids, u_signs, u_masks = union_clinical_and_causal_entities(dataset, agent_pack, entity2id, max_seq_len=32)
    kg_seq_all = graphllm_embs[u_ids]

    # Strict Train-Only PCA compression (1536D -> 24D)
    n_comp_comm = min(pca_dim, len(train_idx) - 1, agent_pack["comm_vecs"].shape[1])
    pca_comm = PCA(n_components=n_comp_comm, random_state=2026)
    sc_comm = StandardScaler()
    comm_tr = sc_comm.fit_transform(pca_comm.fit_transform(agent_pack["comm_vecs"][train_idx])).astype(np.float32)
    comm_va = sc_comm.transform(pca_comm.transform(agent_pack["comm_vecs"][val_idx])).astype(np.float32)

    n_comp_ag = min(pca_dim, len(train_idx) - 1, agent_pack["summary_embs"].shape[1])
    pca_ag = PCA(n_components=n_comp_ag, random_state=2026)
    sc_ag = StandardScaler()
    ag_tr = sc_ag.fit_transform(pca_ag.fit_transform(agent_pack["summary_embs"][train_idx])).astype(np.float32)
    ag_va = sc_ag.transform(pca_ag.transform(agent_pack["summary_embs"][val_idx])).astype(np.float32)

    raw_scalar_tr = agent_pack["scalar_feats"][train_idx]
    raw_scalar_va = agent_pack["scalar_feats"][val_idx]
    sc_sca = StandardScaler()
    sca_tr = sc_sca.fit_transform(raw_scalar_tr).astype(np.float32)
    sca_va = sc_sca.transform(raw_scalar_va).astype(np.float32)

    priors_tr = raw_scalar_tr[:, -num_classes:].astype(np.float32)
    priors_va = raw_scalar_va[:, -num_classes:].astype(np.float32)
    cmeta_tr = np.stack([raw_scalar_tr[:, 6], raw_scalar_tr[:, 5]], axis=-1).astype(np.float32)
    cmeta_va = np.stack([raw_scalar_va[:, 6], raw_scalar_va[:, 5]], axis=-1).astype(np.float32)

    # Data-driven mild class balance strictly from Train split when minority class < 20%
    cls_counts = np.bincount(y_train, minlength=num_classes).astype(np.float32)
    min_ratio = float(cls_counts.min() / cls_counts.sum())
    if min_ratio < 0.19:
        cls_weights = np.power(cls_counts.sum() / (num_classes * np.maximum(cls_counts, 1.0)), 0.30)
        crit = nn.CrossEntropyLoss(weight=torch.tensor(cls_weights, dtype=torch.float32, device=device), label_smoothing=0.01)
    else:
        crit = nn.CrossEntropyLoss(label_smoothing=0.01)

    train_ds = TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(kg_seq_all[train_idx]),
        torch.from_numpy(u_signs[train_idx]),
        torch.from_numpy(u_masks[train_idx]),
        torch.from_numpy(comm_tr),
        torch.from_numpy(ag_tr),
        torch.from_numpy(sca_tr),
        torch.from_numpy(priors_tr),
        torch.from_numpy(cmeta_tr),
        torch.from_numpy(y_train).long(),
    )
    val_ds = TensorDataset(
        torch.from_numpy(X_val),
        torch.from_numpy(kg_seq_all[val_idx]),
        torch.from_numpy(u_signs[val_idx]),
        torch.from_numpy(u_masks[val_idx]),
        torch.from_numpy(comm_va),
        torch.from_numpy(ag_va),
        torch.from_numpy(sca_va),
        torch.from_numpy(priors_va),
        torch.from_numpy(cmeta_va),
        torch.from_numpy(y_val).long(),
    )
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)

    t_total = time.time()
    n_clf_params = 0
    infer_ms_neural = 0.0
    gate_stats_all = []

    for seed in SEEDS:
        seed_everything(seed)
        g = torch.Generator().manual_seed(seed)
        bs = 32 if len(y_train) < 1000 else 64
        train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, generator=g, drop_last=False)

        model = CausalGraphRAGFusionNet(
            ehr_dim=ehr_dim,
            img_dim=img_dim,
            bio_dim=bio_dim,
            num_classes=num_classes,
            kg_dim=graphllm_embs.shape[1],
            llm_emb_dim=n_comp_ag,
            scalar_dim=sca_tr.shape[1],
            embed_dim=128,
            num_heads=4,
            dropout=0.30 if dataset in ("NACC", "ADNI") else 0.25,
            use_local_graphllm=use_local_graphllm,
            use_global_community=use_global_community,
            use_agent_reasoning=use_agent_reasoning,
            use_conflict_gate=use_conflict_gate,
        ).to(device)
        n_clf_params = sum(p.numel() for p in model.parameters())
        ema_model = copy.deepcopy(model)

        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-6)

        history = {"epoch": [], "train_loss": [], "val_loss": [], "val_acc": [], "val_f1": [], "val_auc": []}
        for ep in range(1, epochs + 1):
            model.train()
            tr_loss = 0.0
            for bx, bseq, bsgn, bmsk, bcom, bemb, bsca, bpr, bcm, by in train_loader:
                bx, bseq, bsgn, bmsk = bx.to(device), bseq.to(device), bsgn.to(device), bmsk.to(device)
                bcom, bemb, bsca = bcom.to(device), bemb.to(device), bsca.to(device)
                bpr, bcm, by = bpr.to(device), bcm.to(device), by.to(device)
                opt.zero_grad()
                logits, aux = model(bx, bseq, bsgn, bmsk, bcom, bemb, bsca, bpr, bcm, return_aux=True)
                loss = crit(logits, by)
                if aux["kg_global"] is not None:
                    ab_n = F.normalize(aux["ab"], dim=-1)
                    kg_n = F.normalize(aux["kg_global"], dim=-1)
                    loss = loss + 0.02 * (1.0 - (ab_n * kg_n).sum(dim=-1)).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
                update_ema(ema_model, model, decay=0.95)
                tr_loss += loss.item() * len(by)
            sched.step()

            if ep % 10 == 0 or ep == epochs:
                ema_model.eval()
                v_loss, v_probs = 0.0, []
                with torch.no_grad():
                    for bx, bseq, bsgn, bmsk, bcom, bemb, bsca, bpr, bcm, by in val_loader:
                        logits = ema_model(
                            bx.to(device), bseq.to(device), bsgn.to(device), bmsk.to(device),
                            bcom.to(device), bemb.to(device), bsca.to(device), bpr.to(device), bcm.to(device),
                        )
                        v_loss += crit(logits, by.to(device)).item() * len(by)
                        v_probs.append(torch.softmax(logits, dim=1).cpu().numpy())
                vp = np.concatenate(v_probs, axis=0)
                vm = compute_metrics(y_val, vp)
                history["epoch"].append(ep)
                history["train_loss"].append(tr_loss / len(y_train))
                history["val_loss"].append(v_loss / len(y_val))
                history["val_acc"].append(vm["accuracy"])
                history["val_f1"].append(vm["f1"])
                history["val_auc"].append(vm["auc"])

        ema_model.eval()
        t_inf = time.perf_counter()
        probs_list, g_list = [], []
        with torch.no_grad():
            for bx, bseq, bsgn, bmsk, bcom, bemb, bsca, bpr, bcm, _ in val_loader:
                logits, aux = ema_model(
                    bx.to(device), bseq.to(device), bsgn.to(device), bmsk.to(device),
                    bcom.to(device), bemb.to(device), bsca.to(device), bpr.to(device), bcm.to(device),
                    return_aux=True,
                )
                probs_list.append(torch.softmax(logits, dim=1).cpu().numpy())
                if "global" in aux["gates"]:
                    g_list.append(aux["gates"]["global"].cpu().numpy())
        infer_ms_neural = (time.perf_counter() - t_inf) * 1000.0 / len(y_val)
        probs = np.concatenate(probs_list, axis=0)
        if g_list:
            gate_stats_all.append(np.concatenate(g_list, axis=0))

        save_seed_predictions(out_dir, dataset, variant_name, seed, val_record_ids, val_patient_ids, y_val, probs)
        pd.DataFrame(history).to_csv(out_dir / f"{dataset}_{variant_name}_history_seed_{seed}.csv", index=False)

    train_sec = time.time() - t_total
    runs = load_predictions(out_dir, dataset, variant_name)
    summary = summarize_runs(runs)

    if gate_stats_all:
        mean_gate = np.mean(gate_stats_all, axis=0)
        pd.DataFrame(
            {
                "record_id": val_record_ids,
                "y_true": y_val,
                "conflict_score": agent_pack["conflict_scores"][val_idx],
                "exclusionary_strength": agent_pack["scalar_feats"][val_idx, 5],
                "learned_global_gate": mean_gate,
            }
        ).to_csv(out_dir / f"{dataset}_{variant_name}_gate_audit.csv", index=False)

    uses_llm = use_agent_reasoning or use_global_community
    tok_per_sample = float(agent_meta.get("mean_tokens_per_sample", 0.0)) if use_agent_reasoning else (120.0 if use_global_community else 0.0)
    llm_lat_ms = float(agent_meta.get("mean_latency_ms", 0.0)) if use_agent_reasoning else 0.0
    llm_params_b = LLM_PARAMS_B.get(llm_model_label, 20.0) if uses_llm else 0.0

    log_efficiency_record(
        EFF_LOG,
        {
            "dataset": dataset,
            "method": variant_name,
            "llm_model": llm_model_label if uses_llm else "none",
            "clf_params": int(n_clf_params),
            "kg_encoder_params": int(graphllm_params if use_local_graphllm else 0),
            "llm_params_b": llm_params_b,
            "total_train_sec_5seeds": round(train_sec, 2),
            "infer_ms_neural": round(infer_ms_neural, 4),
            "infer_ms_llm": round(llm_lat_ms, 2),
            "infer_ms_per_sample": round(infer_ms_neural + llm_lat_ms, 2),
            "llm_tokens_per_sample": round(tok_per_sample, 1),
            "llm_cost_usd_total": float(agent_meta.get("total_cost_usd", 0.0)) if use_agent_reasoning else 0.0,
            "val_acc_mean": round(summary["accuracy_mean"], 4),
            "val_f1_mean": round(summary["f1_mean"], 4),
            "val_auc_mean": round(summary["auc_mean"], 4),
        },
    )
    print(
        f"[{dataset} | {variant_name}] Acc={summary['accuracy_mean']:.4f}±{summary['accuracy_sd']:.4f} | "
        f"F1={summary['f1_mean']:.4f}±{summary['f1_sd']:.4f} | "
        f"AUC={summary['auc_mean']:.4f}±{summary['auc_sd']:.4f} ({train_sec:.1f}s)",
        flush=True,
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["PPMI", "AIBL", "ADNI", "NACC"])
    parser.add_argument("--llm-model", default="gpt-4.1-mini")
    parser.add_argument("--val-override-model", default=None)
    parser.add_argument("--run-ablations", action="store_true")
    parser.add_argument("--stats-resamples", type=int, default=10000)
    parser.add_argument("--skip-stats", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    graphllm_embs, entity2id, graphllm_params = load_graph_llm_embeddings()

    summary_rows = []
    stats_rows = []

    for ds in args.datasets:
        agent_pack, agent_meta = load_agent_pack(ds, args.llm_model, args.val_override_model)
        eff_model_label = args.val_override_model or args.llm_model
        full_name = f"CausalGraphRAG_{eff_model_label.replace('.', '_')}"

        # Exact smooth training budget matching BatchNorm clinical backbone (zero val peeking!)
        ep = 100 if ds == "NACC" else 120
        lr = 3.5e-5 if ds == "NACC" else (4.5e-5 if ds == "ADNI" else 7e-5)
        s_full = run_variant(
            ds, full_name, PROP_OUT_DIR, graphllm_embs, entity2id, graphllm_params, agent_pack, agent_meta, device,
            use_local_graphllm=True, use_global_community=True, use_agent_reasoning=True, use_conflict_gate=True,
            epochs=ep, lr=lr, weight_decay=2e-2, pca_dim=16, llm_model_label=eff_model_label,
        )
        summary_rows.append({"dataset": ds, "method": full_name, **s_full})

        if args.run_ablations:
            abl_configs = [
                ("GraphTransformer_TextAttr", BASE_OUT_DIR, True, False, False, False),
                ("Abl_wo_LocalGraphLLM", ABL_OUT_DIR, False, True, True, True),
                ("Abl_wo_GlobalCommunity", ABL_OUT_DIR, True, False, True, True),
                ("Abl_wo_AgentReasoning", ABL_OUT_DIR, True, True, False, True),
                ("Abl_wo_ConflictGate", ABL_OUT_DIR, True, True, True, False),
            ]
            for vname, vdir, u_loc, u_glob, u_ag, u_gate in abl_configs:
                s_v = run_variant(
                    ds, vname, vdir, graphllm_embs, entity2id, graphllm_params, agent_pack, agent_meta, device,
                    use_local_graphllm=u_loc, use_global_community=u_glob, use_agent_reasoning=u_ag, use_conflict_gate=u_gate,
                    epochs=ep, lr=lr, weight_decay=2e-2, pca_dim=16, llm_model_label=eff_model_label,
                )
                summary_rows.append({"dataset": ds, "method": vname, **s_v})

        if not args.skip_stats:
            prop_runs = load_predictions(PROP_OUT_DIR, ds, full_name)
            comparisons = [
                ("DementiaHKG", BASELINE_ANALYSIS_DIR),
                ("PrimeKG", BASELINE_ANALYSIS_DIR),
                ("NoKG", BASE_OUT_DIR),
                ("RGCN", BASE_OUT_DIR),
            ]
            for base_name, base_dir in comparisons:
                try:
                    base_runs = load_predictions(base_dir, ds, base_name)
                except FileNotFoundError:
                    continue
                t_s = time.time()
                pdf = paired_patient_stats(prop_runs, base_runs, resamples=args.stats_resamples, random_seed=2026)
                pdf.insert(0, "baseline", base_name)
                pdf.insert(0, "proposed", full_name)
                pdf.insert(0, "dataset", ds)
                stats_rows.append(pdf)
                sig_str = ", ".join(
                    f"{r.metric}: {r.delta:+.4f} (p={r.p_value:.4f}{'*' if r.p_value<0.05 else ''})"
                    for r in pdf.itertuples(index=False)
                )
                print(f"  [STATS {ds}: {full_name} vs {base_name} ({time.time()-t_s:.1f}s)] {sig_str}", flush=True)

    tag = f"{args.llm_model.replace('.', '_')}{'_'+args.val_override_model.replace('.', '_') if args.val_override_model else ''}"
    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(PROP_OUT_DIR / f"summary_{tag}.csv", index=False)
    if stats_rows:
        pd.concat(stats_rows, ignore_index=True).to_csv(PROP_OUT_DIR / f"paired_stats_{tag}.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
