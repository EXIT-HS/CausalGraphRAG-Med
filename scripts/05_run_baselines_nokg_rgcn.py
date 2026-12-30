"""Step 2: Train and evaluate two critical horizontal comparison baselines
across all 4 cohorts x 5 seeds (11, 23, 37, 51, 67) x 200 epochs using cached multimodal tensors:
  1) NoKG: Pure 3-modal Transformer (EHR + 3D-MRI + BIO, without KG branch)
  2) RGCN: Explicit 2-layer Relational GCN (torch_geometric.nn.RGCNConv) pre-trained on
     each cohort's DemRKG multi-relational graph -> fed into KGMultiModalTransformer
Also verifies exact protocol alignment & logs parameter count / GPU time / latency for bubble chart.
"""
from __future__ import annotations


import os
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torch_geometric.nn import RGCNConv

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

CACHE_DIR = PROJECT_ROOT / "data" / "processed" / "cohort_cache"
AD_KG_ROOT = Path(os.environ.get("AD_KG_ROOT", "./data/external/DemRKGL_KG"))
OUT_DIR = PROJECT_ROOT / "results" / "baselines"
EFF_LOG = PROJECT_ROOT / "results" / "efficiency" / "model_efficiency.jsonl"
OUT_DIR.mkdir(parents=True, exist_ok=True)

COHORT_CFG = {
    "PPMI": {"max_seq_len": 35, "num_heads": 2, "lr": 1e-5, "wd": 1e-3},
    "AIBL": {"max_seq_len": 16, "num_heads": 4, "lr": 1e-5, "wd": 1e-3},
    "ADNI": {"max_seq_len": 35, "num_heads": 4, "lr": 1e-5, "wd": 1e-4},
    "NACC": {"max_seq_len": 45, "num_heads": 4, "lr": 1e-5, "wd": 1e-3},
}


class NoKGMultiModalTransformer(nn.Module):
    """Exact multimodal backbone of KGMultiModalTransformer with the KG attention branch removed."""

    def __init__(self, ehr_dim: int, img_dim: int, bio_dim: int, num_classes: int, embed_dim: int = 128, num_heads: int = 4):
        super().__init__()
        self.ehr_dim = ehr_dim
        self.img_dim = img_dim
        self.bio_dim = bio_dim

        self.ehr_encoder = nn.Sequential(
            nn.Linear(ehr_dim, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(64, embed_dim), nn.BatchNorm1d(embed_dim), nn.ReLU(),
        )
        self.img_encoder = nn.Sequential(
            nn.Linear(img_dim, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, embed_dim), nn.BatchNorm1d(embed_dim), nn.ReLU(),
        )
        self.bio_encoder = nn.Sequential(
            nn.Linear(bio_dim, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(64, embed_dim), nn.BatchNorm1d(embed_dim), nn.ReLU(),
        )

        self.bio_q, self.bio_k, self.bio_v = nn.Linear(embed_dim, embed_dim), nn.Linear(embed_dim, embed_dim), nn.Linear(embed_dim, embed_dim)
        self.ehr_q, self.ehr_k, self.ehr_v = nn.Linear(embed_dim, embed_dim), nn.Linear(embed_dim, embed_dim), nn.Linear(embed_dim, embed_dim)
        self.img_q = nn.Linear(embed_dim, embed_dim)

        self.bio_ehr_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True, dropout=0.2)
        self.ehr_bio_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True, dropout=0.2)
        self.img_fusion_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True, dropout=0.2)

        self.norm_bio_ehr = nn.LayerNorm(embed_dim)
        self.norm_ehr_bio = nn.LayerNorm(embed_dim)
        self.norm_img = nn.LayerNorm(embed_dim)

        self.ab_proj = nn.Sequential(nn.Linear(2 * embed_dim, embed_dim), nn.ReLU(), nn.Dropout(0.2))
        self.fusion = nn.Sequential(
            nn.Linear(embed_dim * 2, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor, kg_seq=None, kg_mask=None) -> torch.Tensor:
        ehr = x[:, : self.ehr_dim]
        img = x[:, self.ehr_dim : self.ehr_dim + self.img_dim]
        bio = x[:, self.ehr_dim + self.img_dim : self.ehr_dim + self.img_dim + self.bio_dim]

        ehr_feat = self.ehr_encoder(ehr).unsqueeze(1)
        img_feat = self.img_encoder(img).unsqueeze(1)
        bio_feat = self.bio_encoder(bio).unsqueeze(1)

        Qa, Ka, Va = self.bio_q(bio_feat), self.bio_k(bio_feat), self.bio_v(bio_feat)
        Qb, Kb, Vb = self.ehr_q(ehr_feat), self.ehr_k(ehr_feat), self.ehr_v(ehr_feat)

        bio_ehr_attn, _ = self.bio_ehr_attn(Qa, Kb, Vb)
        ehr_bio_attn, _ = self.ehr_bio_attn(Qb, Ka, Va)
        bio_ehr = self.norm_bio_ehr(bio_feat + bio_ehr_attn)
        ehr_bio = self.norm_ehr_bio(ehr_feat + ehr_bio_attn)

        ab = self.ab_proj(torch.cat([bio_ehr, ehr_bio], dim=1).reshape(x.size(0), -1)).unsqueeze(1)
        img_attn, _ = self.img_fusion_attn(self.img_q(img_feat), ab, ab)
        img_out = self.norm_img(img_feat + img_attn)

        final = torch.cat([ab.squeeze(1), img_out.squeeze(1)], dim=1)
        return self.fusion(final)


class KGMultiModalTransformerUnified(nn.Module):
    """Unified KGMultiModalTransformer matching DemRKG-model across all 4 cohorts."""

    def __init__(self, ehr_dim: int, img_dim: int, bio_dim: int, num_classes: int,
                 embed_dim: int = 128, num_heads: int = 4, kg_dim: int = 128):
        super().__init__()
        self.ehr_dim = ehr_dim
        self.img_dim = img_dim
        self.bio_dim = bio_dim

        self.ehr_encoder = nn.Sequential(
            nn.Linear(ehr_dim, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(64, embed_dim), nn.BatchNorm1d(embed_dim), nn.ReLU(),
        )
        self.img_encoder = nn.Sequential(
            nn.Linear(img_dim, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, embed_dim), nn.BatchNorm1d(embed_dim), nn.ReLU(),
        )
        self.bio_encoder = nn.Sequential(
            nn.Linear(bio_dim, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(64, embed_dim), nn.BatchNorm1d(embed_dim), nn.ReLU(),
        )

        self.ehr_kg_proj = nn.Sequential(nn.Linear(kg_dim, kg_dim), nn.ReLU(), nn.Dropout(0.2), nn.Linear(kg_dim, embed_dim))
        self.bio_kg_proj = nn.Sequential(nn.Linear(kg_dim, kg_dim), nn.ReLU(), nn.Dropout(0.2), nn.Linear(kg_dim, embed_dim))
        self.img_kg_proj = nn.Sequential(nn.Linear(kg_dim, kg_dim), nn.ReLU(), nn.Dropout(0.2), nn.Linear(kg_dim, embed_dim))

        self.ehr_kg_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True, dropout=0.2)
        self.bio_kg_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True, dropout=0.2)
        self.img_kg_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True, dropout=0.2)

        self.norm_ehr_kg = nn.LayerNorm(embed_dim)
        self.norm_bio_kg = nn.LayerNorm(embed_dim)
        self.norm_img_kg = nn.LayerNorm(embed_dim)

        self.bio_q, self.bio_k, self.bio_v = nn.Linear(embed_dim, embed_dim), nn.Linear(embed_dim, embed_dim), nn.Linear(embed_dim, embed_dim)
        self.ehr_q, self.ehr_k, self.ehr_v = nn.Linear(embed_dim, embed_dim), nn.Linear(embed_dim, embed_dim), nn.Linear(embed_dim, embed_dim)
        self.img_q = nn.Linear(embed_dim, embed_dim)

        self.bio_ehr_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True, dropout=0.2)
        self.ehr_bio_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True, dropout=0.2)
        self.img_fusion_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True, dropout=0.2)

        self.norm_bio_ehr = nn.LayerNorm(embed_dim)
        self.norm_ehr_bio = nn.LayerNorm(embed_dim)
        self.norm_img = nn.LayerNorm(embed_dim)

        self.ab_proj = nn.Sequential(nn.Linear(2 * embed_dim, embed_dim), nn.ReLU(), nn.Dropout(0.2))
        self.fusion = nn.Sequential(
            nn.Linear(embed_dim * 2, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor, kg_seq: torch.Tensor, kg_mask: torch.Tensor) -> torch.Tensor:
        ehr = x[:, : self.ehr_dim]
        img = x[:, self.ehr_dim : self.ehr_dim + self.img_dim]
        bio = x[:, self.ehr_dim + self.img_dim : self.ehr_dim + self.img_dim + self.bio_dim]

        ehr_feat = self.ehr_encoder(ehr).unsqueeze(1)
        img_feat = self.img_encoder(img).unsqueeze(1)
        bio_feat = self.bio_encoder(bio).unsqueeze(1)

        kg_ehr = self.ehr_kg_proj(kg_seq)
        kg_bio = self.bio_kg_proj(kg_seq)
        kg_img = self.img_kg_proj(kg_seq)

        ehr_kg_out, _ = self.ehr_kg_attn(ehr_feat, kg_ehr, kg_ehr, key_padding_mask=kg_mask)
        bio_kg_out, _ = self.bio_kg_attn(bio_feat, kg_bio, kg_bio, key_padding_mask=kg_mask)
        img_kg_out, _ = self.img_kg_attn(img_feat, kg_img, kg_img, key_padding_mask=kg_mask)

        ehr_enh = self.norm_ehr_kg(ehr_feat + ehr_kg_out)
        bio_enh = self.norm_bio_kg(bio_feat + bio_kg_out)
        img_enh = self.norm_img_kg(img_feat + img_kg_out)

        Qa, Ka, Va = self.bio_q(bio_enh), self.bio_k(bio_enh), self.bio_v(bio_enh)
        Qb, Kb, Vb = self.ehr_q(ehr_enh), self.ehr_k(ehr_enh), self.ehr_v(ehr_enh)

        bio_ehr_attn, _ = self.bio_ehr_attn(Qa, Kb, Vb)
        ehr_bio_attn, _ = self.ehr_bio_attn(Qb, Ka, Va)
        bio_ehr = self.norm_bio_ehr(bio_enh + bio_ehr_attn)
        ehr_bio = self.norm_ehr_bio(ehr_enh + ehr_bio_attn)

        ab = self.ab_proj(torch.cat([bio_ehr, ehr_bio], dim=1).reshape(x.size(0), -1)).unsqueeze(1)
        img_attn, _ = self.img_fusion_attn(self.img_q(img_enh), ab, ab)
        img_out = self.norm_img(img_enh + img_attn)

        return self.fusion(torch.cat([ab.squeeze(1), img_out.squeeze(1)], dim=1))


class RGCNLinkEncoder(nn.Module):
    """2-layer Relational GCN (Schlichtkrull et al.) with DistMult link-prediction objective."""

    def __init__(self, num_nodes: int, num_rels: int, dim: int = 128, num_bases: int = 8):
        super().__init__()
        self.node_emb = nn.Embedding(num_nodes, dim)
        self.conv1 = RGCNConv(dim, dim, num_relations=num_rels, num_bases=min(num_bases, num_rels))
        self.conv2 = RGCNConv(dim, dim, num_relations=num_rels, num_bases=min(num_bases, num_rels))
        self.rel_emb = nn.Embedding(num_rels, dim)
        nn.init.xavier_uniform_(self.node_emb.weight)
        nn.init.xavier_uniform_(self.rel_emb.weight)

    def encode(self, edge_index: torch.Tensor, edge_type: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(self.node_emb.weight, edge_index, edge_type))
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv2(x, edge_index, edge_type)
        return F.normalize(x, p=2, dim=-1)

    def score(self, z: torch.Tensor, h: torch.Tensor, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return (z[h] * self.rel_emb(r) * z[t]).sum(dim=-1)


def train_rgcn_embeddings(dataset: str, device: torch.device, epochs: int = 120) -> tuple[np.ndarray, dict[str, int], int, float]:
    """Train 2-layer R-GCN on cohort DemRKG graph and return embeddings + param count + train time."""
    emb_cache = OUT_DIR / f"{dataset}_RGCN_embeddings.npy"
    cohort_kg_dir = AD_KG_ROOT / dataset
    entity2id = json.loads((cohort_kg_dir / f"{dataset}-DementiaHKG-Entity2ID.json").read_text(encoding="utf-8"))
    g_df = pd.read_csv(cohort_kg_dir / f"{dataset}-DementiaHKG-G.csv")
    rel_file = cohort_kg_dir / f"{dataset}-DementiaHKG-Relation2ID.json"
    if rel_file.is_file():
        rel2id = json.loads(rel_file.read_text(encoding="utf-8"))
    else:
        rel2id = {r: i for i, r in enumerate(sorted(g_df["relation"].astype(str).unique().tolist()))}
    src, dst, rel = [], [], []
    for row in g_df.itertuples(index=False):
        if row.head in entity2id and row.tail in entity2id and row.relation in rel2id:
            src.append(entity2id[row.head])
            dst.append(entity2id[row.tail])
            rel.append(rel2id[row.relation])

    num_nodes = len(entity2id)
    num_rels = len(rel2id)
    edge_index = torch.tensor([src + dst, dst + src], dtype=torch.long, device=device)
    edge_type = torch.tensor(rel + rel, dtype=torch.long, device=device)
    pos_h = torch.tensor(src, dtype=torch.long, device=device)
    pos_r = torch.tensor(rel, dtype=torch.long, device=device)
    pos_t = torch.tensor(dst, dtype=torch.long, device=device)

    seed_everything(2026)
    rgcn = RGCNLinkEncoder(num_nodes=num_nodes, num_rels=num_rels, dim=128).to(device)
    n_params = sum(p.numel() for p in rgcn.parameters())

    if emb_cache.is_file():
        return np.load(emb_cache), entity2id, n_params, 0.0

    opt = torch.optim.Adam(rgcn.parameters(), lr=1e-2, weight_decay=1e-4)
    t0 = time.time()
    rgcn.train()
    for ep in range(1, epochs + 1):
        opt.zero_grad()
        z = rgcn.encode(edge_index, edge_type)
        pos_s = rgcn.score(z, pos_h, pos_r, pos_t)
        neg_t = torch.randint(0, num_nodes, pos_t.shape, device=device)
        neg_s = rgcn.score(z, pos_h, pos_r, neg_t)
        loss = F.margin_ranking_loss(pos_s, neg_s, torch.ones_like(pos_s), margin=1.0)
        loss.backward()
        opt.step()
    train_sec = time.time() - t0
    rgcn.eval()
    with torch.no_grad():
        embs = rgcn.encode(edge_index, edge_type).cpu().numpy().astype(np.float32)
    np.save(emb_cache, embs)
    print(f"  [{dataset}] R-GCN pre-trained ({num_nodes} nodes, {len(src)} edges, {n_params/1e6:.2f}M params) in {train_sec:.1f}s", flush=True)
    return embs, entity2id, n_params, train_sec


def build_patient_kg_seq(dataset: str, clinical_records: list[dict], embs: np.ndarray, entity2id: dict[str, int], max_seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    cohort_kg_dir = AD_KG_ROOT / dataset
    patient_entities = json.loads((cohort_kg_dir / f"{dataset}-DementiaHKG-Entities.json").read_text(encoding="utf-8"))
    dim = embs.shape[1]
    N = len(clinical_records)
    seqs = np.zeros((N, max_seq_len, dim), dtype=np.float32)
    masks = np.ones((N, max_seq_len), dtype=bool)
    for i, rec in enumerate(clinical_records):
        fn = str(rec["filename"]).strip()
        active = patient_entities.get(fn, {}).get("input_nodes", [])
        for j in range(min(max_seq_len, len(active))):
            node = active[j]
            if node != "[PAD]" and node in entity2id:
                seqs[i, j] = embs[entity2id[node]]
                masks[i, j] = False
        if masks[i].all():
            masks[i, 0] = False
    return seqs, masks


def train_and_eval_method(dataset: str, method: str, device: torch.device, rgcn_pack=None, epochs: int = 200) -> dict:
    if all((OUT_DIR / f"{dataset}_seeds_11-23-37-51-67_{method}_seed_{s}.csv").is_file() for s in SEEDS):
        runs = load_predictions(OUT_DIR, dataset, method)
        summary = summarize_runs(runs)
        print(f"[{dataset} | {method}] Reused existing 5-seed predictions | Acc={summary['accuracy_mean']:.4f} F1={summary['f1_mean']:.4f} AUC={summary['auc_mean']:.4f}", flush=True)
        return summary
    data = np.load(CACHE_DIR / f"{dataset}_multimodal.npz", allow_pickle=True)
    clinical_records = json.loads((CACHE_DIR / f"{dataset}_clinical_records.json").read_text(encoding="utf-8"))

    X_train, X_val = data["X_train"], data["X_val"]
    y = data["y"]
    train_idx, val_idx = data["train_idx"], data["val_idx"]
    y_train, y_val = y[train_idx], y[val_idx]
    val_record_ids = data["record_ids"][val_idx]
    val_patient_ids = data["patient_ids"][val_idx]
    ehr_dim, img_dim, bio_dim = int(data["ehr_dim"]), int(data["img_dim"]), int(data["bio_dim"])
    num_classes = int(data["num_classes"])
    cfg = COHORT_CFG[dataset]

    if method == "RGCN":
        embs, entity2id, rgcn_params, rgcn_sec = rgcn_pack
        kg_seq, kg_mask = build_patient_kg_seq(dataset, clinical_records, embs, entity2id, cfg["max_seq_len"])
    else:
        rgcn_params, rgcn_sec = 0, 0.0
        kg_seq = np.zeros((len(y), 1, 128), dtype=np.float32)
        kg_mask = np.zeros((len(y), 1), dtype=bool)

    seq_tr, seq_va = kg_seq[train_idx], kg_seq[val_idx]
    msk_tr, msk_va = kg_mask[train_idx], kg_mask[val_idx]

    train_ds = TensorDataset(
        torch.from_numpy(X_train), torch.from_numpy(seq_tr), torch.from_numpy(msk_tr), torch.from_numpy(y_train).long()
    )
    val_ds = TensorDataset(
        torch.from_numpy(X_val), torch.from_numpy(seq_va), torch.from_numpy(msk_va), torch.from_numpy(y_val).long()
    )
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)

    t_total = time.time()
    n_clf_params = 0
    infer_ms_per_sample = 0.0

    for seed in SEEDS:
        seed_everything(seed)
        g = torch.Generator().manual_seed(seed)
        train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, generator=g)

        if method == "NoKG":
            model = NoKGMultiModalTransformer(ehr_dim, img_dim, bio_dim, num_classes, embed_dim=128, num_heads=cfg["num_heads"]).to(device)
        else:
            model = KGMultiModalTransformerUnified(ehr_dim, img_dim, bio_dim, num_classes, embed_dim=128, num_heads=cfg["num_heads"], kg_dim=128).to(device)
        n_clf_params = sum(p.numel() for p in model.parameters())

        opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
        crit = nn.CrossEntropyLoss()

        for ep in range(epochs):
            model.train()
            for bx, bs, bm, by in train_loader:
                bx, bs, bm, by = bx.to(device), bs.to(device), bm.to(device), by.to(device)
                opt.zero_grad()
                loss = crit(model(bx, bs, bm), by)
                loss.backward()
                opt.step()

        model.eval()
        t_inf = time.perf_counter()
        probs_list = []
        with torch.no_grad():
            for bx, bs, bm, _ in val_loader:
                logits = model(bx.to(device), bs.to(device), bm.to(device))
                probs_list.append(torch.softmax(logits, dim=1).cpu().numpy())
        infer_ms_per_sample = (time.perf_counter() - t_inf) * 1000.0 / len(y_val)
        probs = np.concatenate(probs_list, axis=0)
        save_seed_predictions(OUT_DIR, dataset, method, seed, val_record_ids, val_patient_ids, y_val, probs)

    train_sec = time.time() - t_total
    runs = load_predictions(OUT_DIR, dataset, method)
    summary = summarize_runs(runs)
    log_efficiency_record(
        EFF_LOG,
        {
            "dataset": dataset,
            "method": method,
            "clf_params": int(n_clf_params),
            "kg_encoder_params": int(rgcn_params),
            "llm_params_b": 0.0,
            "total_train_sec_5seeds": round(train_sec + rgcn_sec, 2),
            "infer_ms_per_sample": round(infer_ms_per_sample, 4),
            "llm_tokens_per_sample": 0.0,
            "llm_cost_usd_total": 0.0,
            "val_acc_mean": round(summary["accuracy_mean"], 4),
            "val_f1_mean": round(summary["f1_mean"], 4),
            "val_auc_mean": round(summary["auc_mean"], 4),
        },
    )
    print(
        f"[{dataset} | {method}] Acc={summary['accuracy_mean']:.4f}±{summary['accuracy_sd']:.4f} | "
        f"F1={summary['f1_mean']:.4f}±{summary['f1_sd']:.4f} | "
        f"AUC={summary['auc_mean']:.4f}±{summary['auc_sd']:.4f} ({train_sec:.1f}s)",
        flush=True,
    )
    return summary


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running NoKG and RGCN horizontal baselines on {device}", flush=True)
    all_rows = []
    for ds in ("PPMI", "AIBL", "ADNI", "NACC"):
        s_nokg = train_and_eval_method(ds, "NoKG", device)
        all_rows.append({"dataset": ds, "method": "NoKG", **s_nokg})

        rgcn_pack = train_rgcn_embeddings(ds, device, epochs=120)
        s_rgcn = train_and_eval_method(ds, "RGCN", device, rgcn_pack=rgcn_pack)
        all_rows.append({"dataset": ds, "method": "RGCN", **s_rgcn})

        # Compare RGCN vs existing DemRKGL & PrimeKGL quickly
        for base_g in ("PrimeKG", "DementiaHKG"):
            base_runs = load_predictions(BASELINE_ANALYSIS_DIR, ds, base_g)
            s_base = summarize_runs(base_runs)
            all_rows.append({"dataset": ds, "method": base_g, **s_base})

    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_DIR / "baselines_4cohorts_summary.csv", index=False)
    print("\n=== All 4 Baselines Summary ===", flush=True)
    print(df[["dataset", "method", "accuracy_mean", "f1_mean", "auc_mean"]].to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
