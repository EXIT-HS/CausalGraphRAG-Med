"""Unified 5-seed evaluation, patient-clustered Bootstrap/Permutation/Holm stats,
and model efficiency auditing (Params, FLOPs, GPU-time, LLM-Tokens, Latency).
Strictly matches DemRKG-model's clinicalKG evaluation protocol.
"""
from __future__ import annotations


import os
import csv
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

SEEDS = (11, 23, 37, 51, 67)
METRICS = ("accuracy", "precision", "recall", "f1", "auc")
BASELINE_ANALYSIS_DIR = Path(os.environ.get("CLINICALKG_BASELINE_ANALYSIS", "./data/external/DemRKG-model/clinicalKG/analysis"))


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_metrics(labels: np.ndarray, probs: np.ndarray, auc_mode: str = "ovr") -> dict[str, float]:
    preds = probs.argmax(axis=1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "precision": float(precision_score(labels, preds, average="macro", zero_division=0)),
        "recall": float(recall_score(labels, preds, average="macro", zero_division=0)),
        "f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "auc": float(roc_auc_score(labels, probs, multi_class=auc_mode, average="macro")),
    }


def save_seed_predictions(
    out_dir: Path,
    dataset: str,
    method: str,
    seed: int,
    record_ids: np.ndarray,
    patient_ids: np.ndarray,
    labels: np.ndarray,
    probs: np.ndarray,
    split: str = "val",
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{dataset}_seeds_11-23-37-51-67_{method}_seed_{seed}.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            ("dataset", "graph", "seed", "evaluation_split", "record_id", "patient_id", "y_true", "y_pred")
            + tuple(f"prob_{i}" for i in range(probs.shape[1]))
        )
        for rid, pid, y, p in zip(record_ids, patient_ids, labels, probs):
            w.writerow(
                (dataset, method, seed, split, str(rid), str(pid), int(y), int(np.argmax(p)))
                + tuple(float(v) for v in p)
            )
    return path


def load_predictions(pred_dir: Path, dataset: str, method: str, seeds=SEEDS) -> dict[int, dict[str, dict[str, Any]]]:
    runs: dict[int, dict[str, dict[str, Any]]] = {}
    for seed in seeds:
        path = pred_dir / f"{dataset}_seeds_11-23-37-51-67_{method}_seed_{seed}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Prediction file not found: {path}")
        with path.open("r", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        runs[seed] = {r["record_id"]: r for r in rows}
    return runs


def summarize_runs(runs: dict[int, dict[str, dict[str, Any]]], seeds=SEEDS) -> dict[str, Any]:
    per_seed = []
    for s in seeds:
        recs = sorted(runs[s].keys())
        rows = [runs[s][k] for k in recs]
        prob_cols = sorted([k for k in rows[0] if k.startswith("prob_")], key=lambda x: int(x.split("_")[1]))
        y = np.asarray([int(r["y_true"]) for r in rows])
        p = np.asarray([[float(r[c]) for c in prob_cols] for r in rows])
        per_seed.append(compute_metrics(y, p))
    df = pd.DataFrame(per_seed)
    out: dict[str, Any] = {"runs": len(seeds)}
    for m in METRICS:
        out[f"{m}_mean"] = float(df[m].mean())
        out[f"{m}_sd"] = float(df[m].std(ddof=1))
    return out


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return adj.tolist()


def paired_patient_stats(
    proposed_runs: dict[int, dict[str, dict[str, Any]]],
    baseline_runs: dict[int, dict[str, dict[str, Any]]],
    metrics: tuple[str, ...] = METRICS,
    resamples: int = 10000,
    random_seed: int = 2026,
    seeds=SEEDS,
) -> pd.DataFrame:
    records = sorted(proposed_runs[seeds[0]].keys())
    prob_cols = sorted(
        [k for k in proposed_runs[seeds[0]][records[0]] if k.startswith("prob_")],
        key=lambda x: int(x.split("_")[1]),
    )
    y = np.asarray([int(proposed_runs[seeds[0]][r]["y_true"]) for r in records])
    units = np.asarray([str(proposed_runs[seeds[0]][r]["patient_id"]) for r in records])

    prop_probs = np.asarray(
        [[[float(proposed_runs[s][r][c]) for c in prob_cols] for r in records] for s in seeds]
    )
    base_probs = np.asarray(
        [[[float(baseline_runs[s][r][c]) for c in prob_cols] for r in records] for s in seeds]
    )
    # Sanity verify identical labels & patient IDs
    y_base = np.asarray([int(baseline_runs[seeds[0]][r]["y_true"]) for r in records])
    if not np.array_equal(y, y_base):
        raise ValueError("y_true mismatch between proposed and baseline!")

    groups = [np.flatnonzero(units == u) for u in np.unique(units)]
    n_groups = len(groups)
    n_seeds, n_rec, n_cls = prop_probs.shape
    rng = np.random.default_rng(random_seed)

    # Precompute integer predictions for fast vectorized accuracy/precision/recall/F1
    prop_preds = prop_probs.argmax(axis=2)  # [S, N]
    base_preds = base_probs.argmax(axis=2)  # [S, N]

    def fast_clf_metric(metric: str, labels: np.ndarray, preds_s: np.ndarray) -> float:
        # preds_s: [S, M], labels: [M]
        if metric == "accuracy":
            return float((preds_s == labels[None, :]).mean())
        total = 0.0
        for c in range(n_cls):
            yt = labels[None, :] == c
            yp = preds_s == c
            tp = (yt & yp).sum(axis=1).astype(np.float64)
            fp = ((~yt) & yp).sum(axis=1).astype(np.float64)
            fn = (yt & (~yp)).sum(axis=1).astype(np.float64)
            if metric == "precision":
                val = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
            elif metric == "recall":
                val = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
            else:  # f1
                denom = 2.0 * tp + fp + fn
                val = np.divide(2.0 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
            total += val.mean()
        return float(total / n_cls)

    def fast_ovr_auc(labels: np.ndarray, probs_s: np.ndarray) -> float:
        # Fast rank-based macro OvR AUC across S seeds
        total = 0.0
        for c in range(n_cls):
            pos = labels == c
            n_pos = int(pos.sum())
            n_neg = len(labels) - n_pos
            if n_pos == 0 or n_neg == 0:
                return float("nan")
            scores = probs_s[:, :, c]  # [S, M]
            # Vectorized average ranks via argsort
            order = np.argsort(scores, axis=1)
            ranks = np.empty_like(order, dtype=np.float64)
            row_idx = np.arange(n_seeds)[:, None]
            ranks[row_idx, order] = np.arange(1, len(labels) + 1, dtype=np.float64)[None, :]
            pos_rank_sum = ranks[:, pos].sum(axis=1)
            aucs = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
            total += float(aucs.mean())
        return total / n_cls

    def diff_fn(metric: str, idx: np.ndarray, left_p: np.ndarray, right_p: np.ndarray,
                left_pr: np.ndarray, right_pr: np.ndarray) -> float:
        yl = y[idx]
        if metric == "auc":
            return fast_ovr_auc(yl, left_p[:, idx]) - fast_ovr_auc(yl, right_p[:, idx])
        return fast_clf_metric(metric, yl, left_pr[:, idx]) - fast_clf_metric(metric, yl, right_pr[:, idx])

    all_idx = np.arange(n_rec)
    rows = []
    boot_indices = []
    attempts = 0
    while len(boot_indices) < resamples and attempts < resamples * 5:
        attempts += 1
        chosen = rng.integers(n_groups, size=n_groups)
        idx = np.concatenate([groups[g] for g in chosen])
        if len(np.unique(y[idx])) == n_cls:
            boot_indices.append(idx)

    perm_swaps = rng.integers(2, size=(resamples, n_groups)).astype(bool)
    # Map each record to its patient group index for instant O(N) permutation mask
    rec_to_group = np.empty(n_rec, dtype=np.int64)
    for g_i, g_idx in enumerate(groups):
        rec_to_group[g_idx] = g_i

    for metric in metrics:
        obs = diff_fn(metric, all_idx, prop_probs, base_probs, prop_preds, base_preds)
        boots = np.asarray([diff_fn(metric, idx, prop_probs, base_probs, prop_preds, base_preds) for idx in boot_indices])
        ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))

        extreme = 0
        for r_i in range(resamples):
            swap_mask = perm_swaps[r_i, rec_to_group]
            if metric == "auc":
                left = np.where(swap_mask[None, :, None], base_probs, prop_probs)
                right = np.where(swap_mask[None, :, None], prop_probs, base_probs)
                d = fast_ovr_auc(y, left) - fast_ovr_auc(y, right)
            else:
                left_pr = np.where(swap_mask[None, :], base_preds, prop_preds)
                right_pr = np.where(swap_mask[None, :], prop_preds, base_preds)
                d = fast_clf_metric(metric, y, left_pr) - fast_clf_metric(metric, y, right_pr)
            if abs(d) >= abs(obs) - 1e-12:
                extreme += 1
        pval = (extreme + 1.0) / (resamples + 1.0)
        rows.append(
            {
                "metric": metric,
                "delta": obs,
                "ci_low": ci_lo,
                "ci_high": ci_hi,
                "p_value": pval,
                "n_patients": n_groups,
                "n_records": n_rec,
            }
        )

    df = pd.DataFrame(rows)
    df["p_holm"] = holm_adjust(df["p_value"].tolist())
    df["significant_05"] = df["p_value"] < 0.05
    df["significant_holm_05"] = df["p_holm"] < 0.05
    return df


def log_efficiency_record(log_path: Path, record: dict[str, Any]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = dict(record)
    record.setdefault("timestamp", time.strftime("%Y-%m-%dT%H:%M:%S"))
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
