"""Step 4: Run the LangGraph Causal GraphRAG Agent across cohorts with concurrent execution,
persistent JSONL caching, full token/latency/cost auditing, and dense reasoning embeddings.
Supports multiple OpenAI LLM tiers (gpt-4o-mini, gpt-4.1-mini, gpt-4o) for the
efficiency-performance Pareto bubble chart required by the assignment specification.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent.causal_graph_agent import (
    CausalGraphRAGRetriever,
    build_langgraph_agent,
)
from src.utils.llm_client import AuditedLLMClient

CACHE_DIR = PROJECT_ROOT / "data" / "processed" / "cohort_cache"
INDEX_DIR = PROJECT_ROOT / "data" / "processed" / "graphrag_index"
OUT_DIR = PROJECT_ROOT / "data" / "processed" / "agent_cache"
OUT_DIR.mkdir(parents=True, exist_ok=True)

AXIS_KEYS = (
    "vascular_bp_risk",
    "metabolic_glucose_risk",
    "lipid_apoe_risk",
    "neuroimmune_inflammation_risk",
    "neurodegenerative_burden",
    "exclusionary_protective_strength",
)


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
        return max(0.0, min(1.0, v)) if np.isfinite(v) else default
    except Exception:
        return default


def parse_agent_output_to_vectors(
    dataset: str,
    state_out: dict[str, Any],
    entity2id: dict[str, int],
    max_seq_len: int = 16,
) -> dict[str, Any]:
    parsed = state_out.get("llm_result", {}).get("parsed", {})
    axis = parsed.get("axis_scores", {}) if isinstance(parsed.get("axis_scores"), dict) else {}
    axis_vec = [_safe_float(axis.get(k), 0.0) for k in AXIS_KEYS]
    conflict = _safe_float(parsed.get("conflict_score"), 0.0)

    priors_raw = parsed.get("stage_priors", {}) if isinstance(parsed.get("stage_priors"), dict) else {}
    if dataset == "PPMI":
        # Label order in PPMI: 0=PD, 1=Control, 2=SWEDD, 3=Prodromal
        p_vec = [
            _safe_float(priors_raw.get("PD"), 0.25),
            _safe_float(priors_raw.get("Control"), 0.25),
            _safe_float(priors_raw.get("SWEDD"), 0.25),
            _safe_float(priors_raw.get("Prodromal"), 0.25),
        ]
    else:
        # Label order in ADNI/AIBL/NACC: 0=NC, 1=MCI, 2=AD
        p_vec = [
            _safe_float(priors_raw.get("NC"), 0.34),
            _safe_float(priors_raw.get("MCI"), 0.33),
            _safe_float(priors_raw.get("AD"), 0.33),
        ]
    s = sum(p_vec)
    p_vec = [v / s for v in p_vec] if s > 1e-6 else [1.0 / len(p_vec)] * len(p_vec)

    # Combine retrieved causal path entities + LLM selected entities + exclusionary seeds
    prof = state_out.get("profile", {})
    pos_paths = state_out.get("pos_paths", [])
    excl_paths = state_out.get("excl_paths", [])
    llm_ents = parsed.get("selected_entities", [])
    if not isinstance(llm_ents, list):
        llm_ents = []

    ent_ids: list[int] = []
    ent_signs: list[float] = []
    seen: set[int] = set()

    # 1. Exclusionary seeds first if present (sign = -1.0)
    for n in prof.get("excl_seeds", []):
        if n in entity2id and entity2id[n] not in seen:
            seen.add(entity2id[n])
            ent_ids.append(entity2id[n])
            ent_signs.append(-1.0)
    for p in excl_paths:
        for n in p.get("nodes", []):
            if n in entity2id and entity2id[n] not in seen:
                seen.add(entity2id[n])
                ent_ids.append(entity2id[n])
                ent_signs.append(-1.0)

    # 2. LLM-selected causal entities + positive path entities (sign = +1.0)
    for n in llm_ents + prof.get("pos_seeds", []):
        n = str(n).strip()
        if n in entity2id and entity2id[n] not in seen:
            seen.add(entity2id[n])
            ent_ids.append(entity2id[n])
            ent_signs.append(1.0)
    for p in pos_paths:
        for n in p.get("nodes", []):
            if n in entity2id and entity2id[n] not in seen:
                seen.add(entity2id[n])
                ent_ids.append(entity2id[n])
                ent_signs.append(float(p.get("sign", 1)))

    # Pad/truncate to max_seq_len
    pad_mask = [False] * min(len(ent_ids), max_seq_len) + [True] * max(0, max_seq_len - len(ent_ids))
    ent_ids = (ent_ids[:max_seq_len]) + [0] * max(0, max_seq_len - len(ent_ids))
    ent_signs = (ent_signs[:max_seq_len]) + [0.0] * max(0, max_seq_len - len(ent_signs))
    if all(pad_mask):
        pad_mask[0] = False

    summary_text = str(parsed.get("causal_chain_summary", "")).strip()
    if not summary_text:
        summary_text = prof.get("facts_text", "No active causal summary.")[:300]

    llm_rec = state_out.get("llm_result", {})
    n_pos_paths = len(pos_paths)
    n_excl_paths = len(excl_paths)
    n_ni_bridges = sum(1 for p in pos_paths if p.get("has_neuroimmune_bridge"))

    # Structured scalar feature vector (dim = 6 axes + 1 conflict + 3 path stats + C stage priors)
    scalar_feat = axis_vec + [
        conflict,
        min(1.0, n_pos_paths / 6.0),
        min(1.0, n_excl_paths / 4.0),
        min(1.0, n_ni_bridges / 4.0),
    ] + p_vec

    return {
        "record_id": state_out["record"]["record_id"],
        "patient_id": state_out["record"]["patient_id"],
        "split": state_out["record"]["split"],
        "scalar_feat": scalar_feat,
        "conflict_score": conflict,
        "axis_scores": dict(zip(AXIS_KEYS, axis_vec)),
        "stage_priors": p_vec,
        "ent_ids": ent_ids,
        "ent_signs": ent_signs,
        "pad_mask": pad_mask,
        "community_vec": state_out["community_vec"],
        "causal_chain_summary": summary_text,
        "pos_paths": pos_paths[:4],
        "excl_paths": excl_paths[:3],
        "reflected": bool(state_out.get("reflected", False)),
        "prompt_tokens": int(llm_rec.get("prompt_tokens", 0)),
        "completion_tokens": int(llm_rec.get("completion_tokens", 0)),
        "latency_ms": float(llm_rec.get("latency_ms", 0.0)),
        "cost_usd": float(llm_rec.get("cost_usd", 0.0)),
    }


def run_cohort_agent(
    dataset: str,
    model: str,
    retriever: CausalGraphRAGRetriever,
    enable_reflection: bool = True,
    max_workers: int = 16,
    split_filter: str | None = None,
) -> None:
    tag = f"{dataset}_{model.replace('.', '_')}{'_valonly' if split_filter else ''}"
    out_npz = OUT_DIR / f"{tag}_agent_features.npz"
    out_jsonl = OUT_DIR / f"{tag}_agent_reports.jsonl"
    llm_cache = OUT_DIR / f"llm_cache_{dataset}_{model.replace('.', '_')}.jsonl"

    records = json.loads((CACHE_DIR / f"{dataset}_clinical_records.json").read_text(encoding="utf-8"))
    if split_filter:
        run_indices = [i for i, r in enumerate(records) if r["split"] == split_filter]
    else:
        run_indices = list(range(len(records)))

    print(
        f"\n=== Running LangGraph Causal Agent | cohort={dataset} | model={model} | "
        f"n={len(run_indices)} | reflect={enable_reflection} ===",
        flush=True,
    )
    t0 = time.time()
    client = AuditedLLMClient(cache_path=llm_cache)
    agent = build_langgraph_agent(retriever, client)

    results_by_idx: dict[int, dict[str, Any]] = {}

    def _run_one(idx: int) -> tuple[int, dict[str, Any]]:
        rec = records[idx]
        state_out = agent.invoke(
            {
                "dataset": dataset,
                "record": rec,
                "model": model,
                "enable_reflection": enable_reflection,
            }
        )
        parsed_pack = parse_agent_output_to_vectors(dataset, state_out, retriever.entity2id, max_seq_len=16)
        return idx, parsed_pack

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_run_one, i) for i in run_indices]
        for fut in tqdm(as_completed(futs), total=len(futs), desc=f"{dataset}/{model}"):
            idx, pack = fut.result()
            results_by_idx[idx] = pack

    ordered = [results_by_idx[i] for i in run_indices]

    # Embed all causal_chain_summary strings using text-embedding-3-small (super fast & ~$0.02!)
    texts = [o["causal_chain_summary"] for o in ordered]
    summary_embs = np.asarray(
        client.embed_batch(texts, model="text-embedding-3-small", tag=f"embed_agent_{dataset}_{model}", batch_size=256),
        dtype=np.float32,
    )

    scalar_feats = np.asarray([o["scalar_feat"] for o in ordered], dtype=np.float32)
    conflict_scores = np.asarray([o["conflict_score"] for o in ordered], dtype=np.float32)
    ent_ids = np.asarray([o["ent_ids"] for o in ordered], dtype=np.int64)
    ent_signs = np.asarray([o["ent_signs"] for o in ordered], dtype=np.float32)
    pad_masks = np.asarray([o["pad_mask"] for o in ordered], dtype=bool)
    comm_vecs = np.asarray([o["community_vec"] for o in ordered], dtype=np.float32)
    reflected_flags = np.asarray([o["reflected"] for o in ordered], dtype=bool)

    np.savez_compressed(
        out_npz,
        indices=np.asarray(run_indices, dtype=np.int64),
        scalar_feats=scalar_feats,
        conflict_scores=conflict_scores,
        ent_ids=ent_ids,
        ent_signs=ent_signs,
        pad_masks=pad_masks,
        comm_vecs=comm_vecs,
        summary_embs=summary_embs,
        reflected_flags=reflected_flags,
    )

    with out_jsonl.open("w", encoding="utf-8") as f:
        for o in ordered:
            light = {k: v for k, v in o.items() if k != "community_vec"}
            f.write(json.dumps(light, ensure_ascii=False) + "\n")

    tot_in = sum(o["prompt_tokens"] for o in ordered)
    tot_out = sum(o["completion_tokens"] for o in ordered)
    mean_lat = float(np.mean([o["latency_ms"] for o in ordered]))
    tot_cost = sum(o["cost_usd"] for o in ordered)
    refl_rate = float(reflected_flags.mean())
    dt = time.time() - t0

    meta = {
        "dataset": dataset,
        "model": model,
        "n_samples": len(ordered),
        "split_filter": split_filter or "ALL",
        "reflection_rate": round(refl_rate, 4),
        "mean_conflict_score": round(float(conflict_scores.mean()), 4),
        "total_prompt_tokens": int(tot_in),
        "total_completion_tokens": int(tot_out),
        "mean_tokens_per_sample": round((tot_in + tot_out) / max(1, len(ordered)), 1),
        "mean_latency_ms": round(mean_lat, 1),
        "total_cost_usd": round(tot_cost, 4),
        "elapsed_sec": round(dt, 1),
        "cumulative_spend_usd": round(client.total_spend_usd, 4),
    }
    (OUT_DIR / f"{tag}_agent_summary.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta, indent=2, ensure_ascii=False), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["PPMI", "AIBL", "ADNI", "NACC"])
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--no-reflect", action="store_true")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--split", default=None, choices=[None, "Train", "Val", "Test"])
    args = parser.parse_args()

    retriever = CausalGraphRAGRetriever(INDEX_DIR)
    for ds in args.datasets:
        run_cohort_agent(
            ds,
            model=args.model,
            retriever=retriever,
            enable_reflection=not args.no_reflect,
            max_workers=args.workers,
            split_filter=args.split,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
