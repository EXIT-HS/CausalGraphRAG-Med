"""Step 3: Build the Causal Vascular-Metabolic-Neuroimmune GraphRAG Index.
1. Merges PrimeKG-derived DemRKG heterogeneous subgraphs (4 cohorts, 12-col schema)
   with EuropePMC LLM-extracted directed causal triples + exclusionary evidence edges.
2. Runs Leiden hierarchical community detection (Level-0 macro & Level-1 fine).
3. Generates LLM Global Community Mechanism Summaries (gpt-4o-mini) with audited token logs.
4. Builds Text-Attributed Entity & Community vector indices (text-embedding-3-small)
   for local multi-hop causal retrieval, global GraphRAG retrieval, and Graph-LLM encoding.
"""
from __future__ import annotations


import os
import json
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import igraph as ig
import leidenalg
import networkx as nx
import numpy as np
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.llm_client import AuditedLLMClient

AD_KG_ROOT = Path(os.environ.get("AD_KG_ROOT", "./data/external/DemRKGL_KG"))
PUBMED_TRIPLES = PROJECT_ROOT / "data" / "processed" / "causal_kg" / "pubmed_causal_triples.jsonl"
OUT_DIR = PROJECT_ROOT / "data" / "processed" / "graphrag_index"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_PATH = OUT_DIR / "community_summary_cache.jsonl"

# Canonical normalization map to bridge EuropePMC literature entities with PrimeKG nodes
CANONICAL_ALIASES = {
    "alzheimer's disease": "Alzheimer disease",
    "alzheimer disease": "Alzheimer disease",
    "ad": "Alzheimer disease",
    "parkinson's disease": "Parkinson disease",
    "parkinson disease": "Parkinson disease",
    "pd": "Parkinson disease",
    "mild cognitive impairment": "Cognitive impairment",
    "mci": "Cognitive impairment",
    "cognitive decline": "Cognitive impairment",
    "cognitive impairment": "Cognitive impairment",
    "dementia": "Dementia",
    "hypertension": "hypertension",
    "high blood pressure": "hypertension",
    "elevated blood pressure": "hypertension",
    "arterial hypertension": "hypertension",
    "type 2 diabetes": "type 2 diabetes mellitus",
    "type 2 diabetes mellitus": "type 2 diabetes mellitus",
    "t2dm": "type 2 diabetes mellitus",
    "diabetes mellitus": "type 2 diabetes mellitus",
    "diabetes": "type 2 diabetes mellitus",
    "hyperglycemia": "hyperglycemia",
    "insulin resistance": "insulin resistance",
    "hypercholesterolemia": "Hypercholesterolemia",
    "hyperlipidemia": "hyperlipidemia",
    "dyslipidemia": "hyperlipidemia",
    "neuroinflammation": "neuroinflammatory response",
    "neuroinflammatory response": "neuroinflammatory response",
    "microglia activation": "microglial cell activation",
    "microglial activation": "microglial cell activation",
    "microglial cell activation": "microglial cell activation",
    "microglia": "microglial cell activation",
    "blood-brain barrier breakdown": "blood-brain barrier dysfunction",
    "blood-brain barrier disruption": "blood-brain barrier dysfunction",
    "bbb breakdown": "blood-brain barrier dysfunction",
    "bbb disruption": "blood-brain barrier dysfunction",
    "il-6": "IL6",
    "interleukin-6": "IL6",
    "tnf-alpha": "TNF",
    "tnf-α": "TNF",
    "tumor necrosis factor-alpha": "TNF",
    "il-1beta": "IL1B",
    "il-1β": "IL1B",
    "interleukin-1beta": "IL1B",
    "apoe4": "APOE",
    "apoe ε4": "APOE",
    "apoe": "APOE",
    "trem2": "TREM2",
    "gfap": "GFAP",
    "tau": "MAPT",
    "tau pathology": "MAPT",
    "amyloid-beta": "APP",
    "amyloid beta": "APP",
    "aβ": "APP",
    "alpha-synuclein": "SNCA",
    "α-synuclein": "SNCA",
    "lrrk2": "LRRK2",
    "gba": "GBA",
    "nlrp3": "NLRP3",
    "stroke": "Ischemic stroke",
    "ischemic stroke": "Ischemic stroke",
    "cerebral infarction": "cerebral infarction",
    "swedd": "SWEDD_no_dopaminergic_deficit",
}

# Curated high-confidence exclusionary / negative medical constraints to address Task 4 conflict findings
EXCLUSIONARY_TRIPLES = [
    ("intact_cognition_normal_mmse_moca", "phenotype", "EXCLUDES_PATHOLOGY", "Alzheimer disease", "disease", -1, 0.95,
     "Preserved global cognition (normal MMSE/MoCA and CDR=0) provides strong exclusionary evidence against clinical Alzheimer dementia."),
    ("intact_cognition_normal_mmse_moca", "phenotype", "EXCLUDES_PATHOLOGY", "Dementia", "disease", -1, 0.95,
     "Normal functional independence (FAQ=0) and normal CDR=0 exclude overt dementia syndromes."),
    ("absence_of_neuropsychiatric_burden", "phenotype", "EXCLUDES_PATHOLOGY", "Alzheimer disease", "disease", -1, 0.85,
     "Zero NPI-Q behavioral/neuropsychiatric symptoms reduce likelihood of moderate-to-advanced neurodegenerative progression."),
    ("SWEDD_no_dopaminergic_deficit", "phenotype", "EXCLUDES_PATHOLOGY", "Parkinson disease", "disease", -1, 0.95,
     "Scans without evidence of dopaminergic deficit (SWEDD) exhibit tremor/motor mimics without nigrostriatal dopaminergic degeneration typical of true PD."),
    ("isolated_vascular_risk_without_cognitive_deficit", "risk_factor", "EXCLUDES_PATHOLOGY", "Dementia", "disease", -1, 0.88,
     "Controlled or isolated hypertension/hypercholesterolemia in cognitively intact older adults does not imply active dementia without neuroinflammatory/cognitive cascade."),
    ("hypertension", "disease", "CAUSES", "blood-brain barrier dysfunction", "biological_process", 1, 0.92,
     "Chronic hypertension induces cerebral microvascular endothelial stress and blood-brain barrier breakdown."),
    ("blood-brain barrier dysfunction", "biological_process", "ACTIVATES", "microglial cell activation", "biological_process", 1, 0.92,
     "BBB leakage permits peripheral immune mediators into brain parenchyma, activating resident microglia."),
    ("type 2 diabetes mellitus", "disease", "CAUSES", "insulin resistance", "biological_process", 1, 0.94,
     "Type 2 diabetes drives systemic and central brain insulin resistance impairing neuronal glucose homeostasis."),
    ("insulin resistance", "biological_process", "EXACERBATES", "neuroinflammatory response", "biological_process", 1, 0.90,
     "Brain insulin resistance amplifies NF-kB signaling, pro-inflammatory cytokines (IL6, TNF), and tau hyperphosphorylation."),
    ("Hypercholesterolemia", "disease", "EXACERBATES", "neuroinflammatory response", "biological_process", 1, 0.90,
     "Dysregulated brain cholesterol metabolism interacts with APOE and TREM2 to drive neuroinflammation and amyloid-beta accumulation."),
    ("microglial cell activation", "biological_process", "MEDIATES", "neuroinflammatory response", "biological_process", 1, 0.95,
     "Chronic microglial activation releases IL6, TNF, and IL1B, accelerating synaptic loss and neurodegeneration."),
    ("neuroinflammatory response", "biological_process", "EXACERBATES", "Alzheimer disease", "disease", 1, 0.95,
     "Sustained neuroinflammation links vascular-metabolic injury to amyloid/tau cascade and cognitive decline."),
    ("neuroinflammatory response", "biological_process", "EXACERBATES", "Parkinson disease", "disease", 1, 0.92,
     "Nigrostriatal microglial neuroinflammation accelerates dopaminergic neuronal loss in Parkinson disease."),
]


def canon(name: str) -> str:
    s = re.sub(r"\s+", " ", str(name).strip())
    low = s.lower()
    return CANONICAL_ALIASES.get(low, s)


def main() -> int:
    t0 = time.time()
    print("=== [1/5] Loading 4-cohort PrimeKG DemRKG subgraphs ===", flush=True)
    node_types: dict[str, str] = {}
    node_sources: dict[str, set[str]] = defaultdict(set)
    node_cohorts: dict[str, set[str]] = defaultdict(set)
    edges_map: dict[tuple[str, str, str], dict[str, Any]] = {}

    primekg_edge_count = 0
    for cohort in ("ADNI", "AIBL", "NACC", "PPMI"):
        sub_path = AD_KG_ROOT / cohort / f"{cohort}_DementiaHKG_PrimeKG_Sub.csv"
        df = pd.read_csv(sub_path)
        primekg_edge_count += len(df)
        for row in df.itertuples(index=False):
            h = canon(row.x_name)
            t = canon(row.y_name)
            rel = str(row.relation).strip()
            if not h or not t or h == t:
                continue
            node_types.setdefault(h, str(row.x_type))
            node_types.setdefault(t, str(row.y_type))
            node_sources[h].add(f"PrimeKG:{row.x_source}")
            node_sources[t].add(f"PrimeKG:{row.y_source}")
            node_cohorts[h].add(cohort)
            node_cohorts[t].add(cohort)
            key = (h, rel, t)
            if key not in edges_map:
                edges_map[key] = {
                    "head": h,
                    "relation": rel,
                    "tail": t,
                    "origin": "PrimeKG",
                    "direction_sign": 1,
                    "weight": 1.0,
                    "mechanism_note": "",
                    "cohorts": [cohort],
                }
            else:
                if cohort not in edges_map[key]["cohorts"]:
                    edges_map[key]["cohorts"].append(cohort)

    print(f"  PrimeKG subgraphs loaded: {primekg_edge_count} raw rows -> {len(edges_map)} unique edges, {len(node_types)} nodes", flush=True)

    print("=== [2/5] Merging EuropePMC directed causal triples + exclusionary constraints ===", flush=True)
    pubmed_added = 0
    entity_mech_notes: dict[str, list[str]] = defaultdict(list)

    if PUBMED_TRIPLES.is_file():
        with PUBMED_TRIPLES.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                h = canon(rec["head"])
                t = canon(rec["tail"])
                rel = str(rec["relation"]).strip().upper()
                if not h or not t or h == t:
                    continue
                node_types.setdefault(h, str(rec.get("head_type", "risk_factor")))
                node_types.setdefault(t, str(rec.get("tail_type", "disease")))
                node_sources[h].add("EuropePMC_Causal")
                node_sources[t].add("EuropePMC_Causal")
                note = str(rec.get("mechanism_note", "")).strip()
                sign = int(rec.get("direction_sign", 1))
                conf = float(rec.get("confidence", 0.85))
                cited = int(rec.get("cited_by_count", 0))
                # Weight causal literature edges strongly by confidence and citation support
                w = 1.5 + conf + 0.15 * np.log1p(max(0, cited))
                key = (h, f"CAUSAL_{rel}", t)
                if key not in edges_map:
                    edges_map[key] = {
                        "head": h,
                        "relation": f"CAUSAL_{rel}",
                        "tail": t,
                        "origin": "EuropePMC_Causal",
                        "direction_sign": sign,
                        "weight": float(round(w, 3)),
                        "mechanism_note": note,
                        "pmid": str(rec.get("pmid", "")),
                        "domain_axis": str(rec.get("domain_axis", "")),
                        "cohorts": ["ALL"],
                    }
                    pubmed_added += 1
                else:
                    edges_map[key]["weight"] = float(round(edges_map[key]["weight"] + 0.5, 3))
                if note:
                    if len(entity_mech_notes[h]) < 4:
                        entity_mech_notes[h].append(f"{h} --[{rel}]--> {t}: {note}")
                    if len(entity_mech_notes[t]) < 4:
                        entity_mech_notes[t].append(f"{h} --[{rel}]--> {t}: {note}")

    excl_added = 0
    for h, ht, rel, t, tt, sign, conf, note in EXCLUSIONARY_TRIPLES:
        h, t = canon(h), canon(t)
        node_types.setdefault(h, ht)
        node_types.setdefault(t, tt)
        node_sources[h].add("Curated_Causal_Constraint")
        node_sources[t].add("Curated_Causal_Constraint")
        key = (h, f"CAUSAL_{rel}", t)
        edges_map[key] = {
            "head": h,
            "relation": f"CAUSAL_{rel}",
            "tail": t,
            "origin": "Curated_Causal_Constraint",
            "direction_sign": sign,
            "weight": 3.0,
            "mechanism_note": note,
            "domain_axis": "curated_causal_bridge",
            "cohorts": ["ALL"],
        }
        entity_mech_notes[h].append(f"{h} --[{rel}]--> {t}: {note}")
        entity_mech_notes[t].append(f"{h} --[{rel}]--> {t}: {note}")
        excl_added += 1

    print(
        f"  Added {pubmed_added} EuropePMC directed causal edges + {excl_added} curated causal/exclusionary edges "
        f"-> Unified CausalMedKG: {len(node_types)} nodes, {len(edges_map)} edges",
        flush=True,
    )

    # Save unified edges CSV & nodes JSON
    edges_list = list(edges_map.values())
    edges_df = pd.DataFrame(edges_list)
    edges_df.to_csv(OUT_DIR / "causal_medkg_edges.csv", index=False, encoding="utf-8")

    print("=== [3/5] Running Leiden Hierarchical Community Detection ===", flush=True)
    nodes_sorted = sorted(node_types.keys())
    node2idx = {n: i for i, n in enumerate(nodes_sorted)}

    # Build undirected weighted igraph for Leiden (aggregating parallel edges)
    pair_weights: dict[tuple[int, int], float] = defaultdict(float)
    G_dir = nx.DiGraph()
    for n in nodes_sorted:
        G_dir.add_node(n, entity_type=node_types[n], sources=sorted(node_sources[n]))
    for e in edges_list:
        u, v = node2idx[e["head"]], node2idx[e["tail"]]
        if u > v:
            u, v = v, u
        pair_weights[(u, v)] += float(e["weight"])
        G_dir.add_edge(
            e["head"],
            e["tail"],
            relation=e["relation"],
            origin=e["origin"],
            direction_sign=int(e["direction_sign"]),
            weight=float(e["weight"]),
            mechanism_note=str(e.get("mechanism_note", "")),
        )

    ig_edges = list(pair_weights.keys())
    ig_weights = [pair_weights[k] for k in ig_edges]
    g_ig = ig.Graph(n=len(nodes_sorted), edges=ig_edges, directed=False)
    g_ig.es["weight"] = ig_weights

    # Level-0 (macro mechanistic axes) & Level-1 (fine communities)
    part_l0 = leidenalg.find_partition(
        g_ig, leidenalg.RBConfigurationVertexPartition, weights="weight", resolution_parameter=0.5, seed=2026
    )
    part_l1 = leidenalg.find_partition(
        g_ig, leidenalg.RBConfigurationVertexPartition, weights="weight", resolution_parameter=1.5, seed=2026
    )

    comm_l0 = {nodes_sorted[i]: int(part_l0.membership[i]) for i in range(len(nodes_sorted))}
    comm_l1 = {nodes_sorted[i]: int(part_l1.membership[i]) for i in range(len(nodes_sorted))}

    l0_members: dict[int, list[str]] = defaultdict(list)
    l1_members: dict[int, list[str]] = defaultdict(list)
    for n in nodes_sorted:
        l0_members[comm_l0[n]].append(n)
        l1_members[comm_l1[n]].append(n)

    print(
        f"  Leiden L0: {len(l0_members)} macro communities (modularity={part_l0.modularity:.4f}) | "
        f"Leiden L1: {len(l1_members)} fine communities (modularity={part_l1.modularity:.4f})",
        flush=True,
    )

    # Select informative communities to summarize with LLM:
    # All L0 communities with size >= 8 + top causal L1 communities with causal edges or size >= 15 (capped around 90 total for crisp focus)
    comm_candidates: list[tuple[str, int, list[str]]] = []
    for cid, mems in sorted(l0_members.items(), key=lambda kv: -len(kv[1])):
        if len(mems) >= 5:
            comm_candidates.append(("L0", cid, mems))
    # Also prioritize L1 communities containing causal literature edges
    l1_scored = []
    for cid, mems in l1_members.items():
        if len(mems) < 5:
            continue
        mset = set(mems)
        causal_cnt = sum(1 for e in edges_list if e["origin"] != "PrimeKG" and e["head"] in mset and e["tail"] in mset)
        l1_scored.append((causal_cnt, len(mems), cid, mems))
    l1_scored.sort(key=lambda x: (-x[0], -x[1]))
    for causal_cnt, sz, cid, mems in l1_scored[:60]:
        comm_candidates.append(("L1", cid, mems))

    print(f"=== [4/5] Generating LLM Global GraphRAG Community Summaries ({len(comm_candidates)} communities) ===", flush=True)
    client = AuditedLLMClient(cache_path=CACHE_PATH)

    COMM_SYSTEM = """You are a biomedical GraphRAG synthesizer. Given a community of biomedical entities and their internal PrimeKG + causal literature relations, synthesize a concise, clinically actionable Global Community Report in strict JSON:
{
  "title": "Short mechanistic theme title (<=10 words)",
  "axis": "vascular_bp | metabolic_glucose | lipid_apoe | neuroimmune_inflammation | amyloid_tau | parkinson_dopaminergic | clinical_phenotype | general_neurobiology",
  "summary": "2-3 sentences summarizing the biological/causal mechanisms, key hub genes/phenotypes, and relevance to AD/MCI/PD/SWEDD diagnosis.",
  "key_entities": ["up to 8 most central entities"],
  "causal_chains": ["up to 3 concise A -> B -> C causal chains supported by the community"]
}"""

    def summarize_comm(level: str, cid: int, mems: list[str], model: str = "gpt-4o-mini") -> dict[str, Any]:
        mset = set(mems)
        deg = sorted(mems, key=lambda n: -(G_dir.in_degree(n) + G_dir.out_degree(n)))
        top_nodes = [f"{n} ({node_types[n]})" for n in deg[:20]]
        internal_causal = [
            e for e in edges_list if e["origin"] != "PrimeKG" and e["head"] in mset and e["tail"] in mset
        ]
        internal_prime = [
            e for e in edges_list if e["origin"] == "PrimeKG" and e["head"] in mset and e["tail"] in mset
        ]
        causal_lines = [
            f"- {e['head']} --[{e['relation']}]--> {e['tail']} ({e.get('mechanism_note', '')[:120]})"
            for e in sorted(internal_causal, key=lambda x: -x["weight"])[:15]
        ]
        prime_lines = [
            f"- {e['head']} --[{e['relation']}]--> {e['tail']}"
            for e in internal_prime[:15]
        ]
        user_prompt = (
            f"Community: {level}_C{cid} (size={len(mems)}, causal_edges={len(internal_causal)}, primekg_edges={len(internal_prime)})\n"
            f"Top Hub Entities: {', '.join(top_nodes)}\n"
            f"Causal Literature Edges:\n" + ("\n".join(causal_lines) if causal_lines else "(none)") + "\n"
            f"PrimeKG Structural Edges:\n" + ("\n".join(prime_lines) if prime_lines else "(none)")
        )
        res = client.chat_json(
            tag=f"graphrag_community_{level}",
            model=model,
            system_prompt=COMM_SYSTEM,
            user_prompt=user_prompt,
            cache_key=f"comm_summary:{model}:{level}_{cid}",
            temperature=0.0,
            max_tokens=420,
        )
        parsed = res.get("parsed", {})
        return {
            "community_id": f"{level}_C{cid}",
            "level": level,
            "raw_cid": cid,
            "size": len(mems),
            "causal_edge_count": len(internal_causal),
            "primekg_edge_count": len(internal_prime),
            "top_entities": deg[:15],
            "title": parsed.get("title", f"Community {level}_{cid}"),
            "axis": parsed.get("axis", "general_neurobiology"),
            "summary": parsed.get("summary", ""),
            "causal_chains": parsed.get("causal_chains", []),
        }

    community_reports: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(summarize_comm, lvl, cid, mems, "gpt-4o-mini") for lvl, cid, mems in comm_candidates]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Summarizing communities"):
            community_reports.append(fut.result())

    community_reports.sort(key=lambda x: (x["level"], -x["causal_edge_count"], -x["size"]))
    (OUT_DIR / "community_reports.json").write_text(
        json.dumps(community_reports, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("=== [5/5] Building Text-Attributed Entity & Community Embeddings (text-embedding-3-small) ===", flush=True)
    # Build rich textual profile for every node in CausalMedKG (for Graph-LLM text-attributed node init!)
    node_records = []
    node_texts = []
    l0_title_map = {r["raw_cid"]: r["title"] for r in community_reports if r["level"] == "L0"}
    l1_title_map = {r["raw_cid"]: r["title"] for r in community_reports if r["level"] == "L1"}

    for n in nodes_sorted:
        ntype = node_types[n]
        c0, c1 = comm_l0[n], comm_l1[n]
        out_nbrs = [(v, G_dir[n][v]["relation"]) for v in list(G_dir.successors(n))[:8]]
        in_nbrs = [(u, G_dir[u][n]["relation"]) for u in list(G_dir.predecessors(n))[:6]]
        rel_str = "; ".join([f"{r}->{v}" for v, r in out_nbrs] + [f"{u}-{r}" for u, r in in_nbrs])
        notes = " ".join(entity_mech_notes.get(n, [])[:2])
        theme = l1_title_map.get(c1, l0_title_map.get(c0, ""))
        txt = f"{n} ({ntype}). Theme: {theme}. Relations: {rel_str}."
        if notes:
            txt += f" Mechanism: {notes[:320]}"
        node_records.append(
            {
                "id": node2idx[n],
                "name": n,
                "type": ntype,
                "sources": sorted(node_sources[n]),
                "cohorts": sorted(node_cohorts[n]),
                "comm_l0": c0,
                "comm_l1": c1,
                "degree": int(G_dir.in_degree(n) + G_dir.out_degree(n)),
                "text": txt[:600],
            }
        )
        node_texts.append(txt[:600])

    # Embed all community summaries
    comm_texts = [
        f"{r['title']} [{r['axis']}]. {r['summary']} Key chains: {'; '.join(r.get('causal_chains', []))}"
        for r in community_reports
    ]
    comm_embs = np.asarray(
        client.embed_batch(comm_texts, model="text-embedding-3-small", tag="embed_communities", batch_size=64),
        dtype=np.float32,
    )
    np.save(OUT_DIR / "community_embeddings.npy", comm_embs)

    # Embed all unified CausalMedKG entities (around ~10K nodes -> ~$0.02 total!)
    ent_emb_path = OUT_DIR / "entity_text_embeddings.npy"
    if not ent_emb_path.is_file():
        ent_embs = np.asarray(
            client.embed_batch(node_texts, model="text-embedding-3-small", tag="embed_entities", batch_size=256),
            dtype=np.float32,
        )
        np.save(ent_emb_path, ent_embs)
    else:
        ent_embs = np.load(ent_emb_path)

    (OUT_DIR / "entity_metadata.json").write_text(json.dumps(node_records, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "entity2id.json").write_text(json.dumps(node2idx, ensure_ascii=False), encoding="utf-8")

    # Save index summary stats for report & visualization
    origin_counts = Counter(e["origin"] for e in edges_list)
    type_counts = Counter(node_types.values())
    axis_counts = Counter(r["axis"] for r in community_reports)
    summary = {
        "total_nodes": len(nodes_sorted),
        "total_edges": len(edges_list),
        "edges_by_origin": dict(origin_counts),
        "nodes_by_type": dict(type_counts),
        "leiden_l0_communities": len(l0_members),
        "leiden_l0_modularity": round(float(part_l0.modularity), 4),
        "leiden_l1_communities": len(l1_members),
        "leiden_l1_modularity": round(float(part_l1.modularity), 4),
        "summarized_communities": len(community_reports),
        "communities_by_axis": dict(axis_counts),
        "entity_embedding_shape": list(ent_embs.shape),
        "community_embedding_shape": list(comm_embs.shape),
        "elapsed_sec": round(time.time() - t0, 1),
        "cumulative_api_spend_usd": round(client.total_spend_usd, 4),
    }
    (OUT_DIR / "graphrag_index_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== CausalMedKG GraphRAG Index Built Successfully ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
