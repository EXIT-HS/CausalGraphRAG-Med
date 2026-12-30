"""Causal GraphRAG Agent (LangGraph state machine):
  1. ClinicalProfileParser: extracts strictly non-label clinical variables (blood pressure,
     blood glucose, blood lipids, APOE, cognitive/motor scales) & positive/exclusionary seeds.
  2. MultiHopCausalRetriever: local 2-3 hop causal path search on CausalMedKG + exclusionary
     constraint lookup + global Leiden community similarity retrieval.
  3. CausalLLMReasoner: OpenAI LLM generates structured mechanistic risk axes, conflict score,
     and concise multi-hop causal explanation (cached & audited).
  4. ConflictReflector: conditional second-pass reflection on high-conflict cases
     (e.g., isolated vascular risk in intact cognition, or SWEDD tremor mimics).
"""
from __future__ import annotations

import json
import math
from collections import deque
from pathlib import Path
from typing import Any, TypedDict

import networkx as nx
import numpy as np
import pandas as pd
from langgraph.graph import END, StateGraph

from src.utils.llm_client import AuditedLLMClient

AD_TARGETS = {"Alzheimer disease", "Dementia", "Cognitive impairment"}
PD_TARGETS = {"Parkinson disease", "SWEDD_no_dopaminergic_deficit"}
MEDIATOR_NODES = {
    "neuroinflammatory response",
    "microglial cell activation",
    "blood-brain barrier dysfunction",
    "insulin resistance",
    "TREM2",
    "IL6",
    "TNF",
    "IL1B",
    "NLRP3",
    "GFAP",
    "APOE",
    "APP",
    "MAPT",
    "SNCA",
    "LRRK2",
    "GBA",
}


def _to_float(v: Any) -> float | None:
    if v is None:
        return None
    s = str(v).strip()
    if not s or s.lower() in {"nan", "none", "null", "na"}:
        return None
    mapping = {
        "yes": 1.0, "no": 0.0, "on": 1.0, "off": 0.0,
        "male": 1.0, "female": 0.0, "m": 1.0, "f": 0.0,
        "normal": 0.0, "slight": 1.0, "mild": 2.0, "moderate": 3.0, "severe": 4.0,
        "stage 0": 0.0, "stage 1": 1.0, "stage 2": 2.0, "stage 3": 3.0, "stage 4": 4.0,
    }
    if s.lower() in mapping:
        return mapping[s.lower()]
    try:
        x = float(s)
        return None if math.isnan(x) else x
    except ValueError:
        return None


def parse_patient_clinical_profile(dataset: str, rec: dict[str, Any]) -> dict[str, Any]:
    """Build strictly non-label clinical summary + positive/exclusionary KG seeds."""
    ehr = rec.get("ehr", {})
    bio = rec.get("bio", {})
    pos_seeds: list[str] = []
    excl_seeds: list[str] = []
    facts: list[str] = []
    vascular_flags: list[str] = []
    metabolic_flags: list[str] = []
    cognitive_flags: list[str] = []

    if dataset in ("NACC", "ADNI", "AIBL"):
        age = _to_float(ehr.get("age"))
        gender = str(ehr.get("gender", "")).strip()
        edu = _to_float(ehr.get("education"))
        apoe = _to_float(bio.get("apoe"))
        if age is not None:
            facts.append(f"Age={age:.1f}")
        if gender:
            facts.append(f"Sex={gender}")
        if edu is not None:
            facts.append(f"Education={edu:.1f}y")
        if apoe is not None:
            facts.append(f"APOE_e4_alleles={apoe:.0f}")
            if apoe >= 1:
                pos_seeds.append("APOE")
                metabolic_flags.append(f"APOE_e4={int(apoe)}")

        # Vascular & Blood Pressure
        if _to_float(ehr.get("his_HYPERTEN")) == 1.0:
            pos_seeds.append("hypertension")
            vascular_flags.append("hypertension")
        if _to_float(ehr.get("his_CBSTROKE")) == 1.0 or _to_float(ehr.get("his_CBTIA")) == 1.0:
            pos_seeds.extend(["Ischemic stroke", "cerebral infarction"])
            vascular_flags.append("cerebrovascular_stroke/TIA")
        if _to_float(ehr.get("his_CVHATT")) == 1.0 or _to_float(ehr.get("his_CVAFIB")) == 1.0 or _to_float(ehr.get("his_CVCHF")) == 1.0:
            pos_seeds.append("atrial fibrillation (disease)")
            vascular_flags.append("cardiovascular_disease")

        # Blood Glucose & Blood Lipids
        if _to_float(ehr.get("his_DIABETES")) == 1.0:
            pos_seeds.extend(["type 2 diabetes mellitus", "insulin resistance"])
            metabolic_flags.append("diabetes/hyperglycemia")
        if _to_float(ehr.get("his_HYPERCHO")) == 1.0:
            pos_seeds.extend(["Hypercholesterolemia", "hyperlipidemia"])
            metabolic_flags.append("hypercholesterolemia/dyslipidemia")
        if _to_float(ehr.get("his_B12DEF")) == 1.0:
            pos_seeds.append("vitamin B12 deficiency")
            metabolic_flags.append("B12_deficiency")
        if _to_float(ehr.get("his_THYROID")) == 1.0:
            metabolic_flags.append("thyroid_disease")

        # Neuropsychological & functional biomarkers
        mmse = _to_float(bio.get("mmse"))
        moca = _to_float(bio.get("moca"))
        cdr = _to_float(bio.get("cdr"))
        cdr_sum = _to_float(bio.get("cdrSum"))
        lm_imm = _to_float(bio.get("lm_imm"))
        lm_del = _to_float(bio.get("lm_del"))
        craft_del = _to_float(bio.get("craft_del"))
        boston = _to_float(bio.get("boston"))
        mint = _to_float(bio.get("mint"))
        animal = _to_float(bio.get("animal"))
        trail_a = _to_float(bio.get("trailA"))
        trail_b = _to_float(bio.get("trailB"))
        gds = _to_float(bio.get("gds"))

        for nm, val in [
            ("MMSE", mmse), ("MoCA", moca), ("CDR", cdr), ("CDR-SB", cdr_sum),
            ("LogicalMem_Imm", lm_imm), ("LogicalMem_Del", lm_del),
            ("Craft_Del", craft_del), ("BostonNaming", boston), ("MINT", mint),
            ("AnimalFluency", animal), ("TrailA", trail_a), ("TrailB", trail_b), ("GDS", gds),
        ]:
            if val is not None:
                facts.append(f"{nm}={val:.1f}")

        # NPI-Q and FAQ burden
        npiq_items = {k: _to_float(v) for k, v in bio.items() if k.startswith("npiq_")}
        npiq_pos = [k.replace("npiq_", "") for k, v in npiq_items.items() if v is not None and v > 0]
        faq_vals = [_to_float(v) for k, v in bio.items() if k.startswith("faq_")]
        faq_valid = [v for v in faq_vals if v is not None and v >= 0]
        faq_sum = sum(faq_valid) if faq_valid else None
        if npiq_items:
            facts.append(f"NPIQ_positive_count={len(npiq_pos)} ({','.join(npiq_pos[:5]) if npiq_pos else 'none'})")
        if faq_sum is not None:
            facts.append(f"FAQ_total={faq_sum:.1f}")

        # Seed activation grounded in clinical impairment vs exclusionary intactness
        impaired_signals = 0
        intact_signals = 0

        if mmse is not None:
            if mmse <= 23:
                pos_seeds.extend(["Dementia", "Alzheimer disease", "Cognitive impairment"])
                cognitive_flags.append(f"MMSE_dementia_range({mmse:.0f})")
                impaired_signals += 2
            elif mmse <= 26:
                pos_seeds.append("Cognitive impairment")
                cognitive_flags.append(f"MMSE_MCI_range({mmse:.0f})")
                impaired_signals += 1
            elif mmse >= 28:
                intact_signals += 1

        if moca is not None:
            if moca <= 18:
                pos_seeds.extend(["Dementia", "Cognitive impairment"])
                cognitive_flags.append(f"MoCA_severe({moca:.0f})")
                impaired_signals += 2
            elif moca <= 24:
                pos_seeds.append("Cognitive impairment")
                cognitive_flags.append(f"MoCA_mild({moca:.0f})")
                impaired_signals += 1
            elif moca >= 26:
                intact_signals += 1

        if cdr is not None:
            if cdr >= 1.0:
                pos_seeds.extend(["Dementia", "Alzheimer disease"])
                cognitive_flags.append(f"CDR={cdr:.1f}")
                impaired_signals += 2
            elif cdr == 0.5:
                pos_seeds.append("Cognitive impairment")
                cognitive_flags.append("CDR=0.5")
                impaired_signals += 1
            elif cdr == 0.0:
                intact_signals += 2

        if lm_del is not None:
            if lm_del <= 4:
                pos_seeds.append("Memory impairment")
                cognitive_flags.append(f"LM_del_severe({lm_del:.0f})")
                impaired_signals += 2
            elif lm_del <= 8:
                pos_seeds.append("Memory impairment")
                cognitive_flags.append(f"LM_del_mild({lm_del:.0f})")
                impaired_signals += 1
            elif lm_del >= 11:
                intact_signals += 1

        if craft_del is not None:
            if craft_del <= 8:
                pos_seeds.append("Memory impairment")
                cognitive_flags.append(f"Craft_del_low({craft_del:.0f})")
                impaired_signals += 2
            elif craft_del <= 13:
                pos_seeds.append("Memory impairment")
                impaired_signals += 1
            elif craft_del >= 16:
                intact_signals += 1

        if animal is not None:
            if animal <= 12:
                pos_seeds.append("Cognitive impairment")
                cognitive_flags.append(f"AnimalFluency_low({animal:.0f})")
                impaired_signals += 1
            elif animal >= 19:
                intact_signals += 1

        if trail_b is not None:
            if trail_b >= 180:
                pos_seeds.append("Impaired executive functioning")
                cognitive_flags.append(f"TrailB_slow({trail_b:.0f}s)")
                impaired_signals += 1
            elif trail_b <= 90:
                intact_signals += 1

        if faq_sum is not None:
            if faq_sum >= 9:
                pos_seeds.extend(["Dementia", "Cognitive impairment"])
                cognitive_flags.append(f"FAQ_dependent({faq_sum:.0f})")
                impaired_signals += 2
            elif faq_sum >= 2:
                pos_seeds.append("Cognitive impairment")
                cognitive_flags.append(f"FAQ_mild({faq_sum:.0f})")
                impaired_signals += 1
            elif faq_sum == 0:
                intact_signals += 2

        if len(npiq_pos) >= 3:
            pos_seeds.extend(["Apathy", "Depressivity", "Agitation"])
            impaired_signals += 1
        elif npiq_items and len(npiq_pos) == 0:
            excl_seeds.append("absence_of_neuropsychiatric_burden")
            intact_signals += 1

        # Exclusionary / conflict seeds
        if impaired_signals == 0 and intact_signals >= 2:
            excl_seeds.append("intact_cognition_normal_mmse_moca")
            if vascular_flags or metabolic_flags:
                excl_seeds.append("isolated_vascular_risk_without_cognitive_deficit")

        # Always include neuroimmune bridge if vascular/metabolic + cognitive deficits co-occur
        if (vascular_flags or metabolic_flags) and impaired_signals >= 1:
            pos_seeds.extend(["neuroinflammatory response", "microglial cell activation"])

    else:
        # PPMI: PD / Control / SWEDD / Prodromal
        age = _to_float(ehr.get("Age"))
        sex = str(ehr.get("Sex", "")).strip()
        med_pd = _to_float(ehr.get("upd23a_medication_for_pd"))
        on_med = _to_float(ehr.get("upd23b_clinical_state_on_medication"))
        hy = _to_float(bio.get("code_upd2hy_hoehn_and_yahr_stage"))
        updrs_sum = _to_float(bio.get("mds_updrs_part_iii_summary_score"))
        if age is not None:
            facts.append(f"Age={age:.1f}")
        if sex:
            facts.append(f"Sex={sex}")
        if med_pd is not None:
            facts.append(f"PD_Medication={int(med_pd)}")
        if on_med is not None:
            facts.append(f"On_Medication_State={int(on_med)}")
        if hy is not None:
            facts.append(f"HoehnYahr={hy:.1f}")
        if updrs_sum is not None:
            facts.append(f"UPDRS_III_Total={updrs_sum:.1f}")

        # Subdomain motor decomposition (crucial for PD vs SWEDD vs Prodromal vs Control!)
        brady_keys = [k for k in bio if any(w in k for w in ("bradykinesia", "finger_tapping", "hand_movements", "pron_sup", "toe_tapping", "leg_agility", "facial_expression"))]
        rigid_keys = [k for k in bio if "rigidity" in k]
        tremor_keys = [k for k in bio if "tremor" in k]
        gait_keys = [k for k in bio if any(w in k for w in ("gait", "postural", "posture", "arising", "speech"))]

        brady_sum = sum(_to_float(bio[k]) or 0.0 for k in brady_keys)
        rigid_sum = sum(_to_float(bio[k]) or 0.0 for k in rigid_keys)
        tremor_sum = sum(_to_float(bio[k]) or 0.0 for k in tremor_keys)
        gait_sum = sum(_to_float(bio[k]) or 0.0 for k in gait_keys)
        facts.append(f"MotorSubscores: Bradykinesia={brady_sum:.0f}, Rigidity={rigid_sum:.0f}, Tremor={tremor_sum:.0f}, Gait/Axial={gait_sum:.0f}")

        # Asymmetry index (classic PD hallmark vs symmetric/essential tremor mimics)
        right_sum = sum(_to_float(bio[k]) or 0.0 for k in bio if ("right" in k or "_rt_" in k))
        left_sum = sum(_to_float(bio[k]) or 0.0 for k in bio if "left" in k)
        asym = abs(right_sum - left_sum)
        facts.append(f"Laterality: Right={right_sum:.0f}, Left={left_sum:.0f}, Asymmetry={asym:.0f}")

        if brady_sum >= 4:
            pos_seeds.extend(["Bradykinesia", "Parkinson disease"])
        if rigid_sum >= 2:
            pos_seeds.append("Rigidity")
        if tremor_sum >= 2:
            pos_seeds.append("Resting tremor")
        if gait_sum >= 2:
            pos_seeds.append("Unsteady gait")
        if (updrs_sum or 0.0) >= 15:
            pos_seeds.extend(["Parkinson disease", "neuroinflammatory response", "SNCA"])

        # SWEDD & Healthy Control exclusionary signals
        if (updrs_sum or 0.0) <= 3 and (hy or 0.0) == 0:
            excl_seeds.append("intact_cognition_normal_mmse_moca")
        if tremor_sum >= 2 and brady_sum <= 3 and rigid_sum <= 1:
            # Isolated tremor with minimal bradykinesia/rigidity -> classic SWEDD conflict signal!
            excl_seeds.append("SWEDD_no_dopaminergic_deficit")
            cognitive_flags.append("tremor_dominant_low_bradykinesia_SWEDD_flag")

    # Deduplicate preserving order
    pos_seeds = list(dict.fromkeys(pos_seeds))
    excl_seeds = list(dict.fromkeys(excl_seeds))

    return {
        "dataset": dataset,
        "facts_text": "; ".join(facts),
        "vascular_flags": vascular_flags,
        "metabolic_flags": metabolic_flags,
        "cognitive_flags": cognitive_flags,
        "pos_seeds": pos_seeds,
        "excl_seeds": excl_seeds,
    }


class CausalGraphRAGRetriever:
    """Fast local multi-hop causal path finder + global Leiden community retriever."""

    def __init__(self, index_dir: Path) -> None:
        self.index_dir = Path(index_dir)
        edges_df = pd.read_csv(self.index_dir / "causal_medkg_edges.csv")
        self.entity_meta = json.loads((self.index_dir / "entity_metadata.json").read_text(encoding="utf-8"))
        self.entity2id = json.loads((self.index_dir / "entity2id.json").read_text(encoding="utf-8"))
        self.comm_reports = json.loads((self.index_dir / "community_reports.json").read_text(encoding="utf-8"))
        self.comm_embs = np.load(self.index_dir / "community_embeddings.npy")
        self.ent_embs = np.load(self.index_dir / "entity_text_embeddings.npy")

        # Normalize embeddings for cosine similarity
        self.comm_embs_norm = self.comm_embs / (np.linalg.norm(self.comm_embs, axis=1, keepdims=True) + 1e-8)
        self.ent_embs_norm = self.ent_embs / (np.linalg.norm(self.ent_embs, axis=1, keepdims=True) + 1e-8)

        # Build directed + causal-priority adjacency for fast 2-3 hop search
        self.G = nx.DiGraph()
        for row in edges_df.itertuples(index=False):
            h, r, t = str(row.head), str(row.relation), str(row.tail)
            origin = str(row.origin)
            sign = int(row.direction_sign)
            w = float(row.weight)
            note = "" if pd.isna(row.mechanism_note) else str(row.mechanism_note)
            self.G.add_edge(h, t, relation=r, origin=origin, sign=sign, weight=w, note=note)
            # For undirected PrimeKG edges, allow reverse traversal at slight penalty
            if origin == "PrimeKG" and not self.G.has_edge(t, h):
                self.G.add_edge(t, h, relation=r, origin=origin, sign=sign, weight=w * 0.8, note=note)

        # Precompute top neighbors per node sorted by causal priority
        self.top_nbrs: dict[str, list[tuple[str, dict[str, Any]]]] = {}
        for u in self.G.nodes():
            nbrs = []
            for v in self.G.successors(u):
                ed = self.G[u][v]
                prio = ed["weight"] + (2.0 if ed["origin"] != "PrimeKG" else 0.0) + (1.5 if v in MEDIATOR_NODES else 0.0)
                nbrs.append((prio, v, ed))
            nbrs.sort(key=lambda x: -x[0])
            self.top_nbrs[u] = [(v, ed) for _, v, ed in nbrs[:25]]

    def find_causal_paths(self, seeds: list[str], targets: set[str], max_hops: int = 3, max_paths: int = 8) -> list[dict[str, Any]]:
        """Bounded BFS prioritizing vascular/metabolic -> neuroimmune -> neurodegenerative paths."""
        found: list[dict[str, Any]] = []
        seen_sigs: set[str] = set()

        for s in seeds:
            if s not in self.G:
                continue
            q = deque([(s, [s], [], 0.0, False)])
            visited_local = {s: 0}
            while q and len(found) < max_paths * 3:
                u, path, rels, score, hit_med = q.popleft()
                depth = len(path) - 1
                if depth >= max_hops:
                    continue
                for v, ed in self.top_nbrs.get(u, []):
                    if v in path:
                        continue
                    new_path = path + [v]
                    new_rels = rels + [(ed["relation"], ed["sign"], ed["origin"], ed["note"])]
                    new_med = hit_med or (v in MEDIATOR_NODES)
                    step_score = ed["weight"] + (2.5 if ed["origin"] != "PrimeKG" else 0.0) + (2.0 if v in MEDIATOR_NODES else 0.0)
                    new_score = score + step_score
                    if v in targets or ed["sign"] < 0:
                        sig = "->".join(new_path)
                        if sig not in seen_sigs:
                            seen_sigs.add(sig)
                            found.append(
                                {
                                    "nodes": new_path,
                                    "relations": [r[0] for r in new_rels],
                                    "sign": -1 if any(r[1] < 0 for r in new_rels) else 1,
                                    "has_neuroimmune_bridge": new_med,
                                    "score": round(new_score / len(new_rels), 3),
                                    "note": next((r[3] for r in new_rels if r[3]), ""),
                                }
                            )
                    elif visited_local.get(v, 99) > depth + 1:
                        visited_local[v] = depth + 1
                        q.append((v, new_path, new_rels, new_score, new_med))

        found.sort(key=lambda x: (-int(x["has_neuroimmune_bridge"]), -x["score"]))
        return found[:max_paths]

    def retrieve_global_communities(self, seed_nodes: list[str], top_k: int = 3) -> tuple[list[dict[str, Any]], np.ndarray]:
        valid_ids = [self.entity2id[n] for n in seed_nodes if n in self.entity2id]
        if not valid_ids:
            # Return mean global vector across top-3 communities
            return self.comm_reports[:top_k], np.mean(self.comm_embs[:top_k], axis=0).astype(np.float32)
        q_vec = self.ent_embs_norm[valid_ids].mean(axis=0)
        q_vec = q_vec / (np.linalg.norm(q_vec) + 1e-8)
        sims = self.comm_embs_norm @ q_vec
        top_idx = np.argsort(-sims)[:top_k]
        reps = [self.comm_reports[i] for i in top_idx]
        weights = np.maximum(sims[top_idx], 0.05)
        weights = weights / weights.sum()
        agg_vec = (weights[:, None] * self.comm_embs[top_idx]).sum(axis=0).astype(np.float32)
        return reps, agg_vec


class AgentState(TypedDict, total=False):
    dataset: str
    record: dict[str, Any]
    model: str
    enable_reflection: bool
    profile: dict[str, Any]
    pos_paths: list[dict[str, Any]]
    excl_paths: list[dict[str, Any]]
    communities: list[dict[str, Any]]
    community_vec: list[float]
    llm_result: dict[str, Any]
    reflected: bool


AGENT_SYSTEM_AD = """You are a Causal Medical GraphRAG Diagnostic Agent for cognitive disorders (3-class: NC=Normal Control, MCI=Mild Cognitive Impairment, AD=Alzheimer's Disease).
You receive ONLY non-label patient EHR/biomarker indicators, retrieved 2-3 hop causal paths from CausalMedKG (covering blood pressure, blood glucose, blood lipids, neuroimmune/inflammation, amyloid/tau), exclusionary evidence, and Global GraphRAG community summaries.
Analyze causal mechanisms carefully — distinguish isolated vascular/metabolic risk in cognitively intact adults (high conflict if pathology seeds activate without cognitive decline) from active vascular-metabolic -> neuroimmune -> neurodegenerative progression.
Return STRICT JSON:
{
  "axis_scores": {
    "vascular_bp_risk": 0.0,
    "metabolic_glucose_risk": 0.0,
    "lipid_apoe_risk": 0.0,
    "neuroimmune_inflammation_risk": 0.0,
    "neurodegenerative_burden": 0.0,
    "exclusionary_protective_strength": 0.0
  },
  "conflict_score": 0.0,
  "stage_priors": {"NC": 0.34, "MCI": 0.33, "AD": 0.33},
  "selected_entities": ["up to 10 highest-relevance entity names"],
  "causal_chain_summary": "2 concise sentences tracing the patient's causal pathway or exclusionary reasoning."
}
All scores in [0.0, 1.0]. stage_priors must sum to 1.0."""

AGENT_SYSTEM_PD = """You are a Causal Medical GraphRAG Diagnostic Agent for Parkinsonian disorders (4-class: PD=Parkinson's Disease, Control=Healthy Control, SWEDD=Scans Without Evidence of Dopaminergic Deficit, Prodromal=Prodromal PD).
You receive ONLY non-label patient EHR/UPDRS-III motor indicators, retrieved 2-3 hop causal paths from CausalMedKG (neuroinflammation, LRRK2/GBA/SNCA, motor phenotypes), exclusionary SWEDD constraints, and Global GraphRAG community summaries.
Pay special attention to separating true PD (asymmetric bradykinesia + rigidity + higher UPDRS-III / HY stage), SWEDD (tremor-predominant mimic with low bradykinesia/rigidity or atypical motor profile), Prodromal (subtle/mild early motor signs), and Control (minimal/zero motor deficit).
Return STRICT JSON:
{
  "axis_scores": {
    "vascular_bp_risk": 0.0,
    "metabolic_glucose_risk": 0.0,
    "lipid_apoe_risk": 0.0,
    "neuroimmune_inflammation_risk": 0.0,
    "neurodegenerative_burden": 0.0,
    "exclusionary_protective_strength": 0.0
  },
  "conflict_score": 0.0,
  "stage_priors": {"PD": 0.25, "Control": 0.25, "SWEDD": 0.25, "Prodromal": 0.25},
  "selected_entities": ["up to 10 highest-relevance entity names"],
  "causal_chain_summary": "2 concise sentences tracing motor/neuroimmune pathway or SWEDD exclusionary reasoning."
}
All scores in [0.0, 1.0]. stage_priors must sum to 1.0."""

REFLECT_SYSTEM = """You are the Conflict Reflection Verifier of a Causal Medical GraphRAG Agent.
The initial reasoning flagged a data-knowledge conflict (e.g., vascular/metabolic risk without cognitive impairment, or tremor mimic without classic bradykinesia/SWEDD).
Re-evaluate the supporting causal paths vs exclusionary constraints and output a refined STRICT JSON with the exact same schema (axis_scores, conflict_score, stage_priors summing to 1.0, selected_entities, causal_chain_summary)."""


def build_langgraph_agent(retriever: CausalGraphRAGRetriever, llm_client: AuditedLLMClient):
    """Compile a 4-node LangGraph StateGraph for patient-level causal GraphRAG reasoning."""

    def node_parse(state: AgentState) -> AgentState:
        prof = parse_patient_clinical_profile(state["dataset"], state["record"])
        return {"profile": prof}

    def node_retrieve(state: AgentState) -> AgentState:
        ds = state["dataset"]
        prof = state["profile"]
        targets = PD_TARGETS if ds == "PPMI" else AD_TARGETS
        pos_paths = retriever.find_causal_paths(prof["pos_seeds"], targets, max_hops=3, max_paths=6)
        excl_paths = retriever.find_causal_paths(prof["excl_seeds"], targets, max_hops=2, max_paths=4)
        all_seeds = prof["pos_seeds"] + prof["excl_seeds"]
        comms, comm_vec = retriever.retrieve_global_communities(all_seeds, top_k=3)
        return {
            "pos_paths": pos_paths,
            "excl_paths": excl_paths,
            "communities": comms,
            "community_vec": comm_vec.tolist(),
        }

    def _format_context(state: AgentState) -> str:
        prof = state["profile"]
        pos_lines = [
            f"- {' -> '.join(p['nodes'])} [rels: {', '.join(p['relations'])}] (neuroimmune_bridge={p['has_neuroimmune_bridge']})"
            for p in state["pos_paths"][:5]
        ]
        excl_lines = [
            f"- {' -> '.join(p['nodes'])} [EXCLUDES] ({p['note'][:120]})"
            for p in state["excl_paths"][:3]
        ]
        comm_lines = [
            f"- [{c['community_id']} | {c['axis']}] {c['title']}: {c['summary'][:180]}"
            for c in state["communities"][:3]
        ]
        return (
            f"Cohort: {state['dataset']}\n"
            f"Clinical Indicators: {prof['facts_text']}\n"
            f"Vascular/BP Flags: {prof['vascular_flags'] or 'none'} | Metabolic/Glucose/Lipid Flags: {prof['metabolic_flags'] or 'none'}\n"
            f"Cognitive/Motor Flags: {prof['cognitive_flags'] or 'none'}\n"
            f"Retrieved Supporting Causal Paths:\n" + ("\n".join(pos_lines) if pos_lines else "- (none activated)") + "\n"
            f"Retrieved Exclusionary/Protective Evidence:\n" + ("\n".join(excl_lines) if excl_lines else "- (none)") + "\n"
            f"Global GraphRAG Community Context:\n" + ("\n".join(comm_lines) if comm_lines else "- (none)")
        )

    def node_reason(state: AgentState) -> AgentState:
        ds = state["dataset"]
        rec = state["record"]
        model = state["model"]
        sys_p = AGENT_SYSTEM_PD if ds == "PPMI" else AGENT_SYSTEM_AD
        user_p = _format_context(state)
        res = llm_client.chat_json(
            tag=f"agent_reason_{ds}",
            model=model,
            system_prompt=sys_p,
            user_prompt=user_p,
            cache_key=f"agent_v1:{model}:{ds}:{rec['record_id']}",
            temperature=0.0,
            max_tokens=360,
        )
        return {"llm_result": res, "reflected": False}

    def should_reflect(state: AgentState) -> str:
        if not state.get("enable_reflection", False):
            return END
        parsed = state.get("llm_result", {}).get("parsed", {})
        c_score = float(parsed.get("conflict_score", 0.0) or 0.0)
        if c_score >= 0.55:
            return "reflect"
        return END

    def node_reflect(state: AgentState) -> AgentState:
        ds = state["dataset"]
        rec = state["record"]
        model = state["model"]
        init_parsed = state["llm_result"].get("parsed", {})
        user_p = (
            _format_context(state)
            + "\n\nInitial Agent Assessment (flagged high conflict):\n"
            + json.dumps(init_parsed, ensure_ascii=False)
        )
        res = llm_client.chat_json(
            tag=f"agent_reflect_{ds}",
            model=model,
            system_prompt=REFLECT_SYSTEM,
            user_prompt=user_p,
            cache_key=f"agent_v1_reflect:{model}:{ds}:{rec['record_id']}",
            temperature=0.0,
            max_tokens=360,
        )
        return {"llm_result": res, "reflected": True}

    g = StateGraph(AgentState)
    g.add_node("parse", node_parse)
    g.add_node("retrieve", node_retrieve)
    g.add_node("reason", node_reason)
    g.add_node("reflect", node_reflect)

    g.set_entry_point("parse")
    g.add_edge("parse", "retrieve")
    g.add_edge("retrieve", "reason")
    g.add_conditional_edges("reason", should_reflect, {"reflect": "reflect", END: END})
    g.add_edge("reflect", END)
    return g.compile()
