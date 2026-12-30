"""Step 1C / 3A: Extract structured biomedical causal triples & mechanistic evidence
from the 237 high-citation EuropePMC abstracts using AuditedLLMClient (gpt-4o-mini).
Targets blood pressure, blood glucose, blood lipids, neuroimmunity, neuroinflammation,
and neurodegeneration / exclusionary clinical evidence.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.llm_client import AuditedLLMClient

CORPUS_PATH = PROJECT_ROOT / "data" / "external" / "pubmed" / "europepmc_causal_corpus.jsonl"
CACHE_PATH = PROJECT_ROOT / "data" / "processed" / "causal_kg" / "pubmed_extraction_cache.jsonl"
OUT_TRIPLES = PROJECT_ROOT / "data" / "processed" / "causal_kg" / "pubmed_causal_triples.jsonl"

SYSTEM_PROMPT = """You are a senior biomedical knowledge graph curator specializing in neurology, vascular-metabolic comorbidity, and neuroimmunology.
Extract concise, high-precision DIRECTED CAUSAL triples from the given biomedical abstract.
Focus on causal links among:
- Vascular / blood pressure factors (e.g., hypertension, blood-brain barrier breakdown, cerebral small vessel disease, ischemic stroke)
- Metabolic / glucose / lipid factors (e.g., type 2 diabetes mellitus, insulin resistance, hyperglycemia, hypercholesterolemia, hyperlipidemia, APOE)
- Neuroimmune & inflammatory pathways (e.g., microglial cell activation, neuroinflammatory response, TREM2, IL6, TNF, IL1B, NLRP3, GFAP, cytokine production, astrogliosis)
- Neurodegenerative pathology & clinical phenotypes (e.g., Alzheimer disease, dementia, cognitive impairment, memory impairment, amyloid-beta deposition, tau pathology, Parkinson disease, alpha-synuclein, dopaminergic deficit, SWEDD, prodromal Parkinson)

Allowed relation labels ONLY:
CAUSES, EXACERBATES, ACTIVATES, IMPAIRS, MEDIATES, PROTECTS_AGAINST, BIOMARKER_OF, EXCLUDES_PATHOLOGY

Allowed entity types ONLY:
disease, phenotype, gene/protein, biological_process, pathway, anatomy, risk_factor

Return strict JSON:
{
  "triples": [
    {
      "head": "canonical biomedical entity name",
      "head_type": "allowed_type",
      "relation": "ALLOWED_RELATION",
      "tail": "canonical biomedical entity name",
      "tail_type": "allowed_type",
      "direction_sign": 1,
      "confidence": 0.9,
      "mechanism_note": "1-sentence mechanistic justification"
    }
  ],
  "domain_axis": "vascular_bp | metabolic_glucose | lipid_apoe | neuroimmune_inflammation | pd_neuroimmune"
}
Extract 3 to 6 highest-value causal triples per abstract. Use direction_sign = -1 for PROTECTS_AGAINST or EXCLUDES_PATHOLOGY, else 1."""


def extract_one(client: AuditedLLMClient, article: dict[str, Any], model: str) -> dict[str, Any]:
    uid = article.get("pmid") or article.get("doi") or article["title"][:40]
    user_prompt = (
        f"Domain: {article.get('domain_tag', '')}\n"
        f"Year: {article.get('pub_year', '')} | Citations: {article.get('cited_by_count', 0)}\n"
        f"Title: {article['title']}\n"
        f"Abstract: {article['abstract'][:2200]}"
    )
    rec = client.chat_json(
        tag="pubmed_causal_extract",
        model=model,
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        cache_key=f"pubmed_extract:{model}:{uid}",
        temperature=0.0,
        max_tokens=650,
    )
    return {"article": article, "result": rec}


def main() -> int:
    articles = [json.loads(line) for line in CORPUS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"Loaded {len(articles)} EuropePMC abstracts for causal extraction.", flush=True)

    client = AuditedLLMClient(cache_path=CACHE_PATH)
    model = "gpt-4o-mini"

    all_triples: list[dict[str, Any]] = []
    errors = 0

    with ThreadPoolExecutor(max_workers=10) as ex:
        futures = [ex.submit(extract_one, client, art, model) for art in articles]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Extracting causal triples"):
            try:
                out = fut.result()
                art = out["article"]
                parsed = out["result"].get("parsed", {})
                triples = parsed.get("triples", [])
                axis = parsed.get("domain_axis", art.get("domain_tag", ""))
                for t in triples:
                    if not isinstance(t, dict) or not t.get("head") or not t.get("tail") or not t.get("relation"):
                        continue
                    t["pmid"] = art.get("pmid", "")
                    t["cited_by_count"] = art.get("cited_by_count", 0)
                    t["pub_year"] = art.get("pub_year", "")
                    t["domain_axis"] = axis
                    t["source"] = "EuropePMC_CausalLLM"
                    all_triples.append(t)
            except Exception as e:
                errors += 1
                print(f"[WARN] Extraction error: {e}", flush=True)

    OUT_TRIPLES.parent.mkdir(parents=True, exist_ok=True)
    with OUT_TRIPLES.open("w", encoding="utf-8") as f:
        for t in all_triples:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    print(
        f"[DONE] Extracted {len(all_triples)} directed causal triples from {len(articles)} abstracts "
        f"(errors={errors}, cumulative_spend=${client.total_spend_usd:.4f})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
