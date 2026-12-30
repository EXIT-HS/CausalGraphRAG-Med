"""Step 1A: Fetch curated biomedical mechanism corpus from EuropePMC
covering blood pressure, blood glucose, blood lipids, neuroimmunity, and inflammation
in dementia (AD/MCI) and Parkinson's disease (PD/Prodromal/SWEDD).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "data" / "external" / "pubmed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

QUERIES = [
    (
        "vascular_bp_ad",
        '(TITLE_ABS:"hypertension" OR TITLE_ABS:"blood pressure") AND (TITLE_ABS:"neuroinflammation" OR TITLE_ABS:"blood-brain barrier" OR TITLE_ABS:"cerebrovascular") AND (TITLE_ABS:"Alzheimer" OR TITLE_ABS:"dementia") AND HAS_ABSTRACT:Y',
        60,
    ),
    (
        "metabolic_glucose_ad",
        '(TITLE_ABS:"diabetes" OR TITLE_ABS:"insulin resistance" OR TITLE_ABS:"hyperglycemia") AND (TITLE_ABS:"neuroinflammation" OR TITLE_ABS:"microglia" OR TITLE_ABS:"amyloid" OR TITLE_ABS:"tau") AND (TITLE_ABS:"Alzheimer" OR TITLE_ABS:"cognitive impairment") AND HAS_ABSTRACT:Y',
        60,
    ),
    (
        "lipid_neuroimmune_ad",
        '(TITLE_ABS:"hypercholesterolemia" OR TITLE_ABS:"hyperlipidemia" OR TITLE_ABS:"lipid metabolism" OR TITLE_ABS:"APOE") AND (TITLE_ABS:"TREM2" OR TITLE_ABS:"microglia" OR TITLE_ABS:"neuroimmune" OR TITLE_ABS:"cytokine" OR TITLE_ABS:"IL-6") AND (TITLE_ABS:"Alzheimer" OR TITLE_ABS:"dementia") AND HAS_ABSTRACT:Y',
        60,
    ),
    (
        "neuroimmune_pd_swedd",
        '(TITLE_ABS:"Parkinson" AND (TITLE_ABS:"neuroinflammation" OR TITLE_ABS:"microglia" OR TITLE_ABS:"LRRK2" OR TITLE_ABS:"GBA" OR TITLE_ABS:"SWEDD" OR TITLE_ABS:"prodromal")) AND HAS_ABSTRACT:Y',
        60,
    ),
]


def fetch_europepmc(query: str, limit: int = 60) -> list[dict[str, Any]]:
    url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
    params = {
        "query": query,
        "format": "json",
        "resultType": "core",
        "pageSize": min(limit, 100),
        "sort": "CITED desc",
    }
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    data = r.json()
    results = []
    for item in data.get("resultList", {}).get("result", []):
        abstract = (item.get("abstractText") or "").strip()
        title = (item.get("title") or "").strip()
        if not abstract or len(abstract) < 120:
            continue
        results.append(
            {
                "pmid": str(item.get("pmid", "")),
                "pmcid": str(item.get("pmcid", "")),
                "doi": str(item.get("doi", "")),
                "title": title,
                "abstract": abstract,
                "pub_year": str(item.get("pubYear", "")),
                "journal": str(item.get("journalTitle", "")),
                "cited_by_count": int(item.get("citedByCount", 0) or 0),
            }
        )
    return results


def main() -> int:
    seen_ids: set[str] = set()
    corpus: list[dict[str, Any]] = []
    stats: dict[str, int] = {}

    for domain_tag, q, limit in QUERIES:
        print(f"[EuropePMC] Fetching domain={domain_tag} (target={limit})...", flush=True)
        items = fetch_europepmc(q, limit=limit)
        added = 0
        for rec in items:
            uid = rec["pmid"] or rec["doi"] or rec["title"].lower()[:80]
            if uid in seen_ids:
                continue
            seen_ids.add(uid)
            rec["domain_tag"] = domain_tag
            corpus.append(rec)
            added += 1
        stats[domain_tag] = added
        print(f"  -> added {added} unique high-citation abstracts (total={len(corpus)})", flush=True)
        time.sleep(0.5)

    out_jsonl = OUT_DIR / "europepmc_causal_corpus.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for rec in corpus:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "total_articles": len(corpus),
        "per_domain": stats,
        "year_range": [
            min((r["pub_year"] for r in corpus if r["pub_year"].isdigit()), default=""),
            max((r["pub_year"] for r in corpus if r["pub_year"].isdigit()), default=""),
        ],
        "median_citations": sorted(r["cited_by_count"] for r in corpus)[len(corpus) // 2] if corpus else 0,
    }
    (OUT_DIR / "corpus_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Saved {len(corpus)} articles to {out_jsonl}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
