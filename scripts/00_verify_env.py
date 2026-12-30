"""Verify local environment, GPU readiness, data paths, and OpenAI API connectivity.
Never prints secret API keys.
"""
from __future__ import annotations

import importlib
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = PROJECT_ROOT / ".env"


def load_env_file(path: Path) -> dict[str, str]:
    vals: dict[str, str] = {}
    if not path.is_file():
        return vals
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip()
        if (v.startswith('"') and v.endswith('"')) or (v.startswith("'") and v.endswith("'")):
            v = v[1:-1]
        vals[k] = v
        os.environ.setdefault(k, v)
    return vals


def main() -> int:
    print(f"Python: {sys.executable} ({sys.version.split()[0]})")
    vals = load_env_file(ENV_PATH)
    print(f".env exists: {ENV_PATH.is_file()}")
    key = vals.get("OPENAI_API_KEY", "")
    base_url = vals.get("OPENAI_BASE_URL", "")
    print("OPENAI_API_KEY:", f"SET (len={len(key)})" if key and key != "sk-your-key-here" else "MISSING_OR_PLACEHOLDER")
    print("OPENAI_BASE_URL:", base_url if base_url else "(default https://api.openai.com/v1)")
    print("MAX_BUDGET_USD:", vals.get("MAX_BUDGET_USD", "(unset)"))

    print("\n--- Checking key directories ---")
    for label, p in [
        ("CLINICALKG_PROJECT_ROOT", vals.get("CLINICALKG_PROJECT_ROOT", "./data/raw")),
        ("CLINICALKG_BASELINE_ANALYSIS", vals.get("CLINICALKG_BASELINE_ANALYSIS", "./data/external/DemRKG-model/clinicalKG/analysis")),
        ("CLINICALKG_FULL_PRIMEKG_DIR", vals.get("CLINICALKG_FULL_PRIMEKG_DIR", "./data/external/FullPrimeKG")),
    ]:
        print(f"  {label}: {'OK' if Path(p).exists() else 'MISSING'} -> {p}")

    print("\n--- Checking Python packages ---")
    pkgs = [
        "torch", "torch_geometric", "nibabel", "openai", "dotenv", "tiktoken",
        "yaml", "networkx", "igraph", "leidenalg", "transformers",
        "sentence_transformers", "langgraph", "scipy", "sklearn", "pandas",
        "numpy", "matplotlib", "seaborn", "requests", "tqdm",
    ]
    for p in pkgs:
        try:
            m = importlib.import_module(p)
            print(f"  [OK]   {p}: {getattr(m, '__version__', 'installed')}")
        except Exception:
            print(f"  [MISS] {p}")

    try:
        import torch
        print(f"\nCUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
    except Exception as e:
        print(f"Torch check failed: {e}")

    if not key or key == "sk-your-key-here":
        print("\n[FAIL] OPENAI_API_KEY is missing or still placeholder.")
        return 1

    print("\n--- Testing OpenAI API connectivity ---")
    try:
        from openai import OpenAI
    except ImportError:
        print("[WARN] openai package not installed in this Python interpreter.")
        return 2

    client_kwargs = {"api_key": key, "timeout": 25.0}
    if base_url:
        client_kwargs["base_url"] = base_url
    client = OpenAI(**client_kwargs)

    for model in ["gpt-4o-mini", "gpt-4.1-mini", "gpt-4o"]:
        t0 = time.time()
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": "Reply with OK"}],
                max_tokens=5,
                temperature=0,
            )
            dt = (time.time() - t0) * 1000
            txt = (resp.choices[0].message.content or "").strip()
            usage = resp.usage
            tok_info = f"in={usage.prompt_tokens}, out={usage.completion_tokens}" if usage else "no usage"
            print(f"  [OK]   chat/{model}: '{txt}' ({dt:.0f} ms, {tok_info})")
        except Exception as e:
            print(f"  [FAIL] chat/{model}: {type(e).__name__}: {e}")

    t0 = time.time()
    try:
        er = client.embeddings.create(model="text-embedding-3-small", input="Alzheimer disease neuroinflammation")
        dt = (time.time() - t0) * 1000
        dim = len(er.data[0].embedding)
        print(f"  [OK]   emb/text-embedding-3-small: dim={dim} ({dt:.0f} ms)")
    except Exception as e:
        print(f"  [FAIL] emb/text-embedding-3-small: {type(e).__name__}: {e}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
