"""Audited OpenAI client with persistent JSONL cache, budget guard, and efficiency logging."""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = PROJECT_ROOT / ".env"
CONFIG_PATH = PROJECT_ROOT / "configs" / "project_config.yaml"


def load_dotenv_local(path: Path = ENV_PATH) -> dict[str, str]:
    vals: dict[str, str] = {}
    if not path.is_file():
        return vals
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip()
        if (v.startswith('"') and v.endswith('"')) or (v.startswith("'") and v.endswith("'")):
            v = v[1:-1]
        vals[k] = v
        os.environ.setdefault(k, v)
    return vals


def load_project_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class BudgetExceededError(RuntimeError):
    """Raised when cumulative API spend reaches MAX_BUDGET_USD."""


class AuditedLLMClient:
    """Thread-safe OpenAI wrapper with disk cache, budget cap, and token/latency audit logs."""

    def __init__(
        self,
        cache_path: Path,
        audit_log_path: Path | None = None,
        max_budget_usd: float | None = None,
    ) -> None:
        load_dotenv_local()
        self.cfg = load_project_config()
        self.pricing = self.cfg["llm"]["pricing_per_1m"]
        self.max_budget_usd = (
            float(max_budget_usd)
            if max_budget_usd is not None
            else float(os.environ.get("MAX_BUDGET_USD", self.cfg["llm"]["max_budget_usd"]))
        )
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.audit_log_path = (
            Path(audit_log_path)
            if audit_log_path is not None
            else PROJECT_ROOT / "results" / "efficiency" / "llm_audit.jsonl"
        )
        self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._cache: dict[str, dict[str, Any]] = {}
        self._load_cache()
        self.total_spend_usd = self._compute_existing_spend()

        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not api_key or api_key == "sk-your-key-here":
            raise RuntimeError("OPENAI_API_KEY is not configured in .env")
        base_url = os.environ.get("OPENAI_BASE_URL", "").strip()

        from openai import OpenAI

        kwargs: dict[str, Any] = {"api_key": api_key, "timeout": 60.0, "max_retries": 4}
        if base_url:
            kwargs["base_url"] = base_url
        self.client = OpenAI(**kwargs)

    def _load_cache(self) -> None:
        if not self.cache_path.is_file():
            return
        with self.cache_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    if "cache_key" in rec:
                        self._cache[rec["cache_key"]] = rec
                except json.JSONDecodeError:
                    continue

    def _compute_existing_spend(self) -> float:
        if not self.audit_log_path.is_file():
            return 0.0
        total = 0.0
        with self.audit_log_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    total += float(rec.get("cost_usd", 0.0))
                except json.JSONDecodeError:
                    continue
        return total

    def estimate_cost(self, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        p = self.pricing.get(model, {"input": 0.50, "output": 1.50})
        return (prompt_tokens * p["input"] + completion_tokens * p["output"]) / 1_000_000.0

    @staticmethod
    def make_key(tag: str, model: str, payload: str) -> str:
        h = hashlib.sha256(f"{tag}|{model}|{payload}".encode("utf-8")).hexdigest()[:24]
        return f"{tag}:{model}:{h}"

    def chat_json(
        self,
        *,
        tag: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        cache_key: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> dict[str, Any]:
        key = cache_key or self.make_key(tag, model, system_prompt + "\n" + user_prompt)
        with self._lock:
            if key in self._cache:
                return self._cache[key]
            if self.total_spend_usd >= self.max_budget_usd:
                raise BudgetExceededError(
                    f"Cumulative LLM spend ${self.total_spend_usd:.4f} reached cap ${self.max_budget_usd:.2f}"
                )

        t0 = time.perf_counter()
        resp = self.client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        content = (resp.choices[0].message.content or "{}").strip()
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            parsed = {"raw_text": content, "parse_error": True}

        usage = resp.usage
        in_tok = int(usage.prompt_tokens) if usage else 0
        out_tok = int(usage.completion_tokens) if usage else 0
        cost = self.estimate_cost(model, in_tok, out_tok)

        record = {
            "cache_key": key,
            "tag": tag,
            "model": model,
            "parsed": parsed,
            "prompt_tokens": in_tok,
            "completion_tokens": out_tok,
            "total_tokens": in_tok + out_tok,
            "latency_ms": round(latency_ms, 2),
            "cost_usd": round(cost, 6),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }

        with self._lock:
            self._cache[key] = record
            self.total_spend_usd += cost
            with self.cache_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            audit_entry = {k: record[k] for k in ("cache_key", "tag", "model", "prompt_tokens", "completion_tokens", "total_tokens", "latency_ms", "cost_usd", "timestamp")}
            with self.audit_log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(audit_entry, ensure_ascii=False) + "\n")

        return record

    def embed_batch(
        self,
        texts: list[str],
        model: str = "text-embedding-3-small",
        tag: str = "embed",
        batch_size: int = 128,
    ) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = [t if t.strip() else "empty" for t in texts[i : i + batch_size]]
            with self._lock:
                if self.total_spend_usd >= self.max_budget_usd:
                    raise BudgetExceededError(
                        f"Cumulative LLM spend ${self.total_spend_usd:.4f} reached cap ${self.max_budget_usd:.2f}"
                    )
            t0 = time.perf_counter()
            resp = self.client.embeddings.create(model=model, input=batch)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            in_tok = int(resp.usage.prompt_tokens) if resp.usage else 0
            cost = self.estimate_cost(model, in_tok, 0)
            for item in resp.data:
                vectors.append(item.embedding)
            with self._lock:
                self.total_spend_usd += cost
                audit_entry = {
                    "cache_key": f"{tag}:{model}:batch_{i}_{len(batch)}",
                    "tag": tag,
                    "model": model,
                    "prompt_tokens": in_tok,
                    "completion_tokens": 0,
                    "total_tokens": in_tok,
                    "latency_ms": round(latency_ms, 2),
                    "cost_usd": round(cost, 6),
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }
                with self.audit_log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(audit_entry, ensure_ascii=False) + "\n")
        return vectors
