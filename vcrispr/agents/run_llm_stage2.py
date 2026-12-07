"""Phase 3 (Option C): LLM Stage-2 pointwise log-odds scoring of the Stage-1 Top-200 shortlist.

For every (screen_id, entrez_id) pair appearing in a selected task's shortlist, four single-token
queries are issued:

    {direction +1, direction -1} x {normal labels, swapped labels}

Each query measures the fixed raw log-odds ``log P("Valid") - log P("Invalid")`` of the first output
token. The label swap cancels any constant lexical preference for one label token, and the
difference between directions cancels any direction-independent per-gene bias. The combined
score for direction +1 is ``delta(s, g)`` and for direction -1 it is ``-delta(s, g)`` exactly,
so ``s(g | s, -d) == -s(g | s, +d)`` holds bit-for-bit.

Infrastructure:
  * pluggable backends (``openai``, ``gemini``, ``ollama``, ``mock``) behind a small Protocol;
  * asyncio worker pool with concurrency limit, token-bucket rate limiter and retries with backoff;
  * SQLite response cache keyed by sha256(backend, model, decoding params, messages) -> reruns are free;
  * hard USD budget cap: an up-front estimate aborts the run before any call if it exceeds the cap,
    and in-flight spend (reserved + actual) is checked before each uncached call;
  * cost log (``cost_log.json``) and a per-regime training-cutoff contamination table.

API keys are only read from environment variables, are only sent in request headers, and are never
written to the cache, the cost log, the outputs, or log messages (error text is scrubbed).

CLI:
    python -m vcrispr.agents.run_llm_stage2 --backend mock|openai|ollama|gemini \
        --preset pilot|full --budget-usd 15 [--estimate-only]
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as _dt
import hashlib
import json
import logging
import math
import os
import random
import sqlite3
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator, Protocol

import httpx
import numpy as np
import polars as pl

from vcrispr import DATA_V2_DIR
from vcrispr.agents.falsification_swarm import DebiasedLogOddsScorer

LOGGER = logging.getLogger("vcrispr.llm_stage2")

POSITIVE_TOKEN = "Valid"
NEGATIVE_TOKEN = "Invalid"
HARD_LABEL_LOGIT = 4.0  # used only when a backend returns no logprobs (hard-label fallback)
DEFAULT_OUT_DIR = DATA_V2_DIR / "llm_stage2"
DIRECTIONS = (1, -1)
SWAPS = (False, True)


# --------------------------------------------------------------------------------------------------
# Pricing / training-cutoff table (USD per 1M tokens). VALUES ARE ASSUMPTIONS - verify before use.
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelPricing:
    input_per_1m: float
    cached_input_per_1m: float
    output_per_1m: float
    training_cutoff: str  # ISO date; screens published in a later calendar year are "clean"
    cache_min_tokens: int | None = None  # implicit prefix caching threshold (None = no implicit cache)
    cache_granularity: int = 128
    note: str = ""


DEFAULT_PRICE_TABLE: dict[str, ModelPricing] = {
    "gpt-4.1-mini": ModelPricing(0.40, 0.10, 1.60, "2024-06-01", 1024, 128, "OpenAI list price (assumed)"),
    "gpt-4.1-nano": ModelPricing(0.10, 0.025, 0.40, "2024-06-01", 1024, 128, "OpenAI list price (assumed)"),
    "gpt-4.1": ModelPricing(2.00, 0.50, 8.00, "2024-06-01", 1024, 128, "OpenAI list price (assumed)"),
    "gpt-4o-mini": ModelPricing(0.15, 0.075, 0.60, "2023-10-01", 1024, 128, "OpenAI list price (assumed)"),
    "gemini-2.0-flash": ModelPricing(0.10, 0.025, 0.40, "2024-08-01", None, 128, "Gemini API paid tier (assumed)"),
    "gemini-2.5-flash": ModelPricing(0.30, 0.075, 2.50, "2025-01-01", 1024, 128, "Gemini API paid tier (assumed)"),
    "llama3.1:8b": ModelPricing(0.0, 0.0, 0.0, "2023-12-01", None, 128, "local Ollama (no API cost)"),
    "mock-hash-v1": ModelPricing(0.0, 0.0, 0.0, "2100-01-01", None, 128, "offline deterministic mock"),
}

DEFAULT_MODELS = {
    "openai": "gpt-4.1-mini",
    "gemini": "gemini-2.0-flash",
    "ollama": "llama3.1:8b",
    "mock": "mock-hash-v1",
}

# Decoding parameters are part of the cache key so changing them invalidates cached responses.
DECODING_PARAMS: dict[str, dict[str, Any]] = {
    "openai": {"temperature": 0.0, "max_tokens": 1, "logprobs": True, "top_logprobs": 5},
    "gemini": {"temperature": 0.0, "maxOutputTokens": 1, "responseLogprobs": True, "logprobs": 5},
    "ollama": {"temperature": 0.0, "num_predict": 1, "logprobs": True, "top_logprobs": 5},
    "mock": {"version": 1},
}


def load_price_table(path: Path | None) -> dict[str, ModelPricing]:
    table = dict(DEFAULT_PRICE_TABLE)
    if path is not None:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        for model, entry in raw.items():
            table[model] = ModelPricing(**entry)
    return table


def call_cost_usd(pricing: ModelPricing, input_tokens: int, cached_tokens: int, output_tokens: int) -> float:
    cached = min(max(int(cached_tokens), 0), int(input_tokens))
    return (
        (int(input_tokens) - cached) * pricing.input_per_1m
        + cached * pricing.cached_input_per_1m
        + int(output_tokens) * pricing.output_per_1m
    ) / 1e6


# --------------------------------------------------------------------------------------------------
# Secrets hygiene
# --------------------------------------------------------------------------------------------------
SECRET_ENV_VARS = ("OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY")


def _known_secrets() -> list[str]:
    return [v for v in (os.environ.get(k, "") for k in SECRET_ENV_VARS) if len(v) >= 6]


def scrub(text: str, extra: list[str] | None = None) -> str:
    """Remove any known secret value from a string before logging / persisting it."""
    out = str(text)
    for sec in _known_secrets() + [s for s in (extra or []) if s]:
        out = out.replace(sec, "***")
    return out


# --------------------------------------------------------------------------------------------------
# Query / result containers
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class QuerySpec:
    screen_id: int
    entrez_id: int
    direction: int
    swap: bool
    messages: tuple[tuple[str, str], ...]  # ((role, content), ...)
    prefix_chars: int  # chars of the gene-independent prefix (system + static screen block)
    total_chars: int

    def chat_messages(self) -> list[dict[str, str]]:
        return [{"role": r, "content": c} for r, c in self.messages]


@dataclass
class LLMResult:
    top_logprobs: dict[str, float]
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    mode: str = "logprobs"  # "logprobs" | "hard_label"

    def raw_log_odds(self) -> float:
        """Fixed-token raw log-odds log P('Valid') - log P('Invalid') for this query."""
        return DebiasedLogOddsScorer.extract_pair_log_odds(self.top_logprobs, POSITIVE_TOKEN, NEGATIVE_TOKEN)


class BudgetExceededError(RuntimeError):
    """Raised when the estimated or running spend would exceed the configured USD cap."""


class BackendError(RuntimeError):
    """Non-retryable backend failure (message is scrubbed of secrets)."""


class _RetryableError(RuntimeError):
    def __init__(self, msg: str, retry_after: float | None = None) -> None:
        super().__init__(msg)
        self.retry_after = retry_after


def cache_key(backend: str, model: str, messages: list[dict[str, str]] | tuple) -> str:
    if isinstance(messages, tuple):
        messages = [{"role": r, "content": c} for r, c in messages]
    blob = json.dumps(
        {"backend": backend, "model": model, "params": DECODING_PARAMS.get(backend, {}), "messages": messages},
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _hard_label_logprobs(text: str) -> dict[str, float]:
    t = (text or "").strip().lower()
    if t.startswith("inva"):
        return {NEGATIVE_TOKEN: 0.0, POSITIVE_TOKEN: -HARD_LABEL_LOGIT}
    if t.startswith("vali"):
        return {POSITIVE_TOKEN: 0.0, NEGATIVE_TOKEN: -HARD_LABEL_LOGIT}
    return {}


# --------------------------------------------------------------------------------------------------
# Backends
# --------------------------------------------------------------------------------------------------
class LLMBackend(Protocol):
    name: str
    model: str

    async def score(self, spec: QuerySpec) -> LLMResult: ...

    async def aclose(self) -> None: ...


def _retry_after_seconds(resp: httpx.Response) -> float | None:
    val = resp.headers.get("retry-after")
    if val is None:
        return None
    try:
        return float(val)
    except ValueError:
        return None


def _raise_for_status(resp: httpx.Response, secret: str) -> None:
    if resp.status_code < 400:
        return
    body = scrub(resp.text[:300], [secret])
    if resp.status_code in (408, 409, 429) or resp.status_code >= 500:
        raise _RetryableError(f"HTTP {resp.status_code}: {body}", _retry_after_seconds(resp))
    raise BackendError(f"HTTP {resp.status_code}: {body}")


class OpenAIBackend:
    """OpenAI chat completions with max_tokens=1, logprobs=True, top_logprobs=5."""

    name = "openai"

    def __init__(
        self,
        model: str = DEFAULT_MODELS["openai"],
        *,
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        timeout_s: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.model = model
        self._key = os.environ.get(api_key_env, "")
        if not self._key:
            raise BackendError(f"Environment variable {api_key_env} is not set.")
        self._client = httpx.AsyncClient(
            base_url=base_url,
            headers={"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"},
            timeout=timeout_s,
            transport=transport,
        )

    async def score(self, spec: QuerySpec) -> LLMResult:
        payload = {"model": self.model, "messages": spec.chat_messages(), **DECODING_PARAMS["openai"]}
        try:
            resp = await self._client.post("/chat/completions", json=payload)
        except (httpx.TransportError, httpx.TimeoutException) as exc:
            raise _RetryableError(scrub(f"transport error: {type(exc).__name__}", [self._key])) from None
        _raise_for_status(resp, self._key)
        data = resp.json()
        choice = (data.get("choices") or [{}])[0]
        content = ((choice.get("logprobs") or {}).get("content") or [{}])[0]
        lp = {str(it["token"]): float(it["logprob"]) for it in content.get("top_logprobs", []) if "token" in it}
        mode = "logprobs"
        if not lp:
            lp = _hard_label_logprobs((choice.get("message") or {}).get("content", ""))
            mode = "hard_label"
        usage = data.get("usage") or {}
        return LLMResult(
            top_logprobs=lp,
            input_tokens=int(usage.get("prompt_tokens", 0)),
            cached_input_tokens=int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0),
            output_tokens=int(usage.get("completion_tokens", 0)),
            mode=mode,
        )

    async def aclose(self) -> None:
        await self._client.aclose()


class GeminiBackend:
    """Gemini generateContent with responseLogprobs (key sent via x-goog-api-key header, never URL)."""

    name = "gemini"

    def __init__(
        self,
        model: str = DEFAULT_MODELS["gemini"],
        *,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        api_key_env: str = "GEMINI_API_KEY",
        timeout_s: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.model = model
        self._key = os.environ.get(api_key_env, "") or os.environ.get("GOOGLE_API_KEY", "")
        if not self._key:
            raise BackendError(f"Environment variable {api_key_env} is not set.")
        self._client = httpx.AsyncClient(
            base_url=base_url,
            headers={"x-goog-api-key": self._key, "Content-Type": "application/json"},
            timeout=timeout_s,
            transport=transport,
        )

    async def score(self, spec: QuerySpec) -> LLMResult:
        msgs = spec.chat_messages()
        system = "\n".join(m["content"] for m in msgs if m["role"] == "system")
        user = "\n".join(m["content"] for m in msgs if m["role"] != "system")
        gen_cfg: dict[str, Any] = dict(DECODING_PARAMS["gemini"])
        if "2.5" in self.model:
            gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
        payload = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": gen_cfg,
        }
        try:
            resp = await self._client.post(f"/models/{self.model}:generateContent", json=payload)
        except (httpx.TransportError, httpx.TimeoutException) as exc:
            raise _RetryableError(scrub(f"transport error: {type(exc).__name__}", [self._key])) from None
        _raise_for_status(resp, self._key)
        data = resp.json()
        cand = (data.get("candidates") or [{}])[0]
        top = ((cand.get("logprobsResult") or {}).get("topCandidates") or [{}])[0]
        lp = {
            str(c["token"]): float(c["logProbability"])
            for c in top.get("candidates", [])
            if "token" in c and "logProbability" in c
        }
        mode = "logprobs"
        if not lp:
            parts = (cand.get("content") or {}).get("parts") or [{}]
            lp = _hard_label_logprobs(parts[0].get("text", ""))
            mode = "hard_label"
        usage = data.get("usageMetadata") or {}
        return LLMResult(
            top_logprobs=lp,
            input_tokens=int(usage.get("promptTokenCount", 0)),
            cached_input_tokens=int(usage.get("cachedContentTokenCount", 0) or 0),
            output_tokens=int(usage.get("candidatesTokenCount", 0)) + int(usage.get("thoughtsTokenCount", 0) or 0),
            mode=mode,
        )

    async def aclose(self) -> None:
        await self._client.aclose()


class OllamaBackend:
    """Local Ollama /api/chat. Uses token logprobs when the server supports them; otherwise falls back
    to a hard label per query (the normal/swapped label passes are still averaged by the debiaser)."""

    name = "ollama"

    def __init__(
        self,
        model: str = DEFAULT_MODELS["ollama"],
        *,
        base_url: str = "http://localhost:11434",
        timeout_s: float = 120.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.model = model
        self._client = httpx.AsyncClient(base_url=base_url, timeout=timeout_s, transport=transport)

    async def score(self, spec: QuerySpec) -> LLMResult:
        p = DECODING_PARAMS["ollama"]
        payload = {
            "model": self.model,
            "messages": spec.chat_messages(),
            "stream": False,
            "options": {"temperature": p["temperature"], "num_predict": p["num_predict"]},
            "logprobs": p["logprobs"],
            "top_logprobs": p["top_logprobs"],
        }
        try:
            resp = await self._client.post("/api/chat", json=payload)
        except (httpx.TransportError, httpx.TimeoutException) as exc:
            raise _RetryableError(f"transport error: {type(exc).__name__}") from None
        _raise_for_status(resp, "")
        data = resp.json()
        lp: dict[str, float] = {}
        lp_items = data.get("logprobs") or []
        if lp_items:
            first = lp_items[0]
            for it in first.get("top_logprobs") or [first]:
                if "token" in it and "logprob" in it:
                    lp[str(it["token"])] = float(it["logprob"])
        mode = "logprobs"
        if not lp:
            lp = _hard_label_logprobs((data.get("message") or {}).get("content", ""))
            mode = "hard_label"
        return LLMResult(
            top_logprobs=lp,
            input_tokens=int(data.get("prompt_eval_count", 0) or 0),
            cached_input_tokens=0,
            output_tokens=int(data.get("eval_count", 0) or 0),
            mode=mode,
        )

    async def aclose(self) -> None:
        await self._client.aclose()


def _unit_hash(*parts: Any) -> float:
    """Deterministic uniform(0, 1) from arbitrary parts."""
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return (int.from_bytes(h[:8], "big") + 0.5) / 2.0**64


class MockHashBackend:
    """Deterministic offline backend emulating a biased single-token classifier.

    Hit-token log-odds h(s, g, d) = d * z(s, g) + fame(g); raw measured Valid-vs-Invalid log-odds is
    ``+h + lexical_bias`` with normal labels and ``-h + lexical_bias`` with swapped labels.
    The debiased antisymmetric score therefore equals z(s, g) exactly, for any lexical_bias / fame.
    """

    name = "mock"

    def __init__(
        self,
        model: str = DEFAULT_MODELS["mock"],
        *,
        lexical_bias: float = 0.0,
        fame_scale: float = 2.0,
        signal_scale: float = 2.0,
        latency_s: float = 0.0,
    ) -> None:
        self.model = model
        self.lexical_bias = float(lexical_bias)
        self.fame_scale = float(fame_scale)
        self.signal_scale = float(signal_scale)
        self.latency_s = latency_s
        self.n_calls = 0

    def true_signal(self, screen_id: int, entrez_id: int) -> float:
        return self.signal_scale * (2.0 * _unit_hash("z", screen_id, entrez_id) - 1.0)

    def fame(self, entrez_id: int) -> float:
        return self.fame_scale * _unit_hash("fame", entrez_id)

    async def score(self, spec: QuerySpec) -> LLMResult:
        self.n_calls += 1
        if self.latency_s:
            await asyncio.sleep(self.latency_s)
        h = spec.direction * self.true_signal(spec.screen_id, spec.entrez_id) + self.fame(spec.entrez_id)
        raw = (-h if spec.swap else h) + self.lexical_bias
        lp_valid = -float(np.logaddexp(0.0, -raw))
        lp_invalid = -float(np.logaddexp(0.0, raw))
        return LLMResult(
            top_logprobs={POSITIVE_TOKEN: lp_valid, NEGATIVE_TOKEN: lp_invalid},
            input_tokens=int(math.ceil(spec.total_chars / 4.0)),
            cached_input_tokens=0,
            output_tokens=1,
        )

    async def aclose(self) -> None:
        return None


def make_backend(name: str, model: str | None = None, **kwargs: Any) -> LLMBackend:
    model = model or DEFAULT_MODELS[name]
    if name == "openai":
        return OpenAIBackend(model, **kwargs)
    if name == "gemini":
        return GeminiBackend(model, **kwargs)
    if name == "ollama":
        return OllamaBackend(model, **kwargs)
    if name == "mock":
        return MockHashBackend(model, **kwargs)
    raise ValueError(f"Unknown backend {name!r}")


# --------------------------------------------------------------------------------------------------
# Response cache (SQLite) - stores only parsed logprobs + usage, never headers or keys
# --------------------------------------------------------------------------------------------------
class ResponseCache:
    def __init__(self, path: Path, *, read_only: bool = False) -> None:
        self.path = Path(path)
        self.read_only = read_only
        self._conn: sqlite3.Connection | None = None
        if read_only and not self.path.exists():
            return
        if not read_only:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path))
        if not read_only:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, backend TEXT, model TEXT, "
                "payload TEXT NOT NULL, created_at TEXT)"
            )
            self._conn.commit()
        self._pending = 0

    def get(self, key: str) -> LLMResult | None:
        if self._conn is None:
            return None
        try:
            row = self._conn.execute("SELECT payload FROM responses WHERE key = ?", (key,)).fetchone()
        except sqlite3.OperationalError:
            return None
        if row is None:
            return None
        return LLMResult(**json.loads(row[0]))

    def __contains__(self, key: str) -> bool:
        return self.get(key) is not None

    def put(self, key: str, backend: str, model: str, result: LLMResult) -> None:
        if self._conn is None or self.read_only:
            return
        self._conn.execute(
            "INSERT OR REPLACE INTO responses (key, backend, model, payload, created_at) VALUES (?, ?, ?, ?, ?)",
            (key, backend, model, json.dumps(asdict(result)), _dt.datetime.now(_dt.timezone.utc).isoformat()),
        )
        self._pending += 1
        if self._pending >= 200:
            self.commit()

    def commit(self) -> None:
        if self._conn is not None and not self.read_only:
            self._conn.commit()
            self._pending = 0

    def close(self) -> None:
        if self._conn is not None:
            self.commit()
            self._conn.close()
            self._conn = None


# --------------------------------------------------------------------------------------------------
# Rate limiting / budget
# --------------------------------------------------------------------------------------------------
class AsyncTokenBucket:
    """Requests-per-minute token bucket shared by all workers."""

    def __init__(self, rpm: float, burst: int | None = None) -> None:
        self.rate = max(float(rpm), 1e-9) / 60.0
        self.capacity = float(burst if burst is not None else max(1, int(rpm // 60) or 1))
        self.tokens = self.capacity
        self.updated = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            while True:
                now = time.monotonic()
                self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.rate)
                self.updated = now
                if self.tokens >= 1.0:
                    self.tokens -= 1.0
                    return
                await asyncio.sleep((1.0 - self.tokens) / self.rate)


@dataclass
class BudgetTracker:
    cap_usd: float
    pricing: ModelPricing
    spent_usd: float = 0.0
    reserved_usd: float = 0.0
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    n_backend_calls: int = 0

    def reserve(self, est_usd: float) -> float:
        if self.spent_usd + self.reserved_usd + est_usd > self.cap_usd + 1e-12:
            raise BudgetExceededError(
                f"Budget cap reached: spent ${self.spent_usd:.4f} + reserved ${self.reserved_usd:.4f} + "
                f"next call ${est_usd:.6f} > cap ${self.cap_usd:.2f}"
            )
        self.reserved_usd += est_usd
        return est_usd

    def settle(self, reserved: float, result: LLMResult | None) -> None:
        self.reserved_usd = max(0.0, self.reserved_usd - reserved)
        if result is None:
            return
        self.n_backend_calls += 1
        self.input_tokens += result.input_tokens
        self.cached_input_tokens += result.cached_input_tokens
        self.output_tokens += result.output_tokens
        self.spent_usd += call_cost_usd(
            self.pricing, result.input_tokens, result.cached_input_tokens, result.output_tokens
        )


# --------------------------------------------------------------------------------------------------
# Prompt builders
# --------------------------------------------------------------------------------------------------
class PromptBuilder(Protocol):
    def build(self, screen_id: int, direction: int, entrez_id: int, swap: bool) -> QuerySpec: ...


def _spec_from_parts(
    screen_id: int, direction: int, entrez_id: int, swap: bool, system: str, prefix: str, suffix: str
) -> QuerySpec:
    user = f"{prefix}\n\n{suffix}"
    return QuerySpec(
        screen_id=int(screen_id),
        entrez_id=int(entrez_id),
        direction=int(direction),
        swap=bool(swap),
        messages=(("system", system), ("user", user)),
        prefix_chars=len(system) + len(prefix) + 2,
        total_chars=len(system) + len(user),
    )


class AssemblerPromptBuilder:
    """Wraps PrefixCachedPromptAssembler + PMID-disjoint nearest-screen retrieval (lazily loaded)."""

    def __init__(self, data_v2_dir: Path | None = None, n_neighbors: int = 3) -> None:
        from vcrispr.agents.falsification_swarm import PrefixCachedPromptAssembler
        from vcrispr.rag.summer_retriever import SummerBioGridRetriever

        self.data_v2_dir = data_v2_dir or DATA_V2_DIR
        self.assembler = PrefixCachedPromptAssembler(data_v2_dir=self.data_v2_dir)
        self.retriever = SummerBioGridRetriever(data_v2_dir=self.data_v2_dir, use_disk_cache=True)
        self.meta = {int(r["screen_id"]): r for r in self.retriever.screens_meta.to_dicts()}
        self.n_neighbors = n_neighbors
        self._nbrs: dict[int, list[dict[str, Any]]] = {}

    def _neighbors(self, sid: int) -> list[dict[str, Any]]:
        if sid not in self._nbrs:
            self._nbrs[sid] = self.retriever.retrieve_top_k_screens(self.meta[sid], top_k=self.n_neighbors)
        return self._nbrs[sid]

    def build(self, screen_id: int, direction: int, entrez_id: int, swap: bool) -> QuerySpec:
        sid = int(screen_id)
        p = self.assembler.assemble_gene_prompt(
            self.meta[sid], int(direction), int(entrez_id), self._neighbors(sid), swap_labels=bool(swap)
        )
        return _spec_from_parts(
            sid, direction, entrez_id, swap, p.static_system_prompt, p.static_screen_prefix, p.dynamic_gene_suffix
        )


class SyntheticPromptBuilder:
    """Lightweight data-free prompt builder for tests and offline dry runs (same label/direction logic)."""

    def __init__(self, prefix_pad_chars: int = 4200) -> None:
        self.pad = "Context line describing the assay, host cell model and perturbation modality. " * (
            prefix_pad_chars // 80
        )

    def build(self, screen_id: int, direction: int, entrez_id: int, swap: bool) -> QuerySpec:
        pos = NEGATIVE_TOKEN if swap else POSITIVE_TOKEN
        neg = POSITIVE_TOKEN if swap else NEGATIVE_TOKEN
        dir_label = "POSITIVE SELECTION (+1)" if direction == 1 else "NEGATIVE SELECTION (-1)"
        system = f"Emit only one token: '{pos}' for a directional hit, '{neg}' otherwise."
        prefix = f"Screen {screen_id}. TARGET DIRECTION: {dir_label}. Mapping: {pos}=hit, {neg}=non-hit.\n{self.pad}"
        suffix = f"Candidate gene Entrez {int(entrez_id)}. Decision ({pos} | {neg}):"
        return _spec_from_parts(screen_id, direction, entrez_id, swap, system, prefix, suffix)


# --------------------------------------------------------------------------------------------------
# Task selection & contamination flags
# --------------------------------------------------------------------------------------------------
def _sha_int(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)


def cal_fit_screen_ids(screens_meta: pl.DataFrame) -> set[int]:
    """cal_fit screens: from a `cal_fold` column if present, else half of cal_2022 PMIDs by sha256 hash."""
    if "cal_fold" in screens_meta.columns:
        sub = screens_meta.filter(pl.col("cal_fold").cast(pl.Utf8).str.to_lowercase().is_in(["cal_fit", "fit"]))
        return set(sub["screen_id"].cast(pl.Int64).to_list())
    if "split" in screens_meta.columns and (screens_meta["split"] == "cal_fit").any():
        return set(screens_meta.filter(pl.col("split") == "cal_fit")["screen_id"].cast(pl.Int64).to_list())
    cal = screens_meta.filter(pl.col("split") == "cal_2022")
    pmids = sorted(set(cal["pmid"].cast(pl.Utf8).to_list()), key=lambda p: (_sha_int(f"calfit:{p}"), p))
    fit_pmids = set(pmids[: len(pmids) // 2])
    return set(cal.filter(pl.col("pmid").cast(pl.Utf8).is_in(list(fit_pmids)))["screen_id"].cast(pl.Int64).to_list())


def select_tasks(
    shortlist: pl.DataFrame, screens_meta: pl.DataFrame, preset: str, n_temporal: int = 10
) -> pl.DataFrame:
    """Return the distinct (screen_id, direction) tasks for a preset, with regime / year / pmid."""
    tasks = (
        shortlist.select(["screen_id", "direction"])
        .unique()
        .join(
            screens_meta.select(["screen_id", "pmid", "year", "split", "primary_regime"]),
            on="screen_id",
            how="left",
        )
        .sort(["screen_id", "direction"])
    )
    if preset == "full":
        return tasks
    if preset != "pilot":
        raise ValueError(f"Unknown preset {preset!r}")
    frontier = tasks.filter(pl.col("primary_regime") == "ood_frontier")
    fit_ids = cal_fit_screen_ids(screens_meta)
    cal_fit = tasks.filter(pl.col("screen_id").cast(pl.Int64).is_in(list(fit_ids)))
    temporal = tasks.filter(pl.col("primary_regime") == "ood_temporal_2023")
    temporal = (
        temporal.with_columns(
            pl.struct(["screen_id", "direction"])
            .map_elements(lambda r: _sha_int(f"temporal:{r['screen_id']}:{r['direction']}"), return_dtype=pl.UInt64)
            .alias("_h")
        )
        .sort(["_h", "screen_id", "direction"])
        .head(n_temporal)
        .drop("_h")
    )
    return pl.concat([frontier, cal_fit, temporal], how="vertical").unique().sort(["screen_id", "direction"])


def build_contamination_table(tasks: pl.DataFrame, model: str, training_cutoff: str) -> pl.DataFrame:
    """Per-regime flag: 'possible' if any screen's publication year <= cutoff year, else 'clean'.

    Only calendar years are available, so a screen counts as clean only if published in a year strictly
    after the training-cutoff year.
    """
    cutoff_year = _dt.date.fromisoformat(training_cutoff).year
    per_screen = tasks.select(["screen_id", "primary_regime", "year"]).unique()
    per_screen = per_screen.with_columns(
        (pl.col("year").cast(pl.Int32) > cutoff_year).fill_null(False).alias("_clean")
    )
    out = (
        per_screen.group_by("primary_regime")
        .agg(
            pl.len().cast(pl.Int32).alias("n_screens"),
            pl.col("year").min().cast(pl.Int32).alias("year_min"),
            pl.col("year").max().cast(pl.Int32).alias("year_max"),
            pl.col("_clean").sum().cast(pl.Int32).alias("n_clean"),
        )
        .with_columns(
            (pl.col("n_screens") - pl.col("n_clean")).alias("n_possible"),
            pl.when(pl.col("n_clean") == pl.col("n_screens"))
            .then(pl.lit("clean"))
            .otherwise(pl.lit("possible"))
            .alias("contamination"),
            pl.lit(model).alias("model"),
            pl.lit(training_cutoff).alias("training_cutoff"),
        )
        .rename({"primary_regime": "regime"})
        .select(
            ["regime", "contamination", "model", "training_cutoff", "n_screens", "n_clean", "n_possible",
             "year_min", "year_max"]
        )
        .sort("regime")
    )
    return out


# --------------------------------------------------------------------------------------------------
# Plan / estimate
# --------------------------------------------------------------------------------------------------
@dataclass
class ScoringPlan:
    rows: pl.DataFrame  # shortlist rows of the selected tasks (screen_id, direction, entrez_id)
    units: dict[int, list[int]]  # screen_id -> sorted unique entrez ids

    @property
    def n_units(self) -> int:
        return sum(len(v) for v in self.units.values())

    @property
    def n_calls(self) -> int:
        return 4 * self.n_units

    def iter_specs(self, builder: PromptBuilder) -> Iterator[QuerySpec]:
        # Grouped by (screen, direction, swap) so consecutive calls share the static prefix (KV cache).
        for sid, genes in self.units.items():
            for d in DIRECTIONS:
                for sw in SWAPS:
                    for g in genes:
                        yield builder.build(sid, d, g, sw)


def build_plan(shortlist: pl.DataFrame, tasks: pl.DataFrame, limit_genes: int | None = None) -> ScoringPlan:
    rows = shortlist.join(tasks.select(["screen_id", "direction"]), on=["screen_id", "direction"], how="inner")
    if limit_genes is not None and "rank" in rows.columns:
        rows = rows.filter(pl.col("rank") <= limit_genes)
    rows = rows.select(["screen_id", "direction", "entrez_id"]).sort(["screen_id", "direction", "entrez_id"])
    units: dict[int, list[int]] = {}
    for sid, grp in rows.group_by("screen_id", maintain_order=True):
        key = int(sid[0]) if isinstance(sid, tuple) else int(sid)
        units[key] = sorted(set(int(x) for x in grp["entrez_id"].to_list()))
    return ScoringPlan(rows=rows, units=dict(sorted(units.items())))


def chars_to_tokens(n_chars: int, chars_per_token: float, n_messages: int = 2) -> int:
    return int(math.ceil(n_chars / chars_per_token)) + 4 * n_messages + 3


@dataclass
class TokenProfile:
    n_calls: int = 0
    input_tokens: int = 0
    prefix_groups: list[tuple[int, int]] = field(default_factory=list)  # (n_calls, prefix_tokens)
    per_call_tokens: list[int] = field(default_factory=list)
    n_response_cached: int = 0
    uncached_input_tokens: int = 0
    uncached_prefix_groups: list[tuple[int, int]] = field(default_factory=list)


def profile_tokens(
    plan: ScoringPlan,
    builder: PromptBuilder,
    chars_per_token: float,
    *,
    cache: ResponseCache | None = None,
    backend: str = "",
    model: str = "",
) -> TokenProfile:
    prof = TokenProfile()
    group: dict[tuple[int, int, bool], list[int]] = {}
    ugroup: dict[tuple[int, int, bool], list[int]] = {}
    for spec in plan.iter_specs(builder):
        toks = chars_to_tokens(spec.total_chars, chars_per_token)
        ptoks = chars_to_tokens(spec.prefix_chars, chars_per_token, n_messages=1)
        prof.n_calls += 1
        prof.input_tokens += toks
        gk = (spec.screen_id, spec.direction, spec.swap)
        g = group.setdefault(gk, [0, ptoks])
        g[0] += 1
        hit = cache is not None and cache.get(cache_key(backend, model, spec.messages)) is not None
        if hit:
            prof.n_response_cached += 1
        else:
            prof.uncached_input_tokens += toks
            u = ugroup.setdefault(gk, [0, ptoks])
            u[0] += 1
    prof.prefix_groups = [(v[0], v[1]) for v in group.values()]
    prof.uncached_prefix_groups = [(v[0], v[1]) for v in ugroup.values()]
    return prof


def _cacheable_tokens(groups: list[tuple[int, int]], pricing: ModelPricing) -> int:
    if pricing.cache_min_tokens is None:
        return 0
    total = 0
    for n, ptoks in groups:
        if ptoks >= pricing.cache_min_tokens and n > 1:
            total += (n - 1) * (ptoks // pricing.cache_granularity) * pricing.cache_granularity
    return total


def estimate_cost(
    n_calls: int, input_tokens: int, groups: list[tuple[int, int]], pricing: ModelPricing, output_tokens_per_call: int = 1
) -> dict[str, float]:
    out_toks = n_calls * output_tokens_per_call
    cacheable = _cacheable_tokens(groups, pricing)
    upper = call_cost_usd(pricing, input_tokens, 0, out_toks)
    expected = call_cost_usd(pricing, input_tokens, cacheable, out_toks)
    return {
        "n_calls": n_calls,
        "input_tokens": input_tokens,
        "output_tokens": out_toks,
        "cacheable_prefix_tokens": cacheable,
        "cost_usd_no_prefix_cache": upper,
        "cost_usd_with_prefix_cache": expected,
    }


# --------------------------------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------------------------------
@dataclass
class RunConfig:
    concurrency: int = 16
    rpm: float = 500.0
    max_retries: int = 6
    backoff_base_s: float = 1.0
    backoff_max_s: float = 60.0
    chars_per_token: float = 3.5
    budget_basis: str = "upper"  # "upper" (no prefix cache) or "expected" (with prefix cache)


@dataclass
class RunStats:
    n_calls: int = 0
    n_cache_hits: int = 0
    n_backend_calls: int = 0
    n_hard_label: int = 0
    n_retries: int = 0


class LLMStage2Runner:
    def __init__(
        self,
        backend: LLMBackend,
        builder: PromptBuilder,
        cache: ResponseCache,
        budget: BudgetTracker,
        config: RunConfig | None = None,
    ) -> None:
        self.backend = backend
        self.builder = builder
        self.cache = cache
        self.budget = budget
        self.cfg = config or RunConfig()
        self.stats = RunStats()

    async def _call_with_retries(self, spec: QuerySpec, limiter: AsyncTokenBucket) -> LLMResult:
        attempt = 0
        while True:
            await limiter.acquire()
            try:
                return await self.backend.score(spec)
            except _RetryableError as exc:
                attempt += 1
                if attempt > self.cfg.max_retries:
                    raise BackendError(f"retries exhausted: {scrub(str(exc))}") from None
                self.stats.n_retries += 1
                delay = min(self.cfg.backoff_max_s, self.cfg.backoff_base_s * 2 ** (attempt - 1))
                if exc.retry_after is not None:
                    delay = max(delay, float(exc.retry_after))
                delay *= 0.5 + random.random()
                LOGGER.warning("retryable backend error (%s); attempt %d, sleeping %.1fs", scrub(str(exc)), attempt, delay)
                await asyncio.sleep(delay)

    async def _process(self, spec: QuerySpec, limiter: AsyncTokenBucket) -> float:
        key = cache_key(self.backend.name, self.backend.model, spec.messages)
        self.stats.n_calls += 1
        cached = self.cache.get(key)
        if cached is not None:
            self.stats.n_cache_hits += 1
            return cached.raw_log_odds()
        toks = chars_to_tokens(spec.total_chars, self.cfg.chars_per_token)
        est = call_cost_usd(self.budget.pricing, toks, 0, 1)
        reserved = self.budget.reserve(est)
        result: LLMResult | None = None
        try:
            result = await self._call_with_retries(spec, limiter)
        finally:
            self.budget.settle(reserved, result)
        if result.mode == "hard_label":
            self.stats.n_hard_label += 1
        self.cache.put(key, self.backend.name, self.backend.model, result)
        return result.raw_log_odds()

    async def run_async(self, plan: ScoringPlan) -> dict[tuple[int, int, int, bool], float]:
        limiter = AsyncTokenBucket(self.cfg.rpm)
        queue: asyncio.Queue[QuerySpec | None] = asyncio.Queue(maxsize=max(4, 4 * self.cfg.concurrency))
        results: dict[tuple[int, int, int, bool], float] = {}
        errors: list[BaseException] = []
        stop = asyncio.Event()

        async def producer() -> None:
            try:
                for spec in plan.iter_specs(self.builder):
                    if stop.is_set():
                        break
                    await queue.put(spec)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
                stop.set()
            finally:
                for _ in range(self.cfg.concurrency):
                    await queue.put(None)

        async def worker() -> None:
            while True:
                spec = await queue.get()
                if spec is None:
                    return
                if stop.is_set():
                    continue
                try:
                    results[(spec.screen_id, spec.entrez_id, spec.direction, spec.swap)] = await self._process(
                        spec, limiter
                    )
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)
                    stop.set()

        try:
            await asyncio.gather(producer(), *[worker() for _ in range(self.cfg.concurrency)])
        finally:
            self.cache.commit()
            await self.backend.aclose()
        if errors:
            budget_errs = [e for e in errors if isinstance(e, BudgetExceededError)]
            raise budget_errs[0] if budget_errs else errors[0]
        return results


def combine_scores(plan: ScoringPlan, raw: dict[tuple[int, int, int, bool], float]) -> pl.DataFrame:
    """Debias 4 raw log-odds per (screen, gene) and emit exactly antisymmetric per-task scores."""
    delta_map: dict[tuple[int, int], float] = {}
    for sid, genes in plan.units.items():
        g_arr = np.asarray(genes, dtype=np.int64)
        fn = np.array([raw[(sid, g, 1, False)] for g in genes])
        fs = np.array([raw[(sid, g, 1, True)] for g in genes])
        in_ = np.array([raw[(sid, g, -1, False)] for g in genes])
        is_ = np.array([raw[(sid, g, -1, True)] for g in genes])
        delta, _salience = DebiasedLogOddsScorer.debiased_directional_log_odds(
            fwd_normal_log_odds=fn, fwd_swapped_log_odds=fs, inv_normal_log_odds=in_, inv_swapped_log_odds=is_
        )
        for g, dv in zip(g_arr.tolist(), delta.astype(np.float32).tolist()):
            delta_map[(sid, int(g))] = dv
    sids = plan.rows["screen_id"].to_numpy()
    dirs = plan.rows["direction"].to_numpy()
    eids = plan.rows["entrez_id"].to_numpy()
    delta = np.array([delta_map[(int(s), int(g))] for s, g in zip(sids, eids)], dtype=np.float32)
    score = np.where(dirs.astype(np.int8) > 0, delta, -delta).astype(np.float32)  # exact sign flip
    return pl.DataFrame(
        {
            "screen_id": pl.Series(sids, dtype=pl.Int32),
            "direction": pl.Series(dirs, dtype=pl.Int8),
            "entrez_id": pl.Series(eids, dtype=pl.Int32),
            "llm_score": pl.Series(score, dtype=pl.Float32),
        }
    )


def append_cost_log(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    log: list[dict[str, Any]] = []
    if path.exists():
        try:
            log = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(log, list):
                log = [log]
        except json.JSONDecodeError:
            log = []
    log.append(record)
    text = scrub(json.dumps(log, indent=2, default=str))
    path.write_text(text, encoding="utf-8")


# --------------------------------------------------------------------------------------------------
# High-level entry points
# --------------------------------------------------------------------------------------------------
def run_stage2(
    *,
    backend: LLMBackend,
    builder: PromptBuilder,
    plan: ScoringPlan,
    preset: str,
    budget_usd: float,
    pricing: ModelPricing,
    out_dir: Path,
    tasks: pl.DataFrame | None = None,
    config: RunConfig | None = None,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Estimate -> abort if over cap -> score with cache/budget -> write parquet + cost log."""
    cfg = config or RunConfig()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = ResponseCache(out_dir / "cache" / "responses.sqlite")
    cost_log_path = out_dir / "cost_log.json"
    record: dict[str, Any] = {
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "backend": backend.name,
        "model": backend.model,
        "preset": preset,
        "budget_usd": budget_usd,
        "pricing_assumed": asdict(pricing),
        "n_units": plan.n_units,
        "n_calls_planned": plan.n_calls,
    }
    try:
        prof = profile_tokens(plan, builder, cfg.chars_per_token, cache=cache, backend=backend.name, model=backend.model)
        est = estimate_cost(
            prof.n_calls - prof.n_response_cached, prof.uncached_input_tokens, prof.uncached_prefix_groups, pricing
        )
        est["n_response_cache_hits_expected"] = prof.n_response_cached
        record["estimate"] = est
        basis = est["cost_usd_no_prefix_cache"] if cfg.budget_basis == "upper" else est["cost_usd_with_prefix_cache"]
        if basis > budget_usd:
            record["status"] = "aborted_estimate_exceeds_budget"
            append_cost_log(cost_log_path, record)
            raise BudgetExceededError(
                f"Estimated cost ${basis:.2f} ({cfg.budget_basis}) exceeds budget cap ${budget_usd:.2f}; no calls made."
            )
        budget = BudgetTracker(cap_usd=budget_usd, pricing=pricing)
        runner = LLMStage2Runner(backend, builder, cache, budget, cfg)
        t0 = time.perf_counter()
        try:
            raw = asyncio.run(runner.run_async(plan))
            status = "completed"
        except BudgetExceededError:
            status = "aborted_budget_cap_during_run"
            raise
        except Exception:
            status = "failed"
            raise
        finally:
            record.update(
                {
                    "status": status,
                    "elapsed_s": round(time.perf_counter() - t0, 3),
                    "n_calls": runner.stats.n_calls,
                    "n_cache_hits": runner.stats.n_cache_hits,
                    "n_backend_calls": budget.n_backend_calls,
                    "n_hard_label_fallback": runner.stats.n_hard_label,
                    "n_retries": runner.stats.n_retries,
                    "usage": {
                        "input_tokens": budget.input_tokens,
                        "cached_input_tokens": budget.cached_input_tokens,
                        "output_tokens": budget.output_tokens,
                    },
                    "actual_cost_usd": round(budget.spent_usd, 6),
                }
            )
            append_cost_log(cost_log_path, record)
    finally:
        cache.close()

    scores = combine_scores(plan, raw)
    scores.write_parquet(out_dir / f"llm_scores_{preset}.parquet")
    if tasks is not None:
        flags = build_contamination_table(tasks, backend.model, pricing.training_cutoff)
        flags.write_parquet(out_dir / f"contamination_flags_{preset}.parquet")
    return scores, record


def _print_estimates(
    preset: str,
    tasks: pl.DataFrame,
    plan: ScoringPlan,
    prof: TokenProfile,
    backend: str,
    model: str,
    price_table: dict[str, ModelPricing],
    budget_usd: float,
    budget_basis: str,
    chars_per_token: float,
) -> dict[str, Any]:
    print(f"=== LLM Stage-2 estimate | preset={preset} ===")
    print(
        f"tasks={tasks.height}  screens={len(plan.units)}  shortlist rows={plan.rows.height}  "
        f"unique (screen, gene)={plan.n_units}  calls (4 per pair)={plan.n_calls}"
    )
    per_call = prof.input_tokens / max(prof.n_calls, 1)
    mean_prefix = float(np.mean([p for _, p in prof.prefix_groups])) if prof.prefix_groups else 0.0
    print(
        f"input tokens (chars/{chars_per_token} heuristic)={prof.input_tokens:,}  mean/call={per_call:.0f}  "
        f"mean static prefix={mean_prefix:.0f} tok  output tokens={prof.n_calls:,} (max_tokens=1)"
    )
    print(f"response-cache hits for {backend}/{model}: {prof.n_response_cached}")
    print(f"regimes: {dict(tasks.group_by('primary_regime').len().sort('primary_regime').iter_rows())}")
    print("-" * 104)
    print(f"{'model':<20}{'in $/1M':>9}{'cached':>8}{'out $/1M':>10}{'cost no-cache':>16}{'cost w/ prefix-cache':>22}{'cutoff':>13}")
    rows_out = {}
    for m, pr in price_table.items():
        e = estimate_cost(prof.n_calls, prof.input_tokens, prof.prefix_groups, pr)
        rows_out[m] = e
        mark = " <" if m == model else ""
        print(
            f"{m:<20}{pr.input_per_1m:>9.3f}{pr.cached_input_per_1m:>8.3f}{pr.output_per_1m:>10.3f}"
            f"{e['cost_usd_no_prefix_cache']:>15.2f}${e['cost_usd_with_prefix_cache']:>21.2f}$"
            f"{pr.training_cutoff:>13}{mark}"
        )
    sel = price_table[model]
    e_sel = estimate_cost(
        prof.n_calls - prof.n_response_cached, prof.uncached_input_tokens, prof.uncached_prefix_groups, sel
    )
    basis = e_sel["cost_usd_no_prefix_cache"] if budget_basis == "upper" else e_sel["cost_usd_with_prefix_cache"]
    verdict = "WITHIN" if basis <= budget_usd else "EXCEEDS"
    print("-" * 104)
    print(
        f"selected {backend}/{model}: remaining (uncached) calls={e_sel['n_calls']:,} cost ${basis:.2f} "
        f"({budget_basis}) -> {verdict} budget cap ${budget_usd:.2f}"
    )
    flags = build_contamination_table(tasks, model, sel.training_cutoff)
    print(f"contamination flags (training cutoff {sel.training_cutoff}):")
    print(flags.select(["regime", "contamination", "n_screens", "n_clean", "year_min", "year_max"]))
    print("NOTE: prices/cutoffs are assumptions from DEFAULT_PRICE_TABLE and must be verified before a paid run.")
    return {"selected": e_sel, "all_models": rows_out}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="LLM Stage-2 debiased log-odds scoring of the Stage-1 shortlist")
    ap.add_argument("--backend", choices=["mock", "openai", "ollama", "gemini"], default="mock")
    ap.add_argument("--model", default=None, help="model name (default per backend)")
    ap.add_argument("--preset", choices=["pilot", "full"], default="pilot")
    ap.add_argument("--budget-usd", type=float, default=15.0)
    ap.add_argument("--budget-basis", choices=["upper", "expected"], default="upper")
    ap.add_argument("--estimate-only", action="store_true")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--rpm", type=float, default=500.0)
    ap.add_argument("--max-retries", type=int, default=6)
    ap.add_argument("--chars-per-token", type=float, default=3.5)
    ap.add_argument("--price-table", type=Path, default=None, help="JSON overriding/adding ModelPricing entries")
    ap.add_argument("--cutoff", default=None, help="override training cutoff (YYYY-MM-DD) for contamination flags")
    ap.add_argument("--prompt-builder", choices=["assembler", "synthetic"], default="assembler")
    ap.add_argument("--limit-genes", type=int, default=None, help="debug: only top-N shortlist ranks per task")
    ap.add_argument("--ollama-url", default="http://localhost:11434")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--data-v2-dir", type=Path, default=DATA_V2_DIR)
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    model = args.model or DEFAULT_MODELS[args.backend]
    price_table = load_price_table(args.price_table)
    if model not in price_table:
        print(f"ERROR: no price entry for model {model!r}; add it via --price-table", file=sys.stderr)
        return 2
    pricing = price_table[model]
    if args.cutoff:
        pricing = ModelPricing(**{**asdict(pricing), "training_cutoff": args.cutoff})
        price_table[model] = pricing

    shortlist = pl.read_parquet(args.data_v2_dir / "stage1_top200.parquet")
    screens_meta = pl.read_parquet(args.data_v2_dir / "screens_meta.parquet")
    tasks = select_tasks(shortlist, screens_meta, args.preset)
    plan = build_plan(shortlist, tasks, limit_genes=args.limit_genes)
    builder: PromptBuilder = (
        AssemblerPromptBuilder(args.data_v2_dir) if args.prompt_builder == "assembler" else SyntheticPromptBuilder()
    )
    cfg = RunConfig(
        concurrency=args.concurrency,
        rpm=args.rpm,
        max_retries=args.max_retries,
        chars_per_token=args.chars_per_token,
        budget_basis=args.budget_basis,
    )

    if args.estimate_only:
        cache = ResponseCache(args.out_dir / "cache" / "responses.sqlite", read_only=True)
        prof = profile_tokens(plan, builder, cfg.chars_per_token, cache=cache, backend=args.backend, model=model)
        cache.close()
        _print_estimates(
            args.preset, tasks, plan, prof, args.backend, model, price_table, args.budget_usd,
            args.budget_basis, cfg.chars_per_token,
        )
        return 0

    kwargs: dict[str, Any] = {"base_url": args.ollama_url} if args.backend == "ollama" else {}
    backend = make_backend(args.backend, model, **kwargs)
    try:
        scores, record = run_stage2(
            backend=backend, builder=builder, plan=plan, preset=args.preset, budget_usd=args.budget_usd,
            pricing=pricing, out_dir=args.out_dir, tasks=tasks, config=cfg,
        )
    except BudgetExceededError as exc:
        print(f"ABORTED: {exc}", file=sys.stderr)
        return 3
    print(
        f"wrote {scores.height} rows -> {args.out_dir / f'llm_scores_{args.preset}.parquet'} | "
        f"backend calls={record['n_backend_calls']} cache hits={record['n_cache_hits']} "
        f"actual cost=${record['actual_cost_usd']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
