"""Offline tests for the LLM Stage-2 runner (mock backend / mocked HTTP transport only; no network)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import httpx
import numpy as np
import polars as pl
import pytest

from vcrispr.agents.run_llm_stage2 import (
    BudgetExceededError,
    MockHashBackend,
    ModelPricing,
    OpenAIBackend,
    RunConfig,
    SyntheticPromptBuilder,
    build_contamination_table,
    build_plan,
    run_stage2,
)

FREE = ModelPricing(0.0, 0.0, 0.0, "2024-06-01", None)


def _toy_shortlist() -> tuple[pl.DataFrame, pl.DataFrame]:
    rows = []
    for sid in (101, 202):
        for d in (1, -1):
            for r, g in enumerate(range(1000 + (0 if d == 1 else 3), 1008 + (0 if d == 1 else 3)), start=1):
                rows.append({"screen_id": sid, "direction": d, "entrez_id": g, "rank": r})
    sl = pl.DataFrame(rows).with_columns(
        pl.col("screen_id").cast(pl.Int32), pl.col("direction").cast(pl.Int8), pl.col("entrez_id").cast(pl.Int32)
    )
    tasks = sl.select(["screen_id", "direction"]).unique().with_columns(
        pl.when(pl.col("screen_id") == 101).then(pl.lit("ood_frontier")).otherwise(pl.lit("cal_2022")).alias(
            "primary_regime"
        ),
        pl.when(pl.col("screen_id") == 101).then(2025).otherwise(2022).cast(pl.Int16).alias("year"),
    )
    return sl, tasks


def _run(tmp_path: Path, backend, pricing=FREE, budget=15.0, preset="toy"):
    sl, tasks = _toy_shortlist()
    plan = build_plan(sl, tasks)
    scores, record = run_stage2(
        backend=backend,
        builder=SyntheticPromptBuilder(),
        plan=plan,
        preset=preset,
        budget_usd=budget,
        pricing=pricing,
        out_dir=tmp_path,
        tasks=tasks,
        config=RunConfig(concurrency=4, rpm=1e6),
    )
    return plan, scores, record


def test_combined_scores_exactly_antisymmetric_and_recover_signal(tmp_path: Path) -> None:
    mock = MockHashBackend(lexical_bias=1.3, fame_scale=3.0)
    plan, scores, record = _run(tmp_path, mock)
    assert mock.n_calls == 4 * plan.n_units == record["n_backend_calls"]
    assert scores.schema == {
        "screen_id": pl.Int32, "direction": pl.Int8, "entrez_id": pl.Int32, "llm_score": pl.Float32
    }
    pos = scores.filter(pl.col("direction") == 1)
    neg = scores.filter(pl.col("direction") == -1)
    both = pos.join(neg, on=["screen_id", "entrez_id"], suffix="_neg")
    assert both.height > 0
    # bit-exact antisymmetry s(g|s,-d) == -s(g|s,+d)
    assert np.array_equal(both["llm_score"].to_numpy(), -both["llm_score_neg"].to_numpy())
    truth = np.array([mock.true_signal(s, g) for s, g in zip(pos["screen_id"], pos["entrez_id"])], dtype=np.float32)
    assert np.allclose(pos["llm_score"].to_numpy(), truth, atol=1e-5)
    out = pl.read_parquet(tmp_path / "llm_scores_toy.parquet")
    assert out.height == plan.rows.height


def test_label_swap_cancels_constant_token_bias(tmp_path: Path) -> None:
    _, s0, _ = _run(tmp_path / "a", MockHashBackend(lexical_bias=0.0, fame_scale=0.0))
    _, s1, _ = _run(tmp_path / "b", MockHashBackend(lexical_bias=2.7, fame_scale=0.0))
    _, s2, _ = _run(tmp_path / "c", MockHashBackend(lexical_bias=-4.1, fame_scale=5.0))
    assert np.allclose(s0["llm_score"].to_numpy(), s1["llm_score"].to_numpy(), atol=1e-5)
    assert np.allclose(s0["llm_score"].to_numpy(), s2["llm_score"].to_numpy(), atol=1e-5)


def test_cache_hit_rerun_makes_zero_backend_calls(tmp_path: Path) -> None:
    first = MockHashBackend()
    _, s_first, rec1 = _run(tmp_path, first)
    assert first.n_calls > 0
    second = MockHashBackend()
    _, s_second, rec2 = _run(tmp_path, second)
    assert second.n_calls == 0
    assert rec2["n_backend_calls"] == 0 and rec2["n_cache_hits"] == rec1["n_calls"]
    assert s_first.equals(s_second)
    log = json.loads((tmp_path / "cost_log.json").read_text(encoding="utf-8"))
    assert len(log) == 2 and log[-1]["actual_cost_usd"] == 0.0


def test_budget_cap_aborts_before_any_call(tmp_path: Path) -> None:
    pricey = ModelPricing(1000.0, 1000.0, 1000.0, "2024-06-01", None)
    mock = MockHashBackend()
    with pytest.raises(BudgetExceededError):
        _run(tmp_path, mock, pricing=pricey, budget=0.01)
    assert mock.n_calls == 0
    log = json.loads((tmp_path / "cost_log.json").read_text(encoding="utf-8"))
    assert log[-1]["status"] == "aborted_estimate_exceeds_budget"
    assert not (tmp_path / "llm_scores_toy.parquet").exists()


def test_budget_cap_enforced_during_run(tmp_path: Path) -> None:
    # Even if the up-front estimate is bypassed, per-call reservations stop overspend mid-run.
    import asyncio

    from vcrispr.agents.run_llm_stage2 import BudgetTracker, LLMStage2Runner, ResponseCache

    pricey = ModelPricing(10.0, 10.0, 10.0, "2024-06-01", None)
    sl, tasks = _toy_shortlist()
    plan = build_plan(sl, tasks)
    mock = MockHashBackend()
    per_call = 10.0 * (4400 / 3.5) / 1e6  # approx. per-call cost of the synthetic prompt
    budget = BudgetTracker(cap_usd=per_call * 5, pricing=pricey)
    cache = ResponseCache(tmp_path / "cache" / "responses.sqlite")
    runner = LLMStage2Runner(mock, SyntheticPromptBuilder(), cache, budget, RunConfig(concurrency=1, rpm=1e6))
    try:
        with pytest.raises(BudgetExceededError):
            asyncio.run(runner.run_async(plan))
    finally:
        cache.close()
    assert 0 < mock.n_calls < plan.n_calls
    assert budget.spent_usd <= budget.cap_usd


def test_no_secret_in_cache_or_logs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog) -> None:
    secret = "sk-test-SECRET-0123456789abcdef"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    monkeypatch.setenv("GEMINI_API_KEY", "gm-test-SECRET-abcdef")
    seen_auth: list[str] = []
    n = {"i": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("authorization", ""))
        assert secret not in str(request.url)
        n["i"] += 1
        if n["i"] == 1:  # one transient error to exercise retry + error scrubbing
            return httpx.Response(429, headers={"retry-after": "0"}, json={"error": f"rate limited for {secret}"})
        body = json.loads(request.content)
        valid_lp = -0.2 if "Decision (Valid" in body["messages"][1]["content"] else -1.9
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": "Valid"},
                        "logprobs": {
                            "content": [
                                {
                                    "token": "Valid",
                                    "logprob": valid_lp,
                                    "top_logprobs": [
                                        {"token": "Valid", "logprob": valid_lp},
                                        {"token": "Invalid", "logprob": -1.0},
                                    ],
                                }
                            ]
                        },
                    }
                ],
                "usage": {"prompt_tokens": 1200, "completion_tokens": 1, "prompt_tokens_details": {"cached_tokens": 1024}},
            },
        )

    backend = OpenAIBackend("gpt-4.1-mini", transport=httpx.MockTransport(handler))
    pricing = ModelPricing(0.40, 0.10, 1.60, "2024-06-01", 1024)
    caplog.set_level(logging.DEBUG)
    cfg = RunConfig(concurrency=2, rpm=1e6, backoff_base_s=0.0)
    sl, tasks = _toy_shortlist()
    plan = build_plan(sl, tasks)
    scores, record = run_stage2(
        backend=backend, builder=SyntheticPromptBuilder(), plan=plan, preset="toy", budget_usd=5.0,
        pricing=pricing, out_dir=tmp_path, tasks=tasks, config=cfg,
    )
    assert all(a == f"Bearer {secret}" for a in seen_auth)
    assert record["n_retries"] == 1 and record["actual_cost_usd"] > 0
    assert scores["llm_score"].is_finite().all()
    for f in tmp_path.rglob("*"):
        if f.is_file():
            data = f.read_bytes()
            assert secret.encode() not in data, f"secret leaked into {f}"
            assert b"gm-test-SECRET" not in data
    assert secret not in caplog.text


def test_contamination_flags_use_cutoff_year() -> None:
    _, tasks = _toy_shortlist()
    flags = build_contamination_table(tasks, "gpt-4.1-mini", "2024-06-01")
    d = dict(zip(flags["regime"], flags["contamination"]))
    assert d == {"cal_2022": "possible", "ood_frontier": "clean"}
    flags_late = build_contamination_table(tasks, "m", "2025-03-01")
    assert dict(zip(flags_late["regime"], flags_late["contamination"]))["ood_frontier"] == "possible"
