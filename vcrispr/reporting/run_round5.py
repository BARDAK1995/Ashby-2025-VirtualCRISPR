"""Round 5 orchestrator: one command that rebuilds every artifact.

Stage order (mirrors ``run_round4.py``)::

    build_v2 -> [external] -> tensor_store -> baselines -> set_ranker
             -> summer retriever -> hybrid/step2b -> [llm stage2] -> diagnostics

All stage modules are imported lazily inside their stage functions, so this file
imports cleanly (and ``--help`` works) even if a stage module is missing or broken.
Importing this module has no side effects: environment variables and the log file
are only touched inside :func:`main`.

Examples::

    python -m vcrispr.reporting.run_round5                       # core pipeline
    python -m vcrispr.reporting.run_round5 --with-external       # + external gene features
    python -m vcrispr.reporting.run_round5 --llm-backend mock    # + LLM stage 2 (offline mock)
    python -m vcrispr.reporting.run_round5 --only diagnostics    # a single stage
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import inspect
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Callable, Sequence

PACKAGE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_LOG_PATH = PACKAGE_DIR / "round5_run.log"

LLM_BACKENDS = ("none", "mock", "openai", "ollama", "gemini")
LLM_PRESETS = ("pilot", "full")

logger = logging.getLogger("vcrispr.round5")


class StageUnavailableError(RuntimeError):
    """Raised when an optional stage's module or entry point is not present."""


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def _module_exists(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _resolve_entry(module_name: str, candidates: Sequence[str]) -> Callable:
    if not _module_exists(module_name):
        raise StageUnavailableError(f"module '{module_name}' not found")
    mod = importlib.import_module(module_name)
    for attr in candidates:
        fn = getattr(mod, attr, None)
        if callable(fn):
            return fn
    raise StageUnavailableError(f"module '{module_name}' has none of the entry points {list(candidates)}")


def _call_cli_entry(fn: Callable, argv: list[str]):
    """Call a ``main``-style entry point, passing ``argv`` only when appropriate."""
    try:
        params = [
            p
            for p in inspect.signature(fn).parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.VAR_POSITIONAL)
        ]
    except (TypeError, ValueError):
        params = []
    if params:
        accepts_argv = params[0].name in ("argv", "args", "cli_args") or params[0].kind == params[0].VAR_POSITIONAL
        if argv or accepts_argv:
            return fn(argv)
        if all(p.default is not p.empty for p in params):
            return fn()
        return fn(argv)
    old_argv = sys.argv
    sys.argv = [getattr(fn, "__module__", "stage")] + argv
    try:
        return fn()
    finally:
        sys.argv = old_argv


def _short(obj, limit: int = 600) -> str:
    try:
        s = json.dumps(obj, default=str)
    except Exception:  # noqa: BLE001
        s = repr(obj)
    return s if len(s) <= limit else s[:limit] + "...<truncated>"


# --------------------------------------------------------------------------------------
# Stages
# --------------------------------------------------------------------------------------
def stage_build_v2(args) -> str:
    from vcrispr.benchmark.build_v2 import build_all_v2_artifacts

    return "build_v2 summary: " + _short(build_all_v2_artifacts())


def stage_external(args) -> str:
    """Fetch -> ESM embed -> gene features. Requires the ``vcrispr.external`` package."""
    if not _module_exists("vcrispr.external"):
        raise StageUnavailableError(
            "--with-external requested but package 'vcrispr.external' is not installed/created. "
            "Implement vcrispr/external/{fetch_external,esm_embed,gene_features}.py or drop --with-external."
        )
    steps = [
        ("vcrispr.external.fetch_external", ("main", "fetch_all", "run")),
        ("vcrispr.external.esm_embed", ("main", "embed_all", "run")),
        ("vcrispr.external.gene_features", ("main", "build_gene_features", "build", "run")),
    ]
    done = []
    for mod_name, cands in steps:
        if mod_name.endswith("esm_embed") and args.skip_esm:
            logger.info("  external: skipping %s (--skip-esm)", mod_name)
            continue
        fn = _resolve_entry(mod_name, cands)
        t = time.perf_counter()
        _call_cli_entry(fn, [])
        done.append(f"{mod_name.rsplit('.', 1)[-1]}={time.perf_counter() - t:.1f}s")
    return "external features built: " + ", ".join(done)


def stage_tensor_store(args) -> str:
    from vcrispr.engine.tensor_store import build_tensor_store

    build_tensor_store()
    # Invalidate the retrieval cache built on the previous splits.
    from vcrispr import DATA_V2_DIR

    n = 0
    cache_dir = DATA_V2_DIR / "predictions_rag"
    if cache_dir.exists():
        for f in cache_dir.glob("summer_train_*"):
            f.unlink()
            n += 1
    return f"tensor_store built; retrieval cache cleared ({n} files)"


def stage_baselines(args) -> str:
    from vcrispr.models.baselines import run_all_baselines

    b = run_all_baselines() or {}
    return (
        f"baselines done: b2_best_iteration={b.get('b2_best_iteration')} "
        f"blend={b.get('b2_gbdt_blend_weight')}"
    )


def stage_set_ranker(args) -> str:
    from vcrispr.models.set_ranker import run_set_ranker_suite

    r = run_set_ranker_suite() or {}
    return (
        "set ranker done: ensemble seeds="
        + _short(r.get("ensemble_seeds"))
        + " | ablation seeds="
        + _short(r.get("ablation_seeds"))
    )


def stage_retriever(args) -> str:
    from vcrispr.rag.summer_retriever import build_and_score_summer_knn

    build_and_score_summer_knn()
    return "retrieval scored"


def stage_hybrid(args) -> str:
    from vcrispr.reporting.run_step2b_final import run_all

    run_all()
    return "hybrid + leaderboard done"


def stage_llm(args) -> str:
    if args.llm_backend == "none":
        return "LLM stage 2 disabled (--llm-backend none)"
    try:
        fn = _resolve_entry("vcrispr.agents.run_llm_stage2", ("main",))
    except StageUnavailableError as exc:
        raise StageUnavailableError(
            f"--llm-backend {args.llm_backend} requested but LLM stage 2 is unavailable: {exc}"
        ) from exc
    argv = ["--backend", args.llm_backend, "--preset", args.llm_preset]
    if args.llm_budget_usd is not None:
        argv += ["--budget-usd", str(args.llm_budget_usd)]
    _call_cli_entry(fn, argv)
    return f"LLM stage 2 done (backend={args.llm_backend}, preset={args.llm_preset})"


def stage_diagnostics(args) -> str:
    try:
        fn = _resolve_entry("vcrispr.reporting.diagnostics_r5", ("main", "run_diagnostics"))
    except StageUnavailableError as exc:
        raise StageUnavailableError(f"diagnostics unavailable: {exc}") from exc
    _call_cli_entry(fn, [])
    return "diagnostics_r5 done"


# (name, function, description, optional)
STAGES: list[tuple[str, Callable, str, bool]] = [
    ("build_v2", stage_build_v2, "rebuild PMID-disjoint, time-ordered splits (cal_fit / cal_conf)", False),
    ("external", stage_external, "external gene features (needs --with-external)", True),
    ("tensor_store", stage_tensor_store, "VRAM tensor store + clear retrieval cache", False),
    ("baselines", stage_baselines, "Ridge / LightGBM baselines", False),
    ("set_ranker", stage_set_ranker, "neural set ranker ensemble + ablations", False),
    ("retriever", stage_retriever, "SUMMER kNN retriever", False),
    ("hybrid", stage_hybrid, "hybrid meta-judge and master leaderboard (step2b)", False),
    ("llm", stage_llm, "LLM stage 2 re-ranking (needs --llm-backend != none)", True),
    ("diagnostics", stage_diagnostics, "Round 5 paired diagnostics", False),
]
STAGE_NAMES = [s[0] for s in STAGES]


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="vcrispr-round5",
        description="Rebuild every Round 5 artifact: " + " -> ".join(STAGE_NAMES),
    )
    for name, _fn, desc, optional in STAGES:
        if not optional:
            p.add_argument(f"--skip-{name.replace('_', '-')}", action="store_true", help=f"skip: {desc}")
    p.add_argument("--with-external", action="store_true", help="run the external-data stage (vcrispr.external)")
    p.add_argument("--skip-esm", action="store_true", help="with --with-external: skip ESM-2 embedding step")
    p.add_argument("--llm-backend", choices=LLM_BACKENDS, default="none", help="LLM stage 2 backend (default: none)")
    p.add_argument("--llm-preset", choices=LLM_PRESETS, default="pilot", help="LLM stage 2 scope (default: pilot)")
    p.add_argument("--llm-budget-usd", type=float, default=None, help="hard spend cap forwarded to LLM stage 2")
    p.add_argument("--only", choices=STAGE_NAMES, nargs="+", default=None, help="run only these stages")
    p.add_argument("--continue-on-error", action="store_true", help="log stage failures and keep going")
    p.add_argument("--log-file", type=Path, default=DEFAULT_LOG_PATH, help=f"log file (default: {DEFAULT_LOG_PATH})")
    p.add_argument("--dry-run", action="store_true", help="print the stage plan and exit without running anything")
    return p


def plan_stages(args) -> list[str]:
    selected = []
    for name, _fn, _desc, _opt in STAGES:
        if args.only is not None and name not in args.only:
            continue
        if name == "external" and not args.with_external:
            continue
        if name == "llm" and args.llm_backend == "none":
            continue
        if getattr(args, f"skip_{name}", False):
            continue
        selected.append(name)
    return selected


def _setup_logging(log_file: Path) -> None:
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s [%(elapsed)8.1fs] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    t0 = time.perf_counter()

    class _Elapsed(logging.Filter):
        def filter(self, record):
            record.elapsed = time.perf_counter() - t0
            return True

    sh = logging.StreamHandler(sys.stdout)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    for h in (sh, fh):
        h.setFormatter(fmt)
        h.addFilter(_Elapsed())
        logger.addHandler(h)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    stages = plan_stages(args)

    if args.dry_run:
        print("Round 5 stage plan: " + (" -> ".join(stages) if stages else "(nothing selected)"))
        return 0

    # Leakage guard: hand-curated gene cards stay disabled for every stage.
    os.environ["VCRISPR_USE_CURATED_CARDS"] = "0"
    _setup_logging(args.log_file)
    logger.info("=== Round 5 run start | stages: %s | argv=%s", " -> ".join(stages), list(argv or sys.argv[1:]))

    fn_by_name = {s[0]: s[1] for s in STAGES}
    failures: list[str] = []
    t_all = time.perf_counter()
    for name in stages:
        t = time.perf_counter()
        logger.info("--> %s", name)
        try:
            msg = fn_by_name[name](args)
            logger.info("<-- %s ok (%.1fs): %s", name, time.perf_counter() - t, msg)
        except FileNotFoundError as exc:
            # Missing inputs (for example the raw files build_v2 lists): the message says what to do.
            logger.error("<-- %s FAILED (%.1fs): %s", name, time.perf_counter() - t, exc)
            failures.append(name)
            if not args.continue_on_error:
                break
        except Exception as exc:  # noqa: BLE001
            logger.exception("<-- %s FAILED (%.1fs): %s", name, time.perf_counter() - t, exc)
            failures.append(name)
            if not args.continue_on_error:
                break
    logger.info(
        "=== Round 5 run end (%.1fs) | failed: %s", time.perf_counter() - t_all, ", ".join(failures) or "none"
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
