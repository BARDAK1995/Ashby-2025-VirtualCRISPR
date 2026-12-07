"""Packaging gates: orchestrator CLI, pyproject metadata, and .gitignore coverage."""

from __future__ import annotations

import fnmatch
import importlib
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

PKG_DIR = Path(__file__).resolve().parents[1]
ROOT = PKG_DIR.parent


# ----------------------------------------------------------------------------- run_round5
def test_run_round5_imports_without_side_effects(monkeypatch):
    monkeypatch.delenv("VCRISPR_USE_CURATED_CARDS", raising=False)
    log_path = PKG_DIR / "round5_run.log"
    before = log_path.stat().st_mtime if log_path.exists() else None
    heavy = ("vcrispr.benchmark.build_v2", "vcrispr.models.set_ranker", "vcrispr.engine.tensor_store", "torch")
    preloaded = {m for m in heavy if m in sys.modules}

    sys.modules.pop("vcrispr.reporting.run_round5", None)
    mod = importlib.import_module("vcrispr.reporting.run_round5")

    assert callable(mod.main)
    assert "VCRISPR_USE_CURATED_CARDS" not in os.environ
    after = log_path.stat().st_mtime if log_path.exists() else None
    assert before == after, "importing run_round5 must not touch the log file"
    newly = {m for m in heavy if m in sys.modules} - preloaded
    assert not newly, f"stage modules must be imported lazily, got {newly}"


def test_run_round5_help_subprocess():
    proc = subprocess.run(
        [sys.executable, "-m", "vcrispr.reporting.run_round5", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
    )
    assert proc.returncode == 0, proc.stderr
    for flag in ("--with-external", "--llm-backend", "--llm-preset", "--skip-build-v2", "--skip-diagnostics"):
        assert flag in proc.stdout


def test_run_round5_stage_order_and_flags(capsys):
    from vcrispr.reporting import run_round5 as r5

    assert r5.STAGE_NAMES == [
        "build_v2", "external", "tensor_store", "baselines", "set_ranker",
        "retriever", "hybrid", "llm", "diagnostics",
    ]
    parse = r5.build_parser().parse_args
    assert r5.plan_stages(parse([])) == [
        "build_v2", "tensor_store", "baselines", "set_ranker", "retriever", "hybrid", "diagnostics",
    ]
    full = r5.plan_stages(parse(["--with-external", "--llm-backend", "mock", "--skip-baselines"]))
    assert "external" in full and "llm" in full and "baselines" not in full
    assert full.index("external") < full.index("tensor_store") and full.index("llm") < full.index("diagnostics")
    assert r5.plan_stages(parse(["--only", "diagnostics"])) == ["diagnostics"]
    with pytest.raises(SystemExit):
        parse(["--llm-backend", "bogus"])
    assert r5.main(["--dry-run"]) == 0
    assert "build_v2 -> tensor_store" in capsys.readouterr().out


def test_missing_optional_stage_gives_clear_error(monkeypatch):
    from vcrispr.reporting import run_round5 as r5

    monkeypatch.setattr(r5, "_module_exists", lambda name: False)
    args = r5.build_parser().parse_args(["--with-external", "--llm-backend", "mock"])
    with pytest.raises(r5.StageUnavailableError, match="vcrispr.external"):
        r5.stage_external(args)
    with pytest.raises(r5.StageUnavailableError, match="run_llm_stage2"):
        r5.stage_llm(args)
    with pytest.raises(r5.StageUnavailableError, match="diagnostics_r5"):
        r5.stage_diagnostics(args)


# ----------------------------------------------------------------------------- pyproject
def test_pyproject_declares_deps_extras_and_scripts():
    data = tomllib.loads((PKG_DIR / "pyproject.toml").read_text(encoding="utf-8"))
    proj = data["project"]
    dep_names = {d.split(">")[0].split("=")[0].split("[")[0].strip().lower() for d in proj["dependencies"]}
    assert {"torch", "matplotlib", "pillow", "numpy", "polars", "httpx"} <= dep_names
    extras = proj["optional-dependencies"]
    assert any(d.startswith("fair-esm") for d in extras["esm"])
    assert "llm" in extras
    scripts = proj["scripts"]
    assert scripts["vcrispr-round5"] == "vcrispr.reporting.run_round5:main"
    assert scripts["vcrispr-llm-stage2"] == "vcrispr.agents.run_llm_stage2:main"
    assert (PKG_DIR / proj["readme"]).exists()
    assert data["tool"]["setuptools"]["package-dir"] == {"vcrispr": "."}


# ----------------------------------------------------------------------------- .gitignore
def _ignored(path: str, patterns: list[str]) -> bool:
    """Minimal gitignore evaluator (last match wins, supports '!', trailing '/', '**')."""
    result = False
    parts = path.split("/")
    for pat in patterns:
        neg = pat.startswith("!")
        p = pat[1:] if neg else pat
        dir_only = p.endswith("/")
        p = p.rstrip("/")
        anchored = "/" in p
        cands = []
        if anchored:
            # match the path itself or any of its parent directories
            cands = ["/".join(parts[: i + 1]) for i in range(len(parts))]
            hit = any(fnmatch.fnmatchcase(c, p) or fnmatch.fnmatchcase(c, p.replace("/**", "/*")) for c in cands)
        else:
            segs = parts[:-1] if dir_only else parts
            hit = any(fnmatch.fnmatchcase(s, p) for s in segs)
        if hit:
            result = not neg
    return result


@pytest.fixture(scope="module")
def gitignore_patterns() -> list[str]:
    lines = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")]


@pytest.mark.parametrize(
    "path",
    [
        "vcrispr/.venv/Lib/site-packages/x.py",
        "vcrispr/data_v2/tensor_store/genes.pt",
        "vcrispr/data_v2/predictions_rag/summer_train_0.parquet",
        "vcrispr/data_v2/master_leaderboard.parquet",
        "vcrispr/data_external/depmap/CRISPR_gene_effect.csv",
        "vcrispr/data_v2_round3_backup/a.parquet",
        "vcrispr/data_v2_round4_backup/a.parquet",
        "vcrispr/round5_run.log",
        "Ashby-Competition-2025-Team-14/immune-llm-acl/README.md",
        ".env",
        "vcrispr/.env",
    ],
)
def test_gitignore_excludes(path, gitignore_patterns):
    assert _ignored(path, gitignore_patterns), path


@pytest.mark.parametrize(
    "path",
    [
        "LICENSE",
        "NOTICE.md",
        "README.md",
        "vcrispr/reporting/run_round5.py",
        "vcrispr/pyproject.toml",
        "vcrispr/README.md",
        "vcrispr/data_v2/master_leaderboard.csv",
        "vcrispr/docs/VIRTUALCRISPR_COMPLETE_REPORT.pdf",
    ],
)
def test_gitignore_keeps_source(path, gitignore_patterns):
    assert not _ignored(path, gitignore_patterns), path


def test_gitignore_matches_real_git_if_available():
    """Cross-check with `git check-ignore` when git is on PATH (read-only command)."""
    try:
        proc = subprocess.run(
            ["git", "check-ignore", "--no-index", "-q", "vcrispr/data_v2/x.parquet"],
            cwd=ROOT, capture_output=True, timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        pytest.skip("git not available")
    if proc.returncode == 128:
        pytest.skip("not a git work tree")
    assert proc.returncode == 0
    keep = subprocess.run(
        ["git", "check-ignore", "--no-index", "-q", "vcrispr/data_v2/master_leaderboard.csv"],
        cwd=ROOT, capture_output=True, timeout=30,
    )
    assert keep.returncode == 1, "master_leaderboard.csv should stay tracked"


# ----------------------------------------------------------------------------- raw-input folder
def _archive_acl_dir_in_fresh_interpreter(acl_env: str | None) -> Path:
    env = {k: v for k, v in os.environ.items() if k != "VCRISPR_ACL_DIR"}
    if acl_env is not None:
        env["VCRISPR_ACL_DIR"] = acl_env
    proc = subprocess.run(
        [sys.executable, "-c", "import vcrispr; print(vcrispr.ARCHIVE_ACL_DIR)"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        env={**env, "PYTHONPATH": str(ROOT), "PYTHONIOENCODING": "utf-8"},
    )
    assert proc.returncode == 0, proc.stderr
    return Path(proc.stdout.strip())


def test_archive_acl_dir_env_override(tmp_path):
    """VCRISPR_ACL_DIR replaces the raw-input folder; without it the default (git-ignored above) stays."""
    default = ROOT / "Ashby-Competition-2025-Team-14" / "immune-llm-acl"
    assert _archive_acl_dir_in_fresh_interpreter(None) == default
    assert _archive_acl_dir_in_fresh_interpreter(str(tmp_path)) == tmp_path
