"""Figures 1-6 of ``docs/VIRTUALCRISPR_COMPLETE_REPORT.tex`` (also used by the slides).

Run::

    python -m vcrispr.reporting.report_figures [--data-dir PATH] [--out-dir PATH]

Inputs (read only, all git-ignored). ``--data-dir`` is a ``data_v2`` folder (default
``vcrispr.DATA_V2_DIR``); the other inputs are its siblings, as in the package layout:

* ``<data-dir>``: ground truth, screen metadata, legacy runs, predictions, telemetry, diagnostics
* ``<data-dir>/../data_v2_round3_backup``, ``..._round4_backup``, ``..._round5a_backup``: earlier rounds
* ``<data-dir>/../data_external``: external gene features and their provenance
* ``<data-dir>/../round5_run.log``: stage run times of the Round 5-B run

Outputs: ``fig1`` to ``fig6`` as PNG (400 dpi) and PDF in ``--out-dir`` (default ``docs/figures``).
Nothing is cached and nothing is written into the data folders.

Every drawn number is computed from these inputs, except the two 2025 reference values in
``LEGACY_2025`` and the GPU capacity in ``GPU_MEMORY_MIB``, which exist in no data file.

Figures are drawn at 1.4 times the report text width (letter paper, 0.78 in margins) and saved
without a tight bounding box, so the drawn font sizes below are the sizes the owner's figure rule
checks: axis labels >= 14 pt, ticks >= 12 pt, titles >= 16 pt, legends and annotations >= 12 pt.
"""

from __future__ import annotations

import argparse
import json
import re
import textwrap
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import polars as pl
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from vcrispr import DATA_V2_DIR, PACKAGE_DIR
from vcrispr.benchmark.metrics import _expected_hits_at_k

DEFAULT_OUT_DIR = PACKAGE_DIR / "docs" / "figures"

# ----------------------------------------------------------------------------- layout and type
REPORT_TEXT_WIDTH_IN = 8.5 - 2 * 0.78  # \usepackage[margin=0.78in]{geometry} on letter paper
FIG_W = 1.4 * REPORT_TEXT_WIDTH_IN
PNG_DPI = 400

FS_SUPTITLE = 17.0
FS_TITLE = 16.0
FS_LABEL = 14.0
FS_TICK = 12.0
FS_TEXT = 12.0  # legends, annotations, bar values

STYLE = {
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#F8FAFC",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "axes.titlesize": FS_TITLE,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelsize": FS_LABEL,
    "axes.labelcolor": "#0F172A",
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "xtick.labelsize": FS_TICK,
    "ytick.labelsize": FS_TICK,
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.7,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": FS_TEXT,
    "legend.frameon": True,
    "legend.facecolor": "#FFFFFF",
    "legend.edgecolor": "#CBD5E1",
    "legend.fontsize": FS_TEXT,
    "legend.title_fontsize": FS_TEXT,
    "figure.titlesize": FS_SUPTITLE,
    "figure.titleweight": "bold",
    "figure.constrained_layout.h_pad": 0.06,
    "figure.constrained_layout.w_pad": 0.06,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.hashsalt": "vcrispr",
}

# ----------------------------------------------------------------------------- reference values
# 2025 reference values from the 2025 code, with another model, other data and other hardware.
# The 143.4 s loader parse and the 468 s A100 training epoch are values from the 2025 team's run log.
# They are in no data file and cannot be reproduced from this repository.
# The 2025 loader memory (22,442 MB) was measured in 2025 with the 2025 loader. It is stored as the
# constant legacy_rss_mb in vcrispr/engine/tensor_store.py and read here from the tensor-store manifest.
LEGACY_2025 = {"loader_parse_sec": 143.4, "a100_sec_per_epoch": 468.0}
# Memory of the GPU named in the set-ranker telemetry (NVIDIA specification of the RTX 4070 Ti).
GPU_MEMORY_MIB = {"NVIDIA GeForce RTX 4070 Ti": 12 * 1024}

# ----------------------------------------------------------------------------- models
PALETTE = {
    "vcrispr_v2_simple_hybrid": "#0284C7",
    "vcrispr_v2_summer_hybrid": "#1E3A8A",
    "vcrispr_v2_ensemble": "#0D9488",
    "vcrispr_v2_no_moddrop": "#7C3AED",
    "summer_knn": "#D97706",
    "b2_lgbm_multimodal": "#E11D48",
    "b1_kronecker_ridge": "#EA580C",
    "b0_hit_prior": "#64748B",
}
MODEL_LABELS = {
    "vcrispr_v2_simple_hybrid": "Simple hybrid (ModDrop + kNN)",
    "vcrispr_v2_summer_hybrid": "Hybrid fusion (Platt)",
    "vcrispr_v2_ensemble": "Set ranker, ModDrop 0.4",
    "vcrispr_v2_no_moddrop": "Set ranker, no ModDrop",
    "summer_knn": "SUMMER kNN retrieval",
    "b2_lgbm_multimodal": "LightGBM ranker (b2)",
    "b1_kronecker_ridge": "Kronecker ridge (b1)",
    "b0_hit_prior": "Hit prior (b0)",
}
MODEL_SHORT = {
    "vcrispr_v2_simple_hybrid": "Simple hyb.",
    "vcrispr_v2_summer_hybrid": "Hybrid",
    "vcrispr_v2_ensemble": "ModDrop",
    "vcrispr_v2_no_moddrop": "No-ModDrop",
    "summer_knn": "SUMMER",
    "b2_lgbm_multimodal": "LightGBM",
    "b1_kronecker_ridge": "Ridge",
    "b0_hit_prior": "Prior",
}
MODEL_ORDER = list(PALETTE)
PREDICTION_FILES = {
    "vcrispr_v2_simple_hybrid": "predictions_rag",
    "vcrispr_v2_summer_hybrid": "predictions_rag",
    "vcrispr_v2_ensemble": "predictions_models",
    "vcrispr_v2_no_moddrop": "predictions_models",
    "summer_knn": "predictions_rag",
    "b2_lgbm_multimodal": "predictions_models",
    "b1_kronecker_ridge": "predictions_models",
    "b0_hit_prior": "predictions_models",
}
# Model names used in diagnostics_r5.json.
DIAG_NAME = {
    "vcrispr_v2_simple_hybrid": "simple_hybrid",
    "vcrispr_v2_summer_hybrid": "hybrid",
    "vcrispr_v2_ensemble": "moddrop",
    "vcrispr_v2_no_moddrop": "no_moddrop",
    "summer_knn": "summer_knn",
    "b2_lgbm_multimodal": "lgbm",
    "b1_kronecker_ridge": "ridge",
}

KS = [10, 20, 30, 50, 75, 100, 150, 200, 250]
TOPK_REGIMES = ["ood_temporal_2023", "ood_cell", "ood_modality", "ood_frontier", "simple_v2"]
REGIME_NAMES = {
    "ood_temporal_2023": "Temporal OOD",
    "ood_cell": "Unseen cell lines",
    "ood_modality": "Modality shift",
    "ood_frontier": "Frontier",
    "difficult_task_b": "difficult_task_b",
    "simple_v2": "simple_v2",
}

# ----------------------------------------------------------------------------- legacy (2025) runs
# Figure 1B/1C compare models under one prompt: the 0-shot runs of the 2025 model-comparison study
# (same harness and template for every model, all tasks of the regime). Grok's two 1-shot runs of
# its prompt study are added in 1C; they cover fewer tasks, which the tick labels state.
SIMPLE_0SHOT_RUNS = {
    "gpt-4.1-mini": "HEAD:openai/modelComparison/gpt41mini-simple_0-shot_41min",
    "gpt-5-mini": "HEAD:openai/modelComparison/benchmark-simple-gpt5-mini-0shot",
    "gpt-5-nano": "HEAD:openai/modelComparison/benchmark-simple-gpt5-nano-0shot",
    "gpt-4o-mini": "HEAD:openai/modelComparison/benchmark-simple-gpt4o-mini-0shot",
}
SIMPLE_RUN_STYLE = {
    "gpt-4.1-mini": ("#1E3A8A", "o"),
    "gpt-5-mini": ("#0D9488", "^"),
    "gpt-5-nano": ("#7C3AED", "v"),
    "gpt-4o-mini": ("#DC2626", "P"),
}
DIFFICULT_RUNS = [  # (run_id, prompt label, bar colour)
    ("HEAD:openai/modelComparison/benchmark-difficult-gpt4o-mini-0shot::difficult_task_b", "0-shot", "#DC2626"),
    ("HEAD:openai/modelComparison/benchmark-difficult-grok-4-fast-non-reasoning-0shot::difficult_task_b",
     "0-shot", "#EA580C"),
    ("HEAD:xai/grok-4-fast-non-reasoning_PROMTstudy/1-shot-pos::difficult_task_b", "1-shot-pos", "#F59E0B"),
    ("HEAD:xai/grok-4-fast-non-reasoning_PROMTstudy/1-shot-neg::difficult_task_b", "1-shot-neg", "#FBBF24"),
    ("HEAD:openai/modelComparison/benchmark-difficult-gpt5-mini-0shot::difficult_task_b", "0-shot", "#2563EB"),
    ("HEAD:openai/modelComparison/benchmark-difficult-gpt5-nano-0shot::difficult_task_b", "0-shot", "#7C3AED"),
]
FAMILY_SHORT = {"grok-4-fast-non-reasoning": "grok-4-fast"}
# Figure 1A groups.
ACQUIESCENT_FPR = 0.70
CONSERVATIVE_FPR = 0.25
CONSERVATIVE_FAMILIES = ("gpt-5", "gpt-4.1")
# Prompts that replace the Yes/No answer words by neutral words ('Valid'/'Invalid', 'Apple'/'Banana')
# on gpt-4o-mini, and the plain 0-shot prompt they modify.
NEUTRAL_TOKEN_PROMPTS = ("benchmark-simple-0shot-valid", "benchmark-simple-0shot-apple")
NEUTRAL_BASE_PROMPT = "benchmark-simple-0shot"


# ============================================================================= inputs
def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _require(paths: list[Path]) -> None:
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "report_figures needs the git-ignored data tree (build it with "
            "`python -m vcrispr.reporting.run_round5`). Missing:\n  " + "\n  ".join(missing)
        )


def _topk_summary(gt_exp: pl.DataFrame, pred_path: Path) -> dict[str, dict[int, dict[str, float]]]:
    """Per-task EF@K (expected hits under score ties), summarized over tasks with >= 1 hit."""
    preds = pl.read_parquet(pred_path).select(["screen_id", "direction", "entrez_id", "score"])
    joined = gt_exp.join(preds, on=["screen_id", "direction", "entrez_id"], how="inner")
    out: dict[str, dict[int, dict[str, float]]] = {}
    for reg in TOPK_REGIMES:
        sub = joined.filter(pl.col("regimes") == reg).sort(["screen_id", "direction", "entrez_id"])
        ef_by_k: dict[int, list[float]] = {k: [] for k in KS}
        for task in sub.partition_by(["screen_id", "direction"], maintain_order=True):
            y = task["is_hit"].to_numpy()
            s = task["score"].to_numpy()
            n_pos = float(np.sum(y))
            if y.size == 0 or n_pos == 0:
                continue
            base_rate = n_pos / y.size
            for k in KS:
                hits, k_eff = _expected_hits_at_k(y, s, k)
                ef_by_k[k].append((hits / k_eff) / base_rate if k_eff > 0 else 0.0)
        out[reg] = {}
        for k in KS:
            v = np.asarray(ef_by_k[k], dtype=np.float64)
            out[reg][k] = {
                "n_tasks": int(v.size),
                "mean": float(v.mean()),
                "sem": float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else 0.0,
                "median": float(np.median(v)),
            }
    return out


def _round5_stage_times(log_path: Path) -> tuple[dict[str, float], float]:
    text = log_path.read_text(encoding="utf-8")
    stages = {m.group(1): float(m.group(2)) for m in re.finditer(r"<-- (\w+) ok \(([\d.]+)s\)", text)}
    total = re.search(r"=== Round 5 run end \(([\d.]+)s\)", text)
    if not stages or total is None:
        raise ValueError(f"no stage times found in {log_path}")
    return stages, float(total.group(1))


def load_inputs(data_dir: Path) -> dict[str, Any]:
    """Read everything the six figures draw. Read only; nothing is cached."""
    data_dir = Path(data_dir)
    root = data_dir.parent
    rounds = {
        "r3": root / "data_v2_round3_backup",
        "r4": root / "data_v2_round4_backup",
        "r5a": root / "data_v2_round5a_backup",
    }
    ext_dir = root / "data_external"
    log_path = root / "round5_run.log"
    pred_paths = {m: data_dir / sub / f"{m}.parquet" for m, sub in PREDICTION_FILES.items()}
    _require(
        [
            data_dir / "ground_truth.parquet",
            data_dir / "screens_meta.parquet",
            data_dir / "leaderboard_legacy.parquet",
            data_dir / "legacy_predictions.parquet",
            data_dir / "master_leaderboard.parquet",
            data_dir / "diagnostics_r5.json",
            data_dir / "diagnostics_r5_per_task.parquet",
            data_dir / "predictions_models" / "set_ranker_telemetry.json",
            data_dir / "predictions_models" / "baselines_telemetry.json",
            data_dir / "tensor_store" / "manifest.json",
            *[p / "master_leaderboard.parquet" for p in rounds.values()],
            ext_dir / "gene_features_external.parquet",
            ext_dir / "gene_features_provenance.json",
            ext_dir / "esm2_coverage.json",
            log_path,
            *pred_paths.values(),
        ]
    )

    gt = pl.read_parquet(data_dir / "ground_truth.parquet")
    gt_exp = gt.explode("regimes").filter(pl.col("regimes").is_in(TOPK_REGIMES))
    topk = {m: _topk_summary(gt_exp, p) for m, p in pred_paths.items()}

    ml_cols = ["run_id", "regime", "n_screen_tasks", "ef_at_50", "atr", "generation"]
    ml = {
        "r5b": pl.read_parquet(data_dir / "master_leaderboard.parquet"),
        **{r: pl.read_parquet(p / "master_leaderboard.parquet") for r, p in rounds.items()},
    }
    ml = {r: df.select([c for c in ml_cols if c in df.columns]) for r, df in ml.items()}

    gt_exp_all = gt.explode("regimes")
    regime_stats = {}
    for reg in REGIME_NAMES:
        sub = gt_exp_all.filter(pl.col("regimes") == reg)
        regime_stats[reg] = {
            "n_tasks": sub.select(["screen_id", "direction"]).unique().height,
            "n_screens": sub["screen_id"].n_unique(),
            "n_rows": sub.height,
            "hit_rate": float(sub["is_hit"].mean()),
        }

    ext = pl.read_parquet(ext_dir / "gene_features_external.parquet")
    ext_cov = (
        ext.group_by("species_taxid")
        .agg(
            pl.len().alias("n_genes"),
            pl.col("has_esm").sum().alias("n_esm"),
            pl.col("has_depmap").sum().alias("n_depmap"),
            pl.col("has_string").sum().alias("n_string"),
        )
        .sort("species_taxid")
    )
    stage_times, run_total = _round5_stage_times(log_path)

    return {
        "gt": gt,
        "screens_meta": pl.read_parquet(data_dir / "screens_meta.parquet"),
        "legacy_leaderboard": pl.read_parquet(data_dir / "leaderboard_legacy.parquet"),
        "legacy_predictions": pl.read_parquet(data_dir / "legacy_predictions.parquet"),
        "ml": ml,
        "topk": topk,
        "regime_stats": regime_stats,
        "diag": _read_json(data_dir / "diagnostics_r5.json"),
        "per_task": pl.read_parquet(data_dir / "diagnostics_r5_per_task.parquet"),
        "set_ranker": _read_json(data_dir / "predictions_models" / "set_ranker_telemetry.json"),
        "baselines": _read_json(data_dir / "predictions_models" / "baselines_telemetry.json"),
        "manifest": _read_json(data_dir / "tensor_store" / "manifest.json"),
        "ext_coverage": {int(r["species_taxid"]): r for r in ext_cov.to_dicts()},
        "ext_provenance": _read_json(ext_dir / "gene_features_provenance.json"),
        "esm2": _read_json(ext_dir / "esm2_coverage.json"),
        "stage_times": stage_times,
        "run_total_sec": run_total,
    }


# ============================================================================= helpers
def _new_figure(height: float) -> Figure:
    return Figure(figsize=(FIG_W, height), layout="constrained")


def _style_axis(ax, grid_axis: str = "both") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis=grid_axis, linestyle="-", alpha=0.85, zorder=0)
    ax.set_axisbelow(True)


def _rows(fig: Figure, height_ratios: list[float]) -> list[Figure]:
    """One subfigure per row, so each row is laid out on its own and long tick labels in one row do
    not shift the axes of another."""
    return list(fig.subfigures(len(height_ratios), 1, height_ratios=height_ratios))


def _panel_title(letter: str | None, title: str) -> str:
    """Panel title with its report letter ('A. ...'); the slides draw single panels without one."""
    return f"{letter}. {title}" if letter else title


def _signed(v: float, fmt: str = "+.2f") -> str:
    """Number with a typographic minus sign."""
    return format(v, fmt).replace("-", "−")


def _one_row(df: pl.DataFrame, what: str) -> dict[str, Any]:
    if df.height != 1:
        raise ValueError(f"expected exactly one row for {what}, found {df.height}")
    return df.row(0, named=True)


def _diag_row(diag: dict, key: str, **match: Any) -> dict[str, Any]:
    rows = [r for r in diag[key] if all(r.get(k) == v for k, v in match.items())]
    if len(rows) != 1:
        raise ValueError(f"expected one {key} row for {match}, found {len(rows)}")
    return rows[0]


def save_figure(fig: Figure, out_dir: Path, stem: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png, pdf = out_dir / f"{stem}.png", out_dir / f"{stem}.pdf"
    fig.savefig(png, dpi=PNG_DPI, facecolor="#FFFFFF")
    fig.savefig(pdf, facecolor="#FFFFFF", metadata={"CreationDate": None, "ModDate": None})
    return [png, pdf]


# ============================================================================= figure 1
def make_fig1(inp: dict[str, Any]) -> Figure:
    """Legacy 2025 LLM runs: TPR/FPR, 'Yes' rate by Entrez-ID quartile, two-direction 'Yes' rate."""
    fig = _new_figure(12.6)
    top, bottom = _rows(fig, [1.8, 1.0])
    ax1, ax2 = top.subplots(1, 2, width_ratios=[1.1, 1.0])
    ax3 = bottom.subplots()
    fig1_roc(ax1, inp, top, "A")
    fig1_entrez_quartile(ax2, inp, top, "B")
    fig1_both_directions(ax3, inp, "C")
    fig.suptitle("2025 single-gene LLM runs, re-scored on the v2 ground truth")
    return fig


def fig1_roc(ax1, inp: dict[str, Any], legend_host, letter: str | None = None) -> None:
    """Figure 1A: every legacy leaderboard row on simple_v2 in ROC space, with iso-MCC contours. The
    legend goes at the lower left of legend_host, the (sub)figure that holds ax1."""
    ll = inp["legacy_leaderboard"]
    gt_simple = inp["gt"].filter(pl.col("in_simple_v2"))
    _style_axis(ax1)
    simple = ll.filter(pl.col("regime") == "simple_v2")
    fam = pl.col("model_family")
    is_cons = fam.str.starts_with(CONSERVATIVE_FAMILIES[0]) | fam.str.starts_with(CONSERVATIVE_FAMILIES[1])
    simple = simple.with_columns(
        pl.when(pl.col("fpr") >= ACQUIESCENT_FPR).then(pl.lit("acq"))
        .when((pl.col("fpr") < CONSERVATIVE_FPR) & is_cons).then(pl.lit("cons"))
        .when(pl.col("prompt_name").is_in(NEUTRAL_TOKEN_PROMPTS)).then(pl.lit("neutral"))
        .otherwise(pl.lit("other"))
        .alias("group")
    )
    p_base = float(gt_simple["is_hit"].mean())
    grid = np.linspace(0.005, 0.995, 220)
    F, T = np.meshgrid(grid, grid)
    tp, fp, fn, tn = p_base * T, (1 - p_base) * F, p_base * (1 - T), (1 - p_base) * (1 - F)
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = np.where(den > 1e-9, (tp * tn - fp * fn) / den, 0.0)
    cs = ax1.contour(F, T, mcc, levels=[0.10, 0.20, 0.30], colors=["#94A3B8", "#64748B", "#475569"],
                     linestyles=":", linewidths=1.0, zorder=1)
    ax1.clabel(cs, fmt={0.10: "MCC 0.1", 0.20: "MCC 0.2", 0.30: "MCC 0.3"}, fontsize=FS_TEXT, inline=True)
    ax1.plot([0, 1], [0, 1], "--", color="#64748B", linewidth=1.2, label="Chance (MCC = 0)", zorder=1)

    def _yes_range(g: pl.DataFrame) -> str:
        return f"{100 * g['pos_rate'].min():.1f} to {100 * g['pos_rate'].max():.1f}%"

    groups = {g: simple.filter(pl.col("group") == g) for g in ("other", "acq", "cons", "neutral")}
    specs = {
        "other": dict(c="#94A3B8", s=42, edgecolors="#475569", linewidths=0.5, alpha=0.8,
                      label=f"Other runs (n = {groups['other'].height})"),
        "acq": dict(c="#DC2626", s=60, edgecolors="#7F1D1D", linewidths=0.7, alpha=0.85,
                    label=f"FPR ≥ {ACQUIESCENT_FPR:.2f}:\n'Yes' {_yes_range(groups['acq'])}"
                          f" (n = {groups['acq'].height})"),
        "cons": dict(c="#2563EB", s=60, edgecolors="#1E3A8A", linewidths=0.7, alpha=0.85,
                     label=f"gpt-5, gpt-4.1 with FPR < {CONSERVATIVE_FPR:.2f}:\n"
                           f"'Yes' {_yes_range(groups['cons'])} (n = {groups['cons'].height})"),
        "neutral": dict(c="#059669", marker="D", s=80, edgecolors="#064E3B", linewidths=0.8,
                        label=f"Neutral answer words (n = {groups['neutral'].height})"),
    }
    for g in ("other", "acq", "cons", "neutral"):
        ax1.scatter(groups[g]["fpr"], groups[g]["recall_tpr"], zorder=4 if g == "neutral" else 3, **specs[g])

    base = _one_row(
        ll.filter((pl.col("regime") == "simple_v2") & (pl.col("prompt_name") == NEUTRAL_BASE_PROMPT)
                  & (pl.col("model_family") == "gpt-4o-mini")).unique(subset=["fpr", "recall_tpr", "mcc"]),
        "the gpt-4o-mini 0-shot base prompt",
    )
    valid = _one_row(simple.filter(pl.col("prompt_name") == NEUTRAL_TOKEN_PROMPTS[0]), "the 'Valid' prompt")
    ax1.annotate("", xy=(valid["fpr"], valid["recall_tpr"]), xytext=(base["fpr"], base["recall_tpr"]),
                 arrowprops=dict(arrowstyle="->", color="#059669", lw=1.6, ls="--",
                                 connectionstyle="arc3,rad=-0.18", shrinkA=6, shrinkB=8), zorder=3)
    ax1.text(0.46, 0.31, f"gpt-4o-mini with\n'Valid'/'Invalid' for\n'Yes'/'No': MCC\n"
                         f"{_signed(base['mcc'])} → {_signed(valid['mcc'])}",
             fontsize=FS_TEXT, color="#065F46", va="top")
    ax1.set_xlim(-0.03, 1.04)
    ax1.set_ylim(-0.03, 1.05)
    ax1.set_xlabel("False positive rate")
    ax1.set_ylabel("True positive rate")
    ax1.set_title(_panel_title(letter, "TPR vs FPR, simple_v2"))
    legend_host.legend(*ax1.get_legend_handles_labels(), loc="outside lower left",
                       title=f"All {simple.height} legacy rows")


def fig1_entrez_quartile(ax2, inp: dict[str, Any], legend_host, letter: str | None = None,
                         legend_loc: str = "outside lower right") -> None:
    """Figure 1B: positive-call ('Yes') rate by Entrez-ID quartile of the simple_v2 rows. The legend
    goes outside legend_host, the (sub)figure that holds ax2, at legend_loc: below the axes in the
    portrait report figure, beside them in a wide slide slot."""
    gt_simple = inp["gt"].filter(pl.col("in_simple_v2"))
    _style_axis(ax2, "y")
    gt_q = gt_simple.with_columns(
        ((pl.col("entrez_id").rank(method="ordinal") - 1) * 4 // pl.len()).clip(0, 3).alias("q_idx")
    )
    lp = inp["legacy_predictions"].filter(
        (pl.col("is_missing") == 0) & pl.col("run_id").is_in(list(SIMPLE_0SHOT_RUNS.values()))
    )
    joined = lp.join(gt_q, on=["screen_id", "direction", "entrez_id"], how="inner")
    x_q = np.arange(4)
    hit = [100 * float(gt_q.filter(pl.col("q_idx") == q)["is_hit"].mean()) for q in range(4)]
    ax2.plot(x_q, hit, "k--", marker="s", markersize=6, linewidth=2.1, zorder=4,
             label=f"True hit rate: {hit[0]:.1f}% → {hit[3]:.1f}%")
    for model, run_id in SIMPLE_0SHOT_RUNS.items():
        r = joined.filter(pl.col("run_id") == run_id)
        if r.height == 0:
            raise ValueError(f"no simple_v2 predictions for {run_id}")
        rates = [100 * float(r.filter(pl.col("q_idx") == q)["pred_hit"].mean()) for q in range(4)]
        col, mk = SIMPLE_RUN_STYLE[model]
        ax2.plot(x_q, rates, color=col, marker=mk, markersize=7, linewidth=2.0, zorder=3,
                 label=f"{model}: {rates[0]:.1f}% → {rates[3]:.1f}%")
    ax2.set_xticks(x_q)
    ax2.set_xticklabels(["Q1\noldest", "Q2", "Q3", "Q4\nnewest"])
    ax2.set_ylim(-4, 105)
    ax2.set_xlabel("Entrez-ID quartile")
    ax2.set_ylabel("'Yes' rate or hit rate (%)")
    ax2.set_title(_panel_title(letter, "'Yes' rate by Entrez ID"))
    legend_host.legend(*ax2.get_legend_handles_labels(), loc=legend_loc, title="0-shot runs, Q1 → Q4")


def fig1_both_directions(ax3, inp: dict[str, Any], letter: str | None = None) -> None:
    """Figure 1C: share of genes called 'Yes' in both directions (ATR) on difficult_task_b."""
    ll = inp["legacy_leaderboard"]
    _style_axis(ax3, "x")
    diff = ll.filter(pl.col("regime") == "difficult_task_b")
    rows = [(_one_row(diff.filter(pl.col("run_id") == rid), rid), lbl, col) for rid, lbl, col in DIFFICULT_RUNS]
    y = np.arange(len(rows))
    atr = [100 * r["atr"] for r, _, _ in rows]
    ax3.barh(y, atr, height=0.62, color=[c for _, _, c in rows], alpha=0.9, edgecolor="#1E293B",
             linewidth=0.6, zorder=3)
    for yi, v in zip(y, atr):
        ax3.text(v + 1.2, yi, f"{v:.1f}%", va="center", ha="left", fontsize=FS_TEXT, color="#1E293B")
    ax3.set_yticks(y)
    ax3.set_yticklabels([
        f"{FAMILY_SHORT.get(r['model_family'], r['model_family'])}, {lbl}: "
        f"{r['n_screen_tasks']} tasks, CSFC {_signed(r['csfc'])}"
        for r, lbl, _ in rows
    ])
    ax3.invert_yaxis()
    ax3.set_xlim(0, 112)
    v2 = inp["ml"]["r5b"].filter((pl.col("generation") == "vcrispr_v2") & (pl.col("regime") == "difficult_task_b"))
    n_zero = v2.filter(pl.col("atr") == 0.0).height
    ax3.text(0.99, 0.04, f"VirtualCRISPR v2: ATR = 0 by construction\n(antisymmetric scores; "
                         f"{n_zero} of {v2.height} models)",
             transform=ax3.transAxes, ha="right", va="bottom", fontsize=FS_TEXT, color="#0F766E",
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFFFF", edgecolor="#CBD5E1"))
    ax3.set_xlabel("Genes called 'Yes' for both +1 and −1 (ATR, %)")
    ax3.set_title(_panel_title(letter, "'Yes' in both directions, difficult_task_b"))


# ============================================================================= figure 2
def make_fig2(inp: dict[str, Any]) -> Figure:
    """Corpus splits by year, signed rank-Gauss target, evaluation regimes."""
    fig = _new_figure(11.4)
    top, bottom = _rows(fig, [1.1, 1.0])
    ax1 = top.subplots()
    ax2, ax3 = bottom.subplots(1, 2, width_ratios=[1.0, 1.15])
    fig2_screens_by_year(ax1, inp, top, "A")
    fig2_target_score(ax2, inp, "B")
    fig2_regimes(ax3, inp, "C")
    fig.suptitle("VirtualCRISPR-Bench v2: corpus splits and evaluation regimes")
    return fig


def fig2_screens_by_year(ax1, inp: dict[str, Any], legend_host, letter: str | None = None) -> None:
    """Figure 2A: screens per publication year, stacked by split. The legend goes below legend_host,
    the (sub)figure that holds ax1."""
    sm = inp["screens_meta"]
    _style_axis(ax1, "y")
    first_year = 2014
    shown = sm.filter(pl.col("year") >= first_year)
    hidden = sm.filter(pl.col("year") < first_year)
    years = list(range(first_year, int(sm["year"].max()) + 1))
    counts = sm.group_by("split").len()
    n_split = {r["split"]: r["len"] for r in counts.to_dicts()}
    n_fold = {r["cal_fold"]: r["len"] for r in sm.group_by("cal_fold").len().to_dicts() if r["cal_fold"]}
    stack = [
        ("train", ["train"], "#3B82F6", f"train ({n_split['train']:,})"),
        ("aux", ["train_aux_species"], "#93C5FD", f"train, aux. species ({n_split['train_aux_species']})"),
        ("cal", ["cal_2022"], "#F59E0B",
         f"cal_2022 ({n_split['cal_2022']}): cal_fit {n_fold['cal_fit']}, cal_conf {n_fold['cal_conf']}"),
        ("test", ["test_ood"], "#0D9488", f"test_ood ({n_split['test_ood']})"),
        ("quar", ["quarantined_sibling", "quarantined_aux"], "#EF4444",
         f"quarantined ({n_split['quarantined_sibling'] + n_split['quarantined_aux']})"),
    ]
    by_year = shown.group_by(["year", "split"]).len()
    lookup = {(r["year"], r["split"]): r["len"] for r in by_year.to_dicts()}
    x = np.arange(len(years))
    bottom = np.zeros(len(years))
    for _, splits, col, lbl in stack:
        c = np.array([sum(lookup.get((yr, s), 0) for s in splits) for yr in years], dtype=float)
        ax1.bar(x, c, bottom=bottom, width=0.72, color=col, label=lbl, edgecolor="#FFFFFF",
                linewidth=0.4, zorder=3)
        bottom += c
    last_train = int(sm.filter(pl.col("split").is_in(["train", "train_aux_species"]))["year"].max())
    ax1.axvline(years.index(last_train) + 0.5, color="#B45309", linestyle="--", linewidth=1.3, zorder=4)
    ax1.text(years.index(last_train) + 0.6, 0.96 * bottom.max(), f"training\nscreens\n≤ {last_train}",
             fontsize=FS_TEXT, color="#92400E", va="top")
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(yr) for yr in years])
    ax1.set_xlabel("Publication year")
    ax1.set_ylabel("Screens")
    ax1.set_title(_panel_title(letter, f"BioGRID-ORCS screens by year and split (n = {sm.height:,})"))
    handles, labels = ax1.get_legend_handles_labels()
    if hidden.height:
        yrs = ", ".join(str(v) for v in sorted(set(hidden["year"].to_list())))
        handles.append(Patch(facecolor="none", edgecolor="none"))
        labels.append(f"not shown: {hidden.height} screen dated {yrs}")
    ax1.set_ylim(0, 1.08 * bottom.max())  # stacked bars pin autoscale to their bottoms; set the top
    legend_host.legend(handles, labels, loc="outside lower center", ncol=2)


def fig2_target_score(ax2, inp: dict[str, Any], letter: str | None = None) -> None:
    """Figure 2B: within-screen signed rank-Gauss target, hits vs non-hits."""
    _style_axis(ax2, "y")
    gz = inp["gt"].filter(pl.col("z_signed").is_not_null())
    z_hit = gz.filter(pl.col("is_hit") == 1)["z_signed"].to_numpy()
    z_non = gz.filter(pl.col("is_hit") == 0)["z_signed"].to_numpy()
    bins = np.linspace(-4.2, 4.2, 57)
    h_non, _ = np.histogram(z_non, bins=bins, density=True)
    h_hit, _ = np.histogram(z_hit, bins=bins, density=True)
    centers, width = 0.5 * (bins[:-1] + bins[1:]), bins[1] - bins[0]
    ax2.bar(centers, h_non, width=width * 0.95, color="#94A3B8", alpha=0.55, zorder=2,
            label=f"Non-hits ({z_non.size / 1e6:.2f} M)")
    ax2.bar(centers, h_hit, width=width * 0.95, color="#0D9488", alpha=0.6, zorder=3,
            label=f"Hits ({z_hit.size / 1e3:.1f} k)")
    ax2.axvline(0.0, color="#334155", linestyle=":", linewidth=1.1, zorder=4)
    ax2.set_xlim(-4.0, 4.0)
    ax2.set_ylim(0, 1.25 * max(h_hit.max(), h_non.max()))
    ax2.set_xlabel("Signed rank-Gauss score $z_{s,g}$")
    ax2.set_ylabel("Density")
    ax2.set_title(_panel_title(letter, "Target score by hit status"))
    ax2.legend(loc="upper left")


def fig2_regimes(ax3, inp: dict[str, Any], letter: str | None = None) -> None:
    """Figure 2C: size and hit rate of each evaluation regime."""
    _style_axis(ax3, "x")
    rs = inp["regime_stats"]
    meta = [
        ("ood_temporal_2023", "Temporal OOD (2023)"),
        ("ood_cell", "Unseen cell lines"),
        ("ood_modality", "Modality shift"),
        ("ood_frontier", "Frontier (−17, −18)"),
        ("difficult_task_b", "difficult_task_b"),
        ("simple_v2", "simple_v2"),
    ]
    y = np.arange(len(meta))
    n_rows = [rs[k]["n_rows"] for k, _ in meta]
    ax3.barh(y, n_rows, height=0.58, color="#1E3A8A", alpha=0.86, zorder=3)
    for yi, n in zip(y, n_rows):
        ax3.text(n * 1.25, yi, f"{n:,}", va="center", ha="left", fontsize=FS_TEXT, color="#1E293B")
    ax3.set_xscale("log")
    ax3.set_xlim(10 ** np.floor(np.log10(min(n_rows))), 10 * max(n_rows))
    ax3.set_yticks(y)
    ax3.set_yticklabels([
        f"{name}\n{rs[k]['n_tasks']} tasks, {100 * rs[k]['hit_rate']:.1f}% hits" for k, name in meta
    ])
    ax3.invert_yaxis()
    ax3.set_xlabel("Gene-screen pairs (log scale)")
    ax3.set_title(_panel_title(letter, "Evaluation regimes"))


# ============================================================================= figure 3
def make_fig3(inp: dict[str, Any]) -> Figure:
    """Round 5-B memory and run time, with the 2025 upstream values as labelled references."""
    gpu = inp["set_ranker"]["gpu_name"]
    fig = _new_figure(10.8)
    top, bottom = _rows(fig, [1.0, 1.25])
    ax1, ax2 = top.subplots(1, 2)
    ax3, ax4 = bottom.subplots(1, 2)
    fig3_memory(ax1, inp, "A")
    fig3_loading(ax2, inp, "B")
    fig3_epoch(ax3, inp, "C")
    fig3_run_time(ax4, inp, "D")
    fig.suptitle(f"Round 5-B memory and run time ({gpu.replace('NVIDIA GeForce ', '')})")
    fig.supxlabel(FIG3_REFERENCE_NOTE, fontsize=FS_TEXT, color="#475569")
    return fig


FIG3_REFERENCE_NOTE = ("Hatched bars: values from the upstream 2025 code (another model, other data and hardware),\n"
                       "shown as references, not as like-for-like comparisons.")
_REF_BAR = dict(color="#FCA5A5", hatch="//", edgecolor="#991B1B", linewidth=0.8)  # 2025 reference bars


def _hbars(ax, items: list[tuple[str, float, dict]]) -> np.ndarray:
    y = np.arange(len(items))
    for yi, (_, v, style) in zip(y, items):
        ax.barh(yi, v, height=0.58, alpha=0.92, zorder=3, **style)
    ax.set_yticks(y)
    ax.set_yticklabels([n for n, _, _ in items])
    ax.invert_yaxis()
    return y


def fig3_memory(ax1, inp: dict[str, Any], letter: str | None = None) -> None:
    """Figure 3A: memory. The manifest's legacy RSS is in decimal MB (it is divided by obs_bytes / 1e6)."""
    sr, tm = inp["set_ranker"], inp["manifest"]
    seeds_md, seeds_no = sr["ensemble_seeds"], sr["ablation_seeds"]
    mib = 1024.0 * 1024.0
    _style_axis(ax1, "x")
    legacy_mib = float(tm["legacy_rss_mb"]) * 1e6 / mib
    peak = max(float(r["peak_vram_mib"]) for r in seeds_md + seeds_no)
    mem = [
        ("2025 loader,\nhost RAM", legacy_mib, _REF_BAR),
        ("v2 CSR\nobservations", tm["obs_store_bytes"] / mib, dict(color="#0D9488")),
        ("R5-B store\nin VRAM", float(sr["vram_store_allocated_mib"]), dict(color="#0284C7")),
        ("R5-B peak\ntraining VRAM", peak, dict(color="#1E3A8A")),
    ]
    ym = _hbars(ax1, mem)
    for yi, (_, v, _) in zip(ym, mem):
        ax1.text(v + 0.02 * legacy_mib, yi, f"{v:,.0f}", va="center", fontsize=FS_TEXT, color="#1E293B")
    cap = GPU_MEMORY_MIB[sr["gpu_name"]]
    ax1.axvline(cap, color="#64748B", linestyle="--", linewidth=1.3, zorder=2)
    ax1.text(cap + 0.02 * legacy_mib, len(mem) - 0.5, f"GPU memory\n{cap:,} MiB", ha="left", va="bottom",
             fontsize=FS_TEXT, color="#475569")
    ax1.set_xlim(0, 1.3 * legacy_mib)
    ax1.set_xlabel("Memory (MiB)")
    ax1.set_title(_panel_title(letter, "Memory"))


def fig3_loading(ax2, inp: dict[str, Any], letter: str | None = None) -> None:
    """Figure 3B: data loading."""
    sr, tm = inp["set_ranker"], inp["manifest"]
    _style_axis(ax2, "x")
    load = [
        ("2025 loader,\npandas parse", LEGACY_2025["loader_parse_sec"], _REF_BAR),
        ("v2 store build\n(incl. external)", float(tm["total_build_sec"]), dict(color="#D97706")),
        ("R5-B store\ncopy to GPU", float(sr["vram_store_load_ms"]) / 1000.0, dict(color="#0D9488")),
    ]
    yl = _hbars(ax2, load)
    for yi, (_, v, _) in zip(yl, load):
        ax2.text(v * 1.25, yi, f"{v:.1f} s" if v >= 1 else f"{v:.2f} s", va="center", fontsize=FS_TEXT,
                 color="#1E293B")
    ax2.set_xscale("log")
    ax2.set_xlim(0.2, 3000)
    ax2.set_xlabel("Seconds (log scale)")
    ax2.set_title(_panel_title(letter, "Data loading"))


def fig3_epoch(ax3, inp: dict[str, Any], letter: str | None = None) -> None:
    """Figure 3C: one training epoch and one full scoring pass."""
    seeds_md = inp["set_ranker"]["ensemble_seeds"]
    _style_axis(ax3, "x")
    n_pairs = inp["gt"].height
    ep = [
        ("2025 classifier,\nA100 epoch", LEGACY_2025["a100_sec_per_epoch"], _REF_BAR),
        ("R5-B set ranker,\nModDrop epoch", float(np.mean([r["mean_sec_per_epoch"] for r in seeds_md])),
         dict(color="#0D9488")),
        (f"R5-B scoring of\n{n_pairs / 1e6:.2f} M pairs",
         float(np.mean([r["full_eval_infer_ms"] for r in seeds_md])) / 1000.0, dict(color="#1E3A8A")),
    ]
    ye = _hbars(ax3, ep)
    for yi, (_, v, _) in zip(ye, ep):
        ax3.text(v * 1.25, yi, f"{v:,.0f} s" if v >= 100 else f"{v:.2f} s", va="center", fontsize=FS_TEXT,
                 color="#1E293B")
    ax3.set_xscale("log")
    ax3.set_xlim(1.0, 9000)
    ax3.set_xlabel("Seconds (log scale)")
    ax3.set_title(_panel_title(letter, "Training and scoring"))


def fig3_run_time(ax4, inp: dict[str, Any], letter: str | None = None) -> None:
    """Figure 3D: Round 5-B run time by component (telemetry and the run log)."""
    sr, bt = inp["set_ranker"], inp["baselines"]
    seeds_md, seeds_no = sr["ensemble_seeds"], sr["ablation_seeds"]
    _style_axis(ax4, "x")
    st = inp["stage_times"]
    n_ep = int(sr["epochs_per_seed"])
    items = [
        ("Hit prior b0", float(bt["b0_fit_infer_sec"]), dict(color=PALETTE["b0_hit_prior"])),
        ("Kronecker ridge b1", float(bt["b1_fit_infer_sec"]), dict(color=PALETTE["b1_kronecker_ridge"])),
        ("LightGBM b2", float(bt["b2_fit_infer_sec"]), dict(color=PALETTE["b2_lgbm_multimodal"])),
        (f"Set ranker, ModDrop\n({len(seeds_md)} seeds × {n_ep} epochs)",
         sum(r["total_train_sec"] for r in seeds_md), dict(color=PALETTE["vcrispr_v2_ensemble"])),
        (f"Set ranker, no ModDrop\n({len(seeds_no)} seeds × {n_ep} epochs)",
         sum(r["total_train_sec"] for r in seeds_no), dict(color=PALETTE["vcrispr_v2_no_moddrop"])),
        ("SUMMER kNN stage", st["retriever"], dict(color=PALETTE["summer_knn"])),
        ("Hybrid stage", st["hybrid"], dict(color=PALETTE["vcrispr_v2_summer_hybrid"])),
        ("Diagnostics stage", st["diagnostics"], dict(color="#94A3B8")),
    ]
    yd = _hbars(ax4, items)
    top_v = max(v for _, v, _ in items)
    for yi, (_, v, _) in zip(yd, items):
        ax4.text(v + 0.02 * top_v, yi, f"{v:.1f} s", va="center", fontsize=FS_TEXT, color="#1E293B")
    ax4.set_xlim(0, 1.3 * top_v)
    ax4.set_xlabel(f"Seconds (whole run {inp['run_total_sec']:,.0f} s)")
    ax4.set_title(_panel_title(letter, "Round 5-B run time"))


# ============================================================================= figure 4
def make_fig4(inp: dict[str, Any]) -> Figure:
    """Round 5-B EF@K curves and EF@50 per regime for the eight models."""
    fig = _new_figure(12.4)
    axd = fig.subplot_mosaic([["A", "B"], ["C", "D"], ["E", "F"]])
    for key, reg in (("A", "ood_temporal_2023"), ("B", "ood_cell"), ("C", "ood_modality")):
        fig4_ef_curves(axd[key], inp, reg, key)
    fig4_ef50_temporal_modality(axd["D"], inp, "D")
    fig4_ef50_cell(axd["E"], inp, "E")
    fig4_ef50_frontier_simple(axd["F"], inp, "F")
    fig.legend(handles=fig4_legend_handles(), loc="outside lower center", ncol=3)
    fig.suptitle(f"Round 5-B enrichment of {len(MODEL_ORDER)} models on {len(TOPK_REGIMES)} evaluation regimes")
    return fig


def _topk_n_tasks(tk: dict, reg: str) -> int:
    counts = {tk[m][reg][50]["n_tasks"] for m in MODEL_ORDER}
    if len(counts) != 1:
        raise ValueError(f"models disagree on the task count of {reg}: {counts}")
    return counts.pop()


def fig4_ef_curves(ax, inp: dict[str, Any], reg: str, letter: str | None = None) -> None:
    """Figure 4A to 4C: mean EF@K against K for the eight models on one regime."""
    tk = inp["topk"]
    _style_axis(ax)
    for m in MODEL_ORDER:
        bold = m in ("vcrispr_v2_simple_hybrid", "vcrispr_v2_ensemble", "vcrispr_v2_no_moddrop",
                     "b1_kronecker_ridge")
        ax.plot(KS, [tk[m][reg][k]["mean"] for k in KS], color=PALETTE[m],
                linewidth=2.3 if bold else 1.6, linestyle="--" if m == "b0_hit_prior" else "-",
                marker="o" if m in ("vcrispr_v2_simple_hybrid", "vcrispr_v2_ensemble",
                                    "b1_kronecker_ridge") else None,
                markersize=4.5, zorder=4 if m.startswith("vcrispr") else 3)
    ax.axhline(1.0, color="#64748B", linestyle=":", linewidth=1.0, zorder=1)
    ax.axvline(50, color="#94A3B8", linestyle="--", linewidth=0.9, zorder=1)
    ax.set_xlim(KS[0], KS[-1])
    ax.set_xlabel("K (top-ranked genes)")
    ax.set_ylabel("Mean EF@K")
    ax.set_title(_panel_title(letter, f"{REGIME_NAMES[reg]} ({_topk_n_tasks(tk, reg)} tasks)"))


def _fig4_grouped(ax, tk: dict, regs: list[str]) -> None:
    """EF@50 mean +- SEM bars of the eight models, grouped by regime, with median stars."""
    w = 0.095
    x = np.arange(len(regs))
    for i, m in enumerate(MODEL_ORDER):
        off = x + (i - (len(MODEL_ORDER) - 1) / 2) * w
        ax.bar(off, [tk[m][r][50]["mean"] for r in regs], width=w * 0.88,
               yerr=[tk[m][r][50]["sem"] for r in regs], capsize=1.8, color=PALETTE[m], alpha=0.9,
               error_kw={"elinewidth": 0.9, "ecolor": "#334155"}, zorder=3)
        ax.scatter(off, [tk[m][r][50]["median"] for r in regs], color="#FFFFFF", edgecolors="#0F172A",
                   marker="*", s=50, linewidths=0.8, zorder=5)
    ax.axhline(1.0, color="#64748B", linestyle=":", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{REGIME_NAMES[r]}\n({_topk_n_tasks(tk, r)} tasks)" for r in regs])
    ax.set_ylabel("EF@50, mean ± SEM")


def fig4_ef50_temporal_modality(ax, inp: dict[str, Any], letter: str | None = None) -> None:
    """Figure 4D: EF@50 of the eight models on temporal OOD and modality shift."""
    _style_axis(ax, "y")
    _fig4_grouped(ax, inp["topk"], ["ood_temporal_2023", "ood_modality"])
    ax.set_ylim(0, 11.2)
    ax.set_title(_panel_title(letter, "EF@50: temporal, modality"))


def fig4_ef50_cell(ax, inp: dict[str, Any], letter: str | None = None) -> None:
    """Figure 4E: EF@50 of the eight models on unseen cell lines, mean +- SEM and median."""
    tk = inp["topk"]
    _style_axis(ax, "y")
    xc = np.arange(len(MODEL_ORDER))
    means = [tk[m]["ood_cell"][50]["mean"] for m in MODEL_ORDER]
    sems = [tk[m]["ood_cell"][50]["sem"] for m in MODEL_ORDER]
    meds = [tk[m]["ood_cell"][50]["median"] for m in MODEL_ORDER]
    ax.bar(xc, means, width=0.62, yerr=sems, capsize=2.8, color=[PALETTE[m] for m in MODEL_ORDER], alpha=0.9,
           error_kw={"elinewidth": 1.0, "ecolor": "#334155"}, zorder=3)
    ax.scatter(xc, meds, color="#FFFFFF", edgecolors="#0F172A", marker="*", s=60, linewidths=0.9, zorder=5)
    for xi, (v, s, md) in enumerate(zip(means, sems, meds)):
        ax.text(xi, v + s + 0.3, f"{v:.1f}\n({md:.1f})", ha="center", va="bottom", fontsize=FS_TEXT,
                color="#1E293B")
    ax.axhline(1.0, color="#64748B", linestyle=":", linewidth=1.0)
    ax.set_xticks(xc)
    ax.set_xticklabels([MODEL_SHORT[m] for m in MODEL_ORDER], rotation=35, ha="right")
    ax.set_ylim(0, 22.5)
    ax.set_ylabel("EF@50, mean (median)")
    ax.set_title(_panel_title(letter, f"EF@50: unseen cells ({_topk_n_tasks(tk, 'ood_cell')} tasks)"))


def fig4_ef50_frontier_simple(ax, inp: dict[str, Any], letter: str | None = None) -> None:
    """Figure 4F: EF@50 of the eight models on the frontier screens and simple_v2."""
    tk = inp["topk"]
    _style_axis(ax, "y")
    _fig4_grouped(ax, tk, ["ood_frontier", "simple_v2"])
    sv = [tk[m]["simple_v2"][50]["mean"] for m in MODEL_ORDER]
    ax.text(1.0, 2.3, f"simple_v2 means\n{min(sv):.2f} to {max(sv):.2f}", ha="center", va="bottom",
            fontsize=FS_TEXT, color="#475569")
    ax.set_ylim(0, 6.8)
    ax.set_title(_panel_title(letter, "EF@50: frontier, simple_v2"))


def fig4_legend_handles() -> list:
    """Legend entries of figure 4: one colour patch per model and the median star."""
    handles = [Patch(color=PALETTE[m], label=MODEL_LABELS[m]) for m in MODEL_ORDER]
    handles.append(Line2D([0], [0], marker="*", color="w", markerfacecolor="#FFFFFF", markeredgecolor="#0F172A",
                          markersize=11, label="Median over tasks"))
    return handles


# ============================================================================= figure 5
def make_fig5(inp: dict[str, Any]) -> Figure:
    """Round 3 -> 4 corrections and ood_cell EF@50 across rounds with the single-hit task."""
    ml = inp["ml"]

    def ef50(rnd: str, run_id: str, regime: str) -> float:
        return float(_one_row(ml[rnd].filter((pl.col("run_id") == run_id) & (pl.col("regime") == regime)),
                              f"{rnd} {run_id} {regime}")["ef_at_50"])

    def n_tasks(rnd: str, regime: str) -> int:
        return int(ml[rnd].filter(pl.col("regime") == regime)["n_screen_tasks"].max())

    fig = _new_figure(10.8)
    top, bottom = _rows(fig, [1.0, 1.15])
    ax1 = top.subplots()
    ax2 = bottom.subplots()

    # --- A: EF@50 in Round 3 and Round 4 for the runs each fix changed
    _style_axis(ax1, "x")
    cell = f"{n_tasks('r3', 'ood_cell')} → {n_tasks('r4', 'ood_cell')} tasks"
    items = [
        ("Frontier, hybrid fusion\n(curated gene cards removed)", "vcrispr_v2_summer_hybrid", "ood_frontier"),
        ("Frontier, SUMMER kNN\n(curated gene cards removed)", "summer_knn", "ood_frontier"),
        (f"Unseen cells, hybrid fusion\n(derivative lines removed, {cell})", "vcrispr_v2_summer_hybrid", "ood_cell"),
        (f"Unseen cells, ModDrop\n(derivative lines removed, {cell})", "vcrispr_v2_ensemble", "ood_cell"),
        ("Temporal OOD, LightGBM\n(1 → 200 boosting rounds)", "b2_lgbm_multimodal", "ood_temporal_2023"),
    ]
    for i, (_, run, reg) in enumerate(items):
        v3, v4 = ef50("r3", run, reg), ef50("r4", run, reg)
        col = "#DC2626" if v4 < v3 else "#0D9488"
        ax1.plot([v3, v4], [i, i], color=col, linewidth=2.6, zorder=2)
        ax1.scatter([v3], [i], color="#94A3B8", edgecolors="#334155", s=90, zorder=3)
        ax1.scatter([v4], [i], color=col, edgecolors="#0F172A", s=100, zorder=4)
        ax1.text(max(v3, v4) + 0.6, i, f"{v3:.2f} → {v4:.2f}", va="center", fontsize=FS_TEXT, color="#1E293B")
    ax1.set_yticks(np.arange(len(items)))
    ax1.set_yticklabels([lbl for lbl, _, _ in items])
    ax1.invert_yaxis()
    ax1.set_xlim(0, 27.5)
    ax1.set_xlabel("EF@50")
    ax1.set_title("A. EF@50 before and after each fix")
    dot = dict(marker="o", linestyle="none", markersize=10, markeredgecolor="#0F172A")
    ax1.legend(handles=[Line2D([0], [0], color="#94A3B8", label="Round 3", **dot),
                        Line2D([0], [0], color="#DC2626", label="Round 4, lower", **dot),
                        Line2D([0], [0], color="#0D9488", label="Round 4, higher", **dot)],
               loc="lower right")

    # --- B: ood_cell mean EF@50 by round, and Round 5-B without the single-hit task
    _style_axis(ax2, "y")
    diag = inp["diag"]
    models = [("vcrispr_v2_ensemble", "#0F766E"), ("vcrispr_v2_no_moddrop", "#5B21B6"), ("b1_kronecker_ridge", "#C2410C")]
    sens = {m: _diag_row(diag, "ood_cell_outlier_sensitivity", round="r5b", model=DIAG_NAME[m]) for m, _ in models}
    n_all = {s["n_all"] for s in sens.values()}
    n_ex = {s["n_all"] - s["n_single_pos_excluded"] for s in sens.values()}
    if len(n_all) != 1 or len(n_ex) != 1:
        raise ValueError("ood_cell sensitivity rows disagree on task counts")
    n_all_v, n_ex_v = n_all.pop(), n_ex.pop()
    cats = ["Round 4", "Round 5-A", f"Round 5-B\n({n_all_v} tasks)", f"Round 5-B without\nsingle-hit task ({n_ex_v})"]
    xb = np.arange(len(cats))
    w = 0.27
    for j, (m, tcol) in enumerate(models):
        vals = [ef50("r4", m, "ood_cell"), ef50("r5a", m, "ood_cell"), ef50("r5b", m, "ood_cell"),
                sens[m]["ef50_ex_single_mean"]]
        off = xb + (j - 1) * w
        ax2.bar(off, vals, width=w * 0.92, color=PALETTE[m], alpha=0.92, label=MODEL_LABELS[m], zorder=3)
        for xv, v in zip(off, vals):
            ax2.text(xv, v + 0.3, f"{v:.1f}", ha="center", va="bottom", fontsize=FS_TEXT, color=tcol)
    pt = inp["per_task"].filter((pl.col("regime") == "ood_cell") & (pl.col("n_pos") == 1))
    tasks = pt.select(["screen_id", "direction"]).unique()
    task = _one_row(tasks, "the ood_cell single-hit task")
    rnd_name = {"r4": "R4", "r5a": "R5-A", "r5b": "R5-B"}
    in_top = pt.filter((pl.col("ef_at_50") > 0) & pl.col("model").is_in([DIAG_NAME[m] for m, _ in models])
                       & pl.col("round").is_in(list(rnd_name)))
    order = {DIAG_NAME[m]: i for i, (m, _) in enumerate(models)}
    hits = sorted(in_top.select(["round", "model"]).unique().to_dicts(),
                  key=lambda r: (list(rnd_name).index(r["round"]), order[r["model"]]))
    short = {DIAG_NAME[m]: MODEL_SHORT[m] for m, _ in models}
    ef_single = float(in_top["ef_at_50"].max())
    sa = diag["seed_auprc"]["r5b"]
    note = "\n".join([
        f"Single-hit task: screen {task['screen_id']}, direction {_signed(task['direction'], '+d')}.",
        f"EF@50 = {ef_single:.0f} when its one hit is in the top 50:",
        *textwrap.wrap(", ".join(f"{rnd_name[h['round']]} {short[h['model']]}" for h in hits) + ".", 40),
        "R5-B seed spread of best cal_fit AUPRC:",
        f"ModDrop {sa['ensemble_seeds_spread']:.3f}, no ModDrop {sa['ablation_seeds_spread']:.3f}.",
    ])
    ax2.text(0.99, 0.97, note, transform=ax2.transAxes, ha="right", va="top", fontsize=FS_TEXT,
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFFFF", edgecolor="#CBD5E1", alpha=0.95))
    ax2.set_xticks(xb)
    ax2.set_xticklabels(cats)
    ax2.set_ylim(0, 25)
    ax2.set_ylabel("Mean EF@50, unseen cells")
    ax2.set_title("B. Unseen cell lines: mean EF@50 by round")
    ax2.legend(loc="upper left")

    fig.suptitle("Round 3 → 4 corrections and unseen-cell EF@50 by round")
    return fig


# ============================================================================= figure 6
def make_fig6(inp: dict[str, Any]) -> Figure:
    """External feature coverage, checkpoint criterion, temporal medians by round, conformal FDP."""
    fig = _new_figure(12.6)
    top, bottom = _rows(fig, [1.0, 1.25])
    ax1, ax2 = top.subplots(1, 2, width_ratios=[1.0, 1.25])
    ax3, ax4 = bottom.subplots(1, 2)
    fig6_feature_coverage(ax1, inp, "A")
    fig6_checkpoint(ax2, inp, "B")
    fig6_temporal_by_round(ax3, inp, bottom, "C")
    fig6_conformal_fdp(ax4, inp, bottom, "D")
    fig.suptitle("Round 5 diagnostics")
    return fig


def fig6_feature_coverage(ax1, inp: dict[str, Any], letter: str | None = None) -> None:
    """Figure 6A: coverage of the external gene features by species."""
    _style_axis(ax1, "y")
    cov, prov, esm = inp["ext_coverage"], inp["ext_provenance"], inp["esm2"]
    dm = prov["depmap"]
    feats = [
        ("n_esm", f"ESM-2\n({esm['dim']}-d)"),
        ("n_depmap", f"DepMap {dm['release'].split()[-1]}\n({dm['lines_excluded']} lines\nexcluded)"),
        ("n_string", prov["string"]["release"].replace(" ", "\n")),
    ]
    xa = np.arange(len(feats))
    w = 0.38
    for j, (tax, name, col, tcol) in enumerate([(9606, "Human", "#1E3A8A", "#1E3A8A"),
                                                 (10090, "Mouse", "#0D9488", "#0F766E")]):
        c = cov[tax]
        pct = [100.0 * c[k] / c["n_genes"] for k, _ in feats]
        off = xa + (j - 0.5) * w
        ax1.bar(off, pct, width=w, color=col, alpha=0.92, label=f"{name} ({c['n_genes']:,} genes)", zorder=3)
        for xv, p in zip(off, pct):
            ax1.text(xv, p + 1.5, f"{p:.0f}%", ha="center", va="bottom", fontsize=FS_TEXT, color=tcol)
    ax1.set_xticks(xa)
    ax1.set_xticklabels([n for _, n in feats])
    ax1.set_ylim(0, 125)
    ax1.set_yticks(range(0, 101, 20))
    ax1.set_ylabel("Catalog genes covered (%)")
    ax1.set_title(_panel_title(letter, "External gene features"))
    ax1.legend(loc="upper right", ncol=1)


def fig6_checkpoint(ax2, inp: dict[str, Any], letter: str | None = None) -> None:
    """Figure 6B: per-epoch cal_fit AUPRC of the Round 5-B ModDrop seeds, both checkpoint criteria."""
    diag, sr = inp["diag"], inp["set_ranker"]
    _style_axis(ax2)
    seeds = sr["ensemble_seeds"]
    epochs = np.arange(1, len(seeds[0]["epoch_cal_fit_auprc"]) + 1)
    seed_cols = ["#0D9488", "#0284C7", "#7C3AED"]
    for i, s in enumerate(seeds):
        ax2.plot(epochs, s["epoch_cal_fit_auprc"], color=seed_cols[i], linewidth=2.1, marker="o", markersize=3.5,
                 label=f"Seed {s['seed']}, per task", zorder=4)
        ax2.plot(epochs, s["epoch_cal_fit_pooled_auprc"], color="#DC2626" if i == 0 else "#FCA5A5",
                 linewidth=1.8 if i == 0 else 1.1, linestyle="--", alpha=0.9 if i == 0 else 0.6,
                 label=f"Pooled, {len(seeds)} seeds" if i == 0 else None, zorder=3)
        b = s["best_epoch"]
        ax2.scatter([b], [s["epoch_cal_fit_auprc"][b - 1]], color=seed_cols[i], edgecolors="#0F172A", s=80, zorder=5)
    runs_a = diag["seed_auprc"]["r5a"]["ensemble_seeds"] + diag["seed_auprc"]["r5a"]["ablation_seeds"]
    runs_b = diag["seed_auprc"]["r5b"]["ensemble_seeds"] + diag["seed_auprc"]["r5b"]["ablation_seeds"]
    n_ep1 = sum(r["best_epoch"] == 1 for r in runs_a)
    eps_b = [r["best_epoch"] for r in runs_b]
    ax2.text(0.98, 0.97,
             f"Best epoch (circles):\nR5-A, pooled: epoch 1 in {n_ep1} of {len(runs_a)} runs\n"
             f"R5-B, mean per task: epochs {min(eps_b)} to {max(eps_b)}",
             transform=ax2.transAxes, ha="right", va="top", fontsize=FS_TEXT, color="#0F172A",
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFFFF", edgecolor="#CBD5E1"))
    # cal_fit tasks with ground-truth rows (the fold lists more screens than have rows).
    n_fit = (inp["gt"].filter(pl.col("screen_id").is_in(diag["cal_folds"]["cal_fit"]))
             .select(["screen_id", "direction"]).unique().height)
    ax2.set_xlim(1, len(epochs))
    ax2.set_ylim(0, 0.175)
    ax2.set_xlabel("Epoch, R5-B set ranker (ModDrop)")
    ax2.set_ylabel(f"cal_fit AUPRC ({n_fit} tasks)")
    ax2.set_title(_panel_title(letter, "Checkpoint criterion"))
    ax2.legend(loc="upper right", bbox_to_anchor=(0.98, 0.72), borderaxespad=0.0)


def _diag_leaderboard(diag: dict) -> dict[tuple[str, str, str], dict[str, Any]]:
    return {(r["round"], r["regime"], r["model"]): r for r in diag["leaderboard"]}


def fig6_temporal_by_round(ax3, inp: dict[str, Any], legend_host, letter: str | None = None) -> None:
    """Figure 6C: temporal OOD median EF@50 by round. The legend goes at the lower left of
    legend_host, the (sub)figure that holds ax3."""
    _style_axis(ax3, "y")
    lb = _diag_leaderboard(inp["diag"])
    rounds = ["r4", "r5a", "r5b"]
    focus = ["vcrispr_v2_simple_hybrid", "vcrispr_v2_summer_hybrid", "vcrispr_v2_ensemble", "b1_kronecker_ridge"]
    r4_has_simple = ("r4", "ood_temporal_2023", DIAG_NAME[focus[0]]) in lb
    round_lbls = ["Round 4" + ("" if r4_has_simple else "\n(no simple hybrid)"), "Round 5-A", "Round 5-B"]
    xc = np.arange(len(rounds))
    wc = 0.2
    n_temporal = {lb[k]["n_tasks"] for k in lb if k[1] == "ood_temporal_2023"}
    for i, m in enumerate(focus):
        vals = [lb.get((rn, "ood_temporal_2023", DIAG_NAME[m]), {}).get("ef50_median") for rn in rounds]
        off = xc + (i - 1.5) * wc
        ax3.bar(off, [v or 0.0 for v in vals], width=wc * 0.9, color=PALETTE[m], alpha=0.92,
                label=MODEL_LABELS[m], zorder=3)
        for xv, v in zip(off, vals):
            if v is not None:
                ax3.text(xv, v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=FS_TEXT, color="#1E293B",
                         rotation=90)
    ax3.axhline(1.0, color="#64748B", linestyle=":", linewidth=1.0)
    ax3.set_xticks(xc)
    ax3.set_xticklabels(round_lbls)
    ax3.set_ylim(0, 3.3)
    ax3.set_ylabel(f"Median EF@50 ({n_temporal.pop()} tasks)")
    ax3.set_title(_panel_title(letter, "Temporal OOD by round"))
    legend_host.legend(*ax3.get_legend_handles_labels(), loc="outside lower left")


def fig6_conformal_fdp(ax4, inp: dict[str, Any], legend_host, letter: str | None = None) -> None:
    """Figure 6D: conformal FDP on temporal OOD (Round 5-B) and the non-hit score tails. The legend
    goes at the lower right of legend_host, the (sub)figure that holds ax4."""
    diag = inp["diag"]
    lb = _diag_leaderboard(diag)
    _style_axis(ax4, "y")
    fdp_models = ["b1_kronecker_ridge", "vcrispr_v2_summer_hybrid", "vcrispr_v2_no_moddrop", "vcrispr_v2_ensemble",
                  "vcrispr_v2_simple_hybrid", "summer_knn"]
    rows = [lb[("r5b", "ood_temporal_2023", DIAG_NAME[m])] for m in fdp_models]
    xd = np.arange(len(fdp_models))
    wd = 0.36
    mac = [r["macro_fdp"] or 0.0 for r in rows]
    poo = [r["pooled_fdp"] for r in rows]
    ax4.bar(xd - wd / 2, mac, width=wd, color="#0284C7", alpha=0.92, label="Macro FDP (mean over tasks)", zorder=3)
    ax4.bar(xd + wd / 2, [p or 0.0 for p in poo], width=wd, color="#DC2626", alpha=0.82,
            label="Pooled FDP (all discoveries)", zorder=3)
    alpha = 0.10
    ax4.axhline(alpha, color="#0F172A", linestyle="--", linewidth=1.2, zorder=4, label=f"Target α = {alpha:.2f}")
    for i, (r, m_v, p_v) in enumerate(zip(rows, mac, poo)):
        if r["total_discoveries"] == 0:
            ax4.text(i, alpha + 0.03, "no discoveries", ha="center", va="bottom", fontsize=FS_TEXT,
                     color="#475569", rotation=90)
            continue
        ax4.text(i - wd / 2, m_v + 0.02, f"{m_v:.2f}", ha="center", va="bottom", fontsize=FS_TEXT,
                 color="#0369A1", rotation=90)
        ax4.text(i + wd / 2, p_v + 0.02, f"{p_v:.2f}", ha="center", va="bottom", fontsize=FS_TEXT,
                 color="#991B1B", rotation=90)
    tails = {(r["round"], r["model"], r["slice"]): r["q9999"] for r in diag["nonhit_tail_diagnostics"]}
    tail_txt = "Non-hit q99.99 score, cal_conf → temporal:\n" + "\n".join(
        f"{MODEL_LABELS[m].split(' (')[0]}: {tails[('r5b', DIAG_NAME[m], 'cal_conf')]:.2f} → "
        f"{tails[('r5b', DIAG_NAME[m], 'ood_temporal_2023')]:.2f}"
        for m in ("vcrispr_v2_simple_hybrid", "vcrispr_v2_summer_hybrid")
    )
    ax4.text(0.02, 0.98, tail_txt, transform=ax4.transAxes, ha="left", va="top", fontsize=FS_TEXT,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFFFFF", edgecolor="#CBD5E1", alpha=0.95))
    ax4.set_xticks(xd)
    ax4.set_xticklabels([MODEL_SHORT[m] for m in fdp_models], rotation=35, ha="right")
    ax4.set_ylim(0, 2.0)
    ax4.set_yticks(np.arange(0, 1.01, 0.2))
    ax4.set_ylabel("FDP, temporal OOD (R5-B)")
    ax4.set_title(_panel_title(letter, f"Conformal FDP, α = {alpha:.2f}"))
    legend_host.legend(*ax4.get_legend_handles_labels(), loc="outside lower right")


# ============================================================================= CLI
FIGURES = [
    ("fig1_legacy_audit_and_fame_bias", make_fig1),
    ("fig2_corpus_and_split_hygiene", make_fig2),
    ("fig3_systems_speed_and_memory", make_fig3),
    ("fig4_round5_ood_benchmark", make_fig4),
    ("fig5_integrity_audit_and_moddrop", make_fig5),
    ("fig6_round5_diagnostics_and_ablation", make_fig6),
]


def build_figures(inp: dict[str, Any]) -> list[tuple[str, Figure]]:
    with matplotlib.rc_context(STYLE):
        return [(stem, make(inp)) for stem, make in FIGURES]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", type=Path, default=DATA_V2_DIR, help="data_v2 folder (read only)")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="where the PNG and PDF files go")
    args = ap.parse_args(argv)
    inp = load_inputs(args.data_dir)
    with matplotlib.rc_context(STYLE):
        for stem, make in FIGURES:
            fig = make(inp)
            for path in save_figure(fig, args.out_dir, stem):
                print(f"wrote {path.name} ({path.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
