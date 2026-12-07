"""Build the image assets of the VirtualCRISPR v2 slide deck.

The deck is vcrispr/docs/VIRTUALCRISPR_V2_PRESENTATION.tex. It reads the images this script
writes from vcrispr/docs/assets/. The script makes four kinds of asset.

1. Charts of the legacy (2025 hackathon) LLM runs: the s6_*, s7_*, s9_*, s10_*, s11_* and
   s12_* PNG files. They are drawn from legacy_predictions.parquet and ground_truth.parquet in
   --data-dir. The same step writes table_values.json, which holds the metric values typed
   into the tables of slides 5 and 15.
2. roc_schematic.png, a schematic of ROC space drawn by draw_roc_schematic. It needs no input.
3. Crops of screenshots of the team's 2025 hackathon deck: team_photos_strip.png (2025 slide 2),
   problem_body.png (slide 3), paper_table8_roc.png (slide 6)
   and magic_prompt_body.png (slide 8). On slides 3 and 6 the 2025 deck showed a third-party
   ROC schematic; the crops replace it with draw_roc_schematic. The screenshots are NOT in the
   repository, so the crops are tracked as files under vcrispr/docs/assets/. To rebuild them,
   pass --deck-screenshots DIR, the folder that holds orig_full_01.png ... orig_full_16.png
   (1200 x 675 px each). Without that option the tracked crops are left unchanged.
4. Panels of the report figures at slide size: s11_entrez_quartile.png, s16_regimes.png,
   s16_memory.png, s17_ef50_cell.png and s18_checkpoint.png. They are drawn by the panel functions
   of report_figures, so they need the same inputs: --data-dir and its sibling folders (see the
   docstring of report_figures).

Usage, with the package installed (pip install -e vcrispr):

    python -m vcrispr.reporting.slide_assets [--data-dir DIR] [--out-dir DIR]
                                             [--deck-screenshots DIR]
"""

from __future__ import annotations

import argparse
import io
import json
import textwrap
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.figure import Figure
from PIL import Image, ImageDraw

from vcrispr import DATA_V2_DIR, PACKAGE_DIR
from vcrispr.reporting import report_figures as rf

DEFAULT_OUT_DIR = PACKAGE_DIR / "docs" / "assets"

# Size in pixels of the 2025-deck screenshots. Every box below is (left, top, right, bottom)
# in these pixels, with right and bottom exclusive.
DECK_SIZE = (1200, 675)

# Area of the third-party ROC schematic on 2025 slides 3 and 6; draw_roc_schematic replaces it.
ROC_BOX_SLIDE3 = (845, 8, 1112, 286)
ROC_BOX_SLIDE6 = (285, 234, 470, 413)

ROC_FIG_INCHES = 4.0


# =============================================================================
# ROC-space schematic
# =============================================================================
def draw_roc_schematic() -> plt.Figure:
    """Draw ROC space: the random-classifier diagonal, a curve above it (better than random),
    a curve below it (worse than random), and the perfect classifier at FPR 0, TPR 1."""
    fpr = np.linspace(0.0, 1.0, 401)
    fig, ax = plt.subplots(figsize=(ROC_FIG_INCHES, ROC_FIG_INCHES))
    ax.plot([0, 1], [0, 1], "--", color="#C81E1E", lw=2.2, zorder=3)
    ax.plot(fpr, 1 - (1 - fpr) ** 2.2, color="#16A34A", lw=2.6, zorder=4)
    ax.plot(fpr, 1 - (1 - fpr) ** (1 / 2.2), color="#D97706", lw=2.6, zorder=4)
    ax.plot([0], [1], "o", color="#1D4ED8", ms=10, clip_on=False, zorder=5)

    ax.text(0.05, 0.96, "Perfect\nclassifier", color="#1D4ED8", fontsize=14, ha="left", va="top")
    ax.text(0.05, 0.66, "Better", color="#16A34A", fontsize=14, fontweight="bold", ha="left", va="bottom")
    ax.text(0.62, 0.10, "Worse", color="#D97706", fontsize=14, fontweight="bold", ha="left", va="bottom")
    ax.text(
        0.50, 0.52, "Random", color="#C81E1E", fontsize=14,
        rotation=45, rotation_mode="anchor", ha="center", va="bottom",
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])
    ax.tick_params(labelsize=12)
    ax.grid(True, alpha=0.3, lw=0.8)
    ax.set_xlabel("False positive rate", fontsize=14)
    ax.set_ylabel("True positive rate", fontsize=14)
    ax.set_title("ROC space", fontsize=16, fontweight="bold", color="#13294B")
    fig.tight_layout()
    return fig


def render_roc_schematic(side_px: int) -> Image.Image:
    """Render draw_roc_schematic as a square RGB image of side_px pixels."""
    fig = draw_roc_schematic()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=side_px / ROC_FIG_INCHES, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    img = Image.open(buf).convert("RGB")
    if img.size != (side_px, side_px):
        img = img.resize((side_px, side_px), Image.LANCZOS)
    return img


def paste_roc_schematic(img: Image.Image, box: tuple[int, int, int, int]) -> None:
    """Paint box white in img and draw the ROC schematic in it, as large as fits, centred."""
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    ImageDraw.Draw(img).rectangle((left, top, right - 1, bottom - 1), fill="white")
    side = min(width, height)
    img.paste(render_roc_schematic(side), (left + (width - side) // 2, top + (height - side) // 2))


# =============================================================================
# Crops of the 2025 hackathon deck
# =============================================================================
def crop_deck_screenshots(shots_dir: Path, out_dir: Path) -> None:
    """Crop the 2025-deck screenshots into the deck assets that come from that deck."""

    def slide(n: int) -> Image.Image:
        img = Image.open(shots_dir / f"orig_full_{n:02d}.png").convert("RGB")
        if img.size != DECK_SIZE:
            raise ValueError(f"orig_full_{n:02d}.png is {img.size}, expected {DECK_SIZE}")
        return img

    slide(2).crop((48, 182, 1176, 540)).save(out_dir / "team_photos_strip.png")

    s3 = slide(3)
    # Blank the 2025 slide title; the deck sets its own frame title.
    ImageDraw.Draw(s3).rectangle((0, 0, 660, 94), fill="white")
    paste_roc_schematic(s3, ROC_BOX_SLIDE3)
    s3.crop((12, 6, 1188, 560)).save(out_dir / "problem_body.png")

    # The team's scatter of the Song et al. 2025 GPT-4o results, with the paper's table inset.
    s6 = slide(6)
    paste_roc_schematic(s6, ROC_BOX_SLIDE6)
    s6.crop((6, 229, 480, 580)).save(out_dir / "paper_table8_roc.png")

    slide(8).crop((24, 114, 1176, 560)).save(out_dir / "magic_prompt_body.png")


# =============================================================================
# Charts of the legacy LLM runs
# =============================================================================
def compute_metrics(df: pl.DataFrame, group_cols: list[str]) -> pl.DataFrame:
    return (
        df.group_by(group_cols)
        .agg(
            [
                pl.len().alias("n"),
                pl.col("is_hit").sum().alias("pos"),
                ((pl.col("pred_hit") == 1) & (pl.col("is_hit") == 1)).sum().alias("tp"),
                ((pl.col("pred_hit") == 1) & (pl.col("is_hit") == 0)).sum().alias("fp"),
                ((pl.col("pred_hit") == 0) & (pl.col("is_hit") == 0)).sum().alias("tn"),
                ((pl.col("pred_hit") == 0) & (pl.col("is_hit") == 1)).sum().alias("fn"),
            ]
        )
        .with_columns(
            [
                (pl.col("tp") / pl.max_horizontal(pl.col("tp") + pl.col("fn"), pl.lit(1))).alias("tpr"),
                (pl.col("fp") / pl.max_horizontal(pl.col("fp") + pl.col("tn"), pl.lit(1))).alias("fpr"),
                (pl.col("tn") / pl.max_horizontal(pl.col("fp") + pl.col("tn"), pl.lit(1))).alias("spec"),
                (pl.col("tp") / pl.max_horizontal(pl.col("tp") + pl.col("fp"), pl.lit(1))).alias("prec"),
                (2 * pl.col("tp") / pl.max_horizontal(2 * pl.col("tp") + pl.col("fp") + pl.col("fn"), pl.lit(1))).alias("f1"),
            ]
        )
        # group_by returns groups in arbitrary order; sorting fixes the legend and drawing order.
        .sort(group_cols)
    )


def style_roc_ax(ax, title: str, lim: tuple[float, float] = (-0.03, 1.03)) -> None:
    ax.plot([0, 1], [0, 1], "--", color="#64748B", lw=1.0, alpha=0.85, zorder=1)
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_title(title, fontsize=9, fontweight="bold", color="#13294B", pad=4)
    ax.set_xlabel("False Positive Rate (FPR)", fontsize=7.5)
    ax.set_ylabel("True Positive Rate (TPR)", fontsize=7.5)
    ax.tick_params(labelsize=7)
    ax.grid(True, alpha=0.25, lw=0.6)


# Panels of the directional HITS_ONLY charts: (screen_id, direction, title).
HITS_PANELS = [(-17, 1, "SCREEN_17 (Fwd)"), (-17, -1, "SCREEN_17 (Inv)"), (-18, -1, "SCREEN_18 (Fwd)"), (-18, 1, "SCREEN_18 (Inv)")]


def load_legacy_runs(data_dir: Path) -> dict[str, pl.DataFrame]:
    """Join the legacy predictions to ground truth and cut the three benchmark scopes."""
    lp = pl.read_parquet(data_dir / "legacy_predictions.parquet")
    gt = pl.read_parquet(data_dir / "ground_truth.parquet")
    j = lp.join(
        gt.select(
            [
                "screen_id",
                "direction",
                "entrez_id",
                "is_hit",
                "in_simple_v2",
                "in_difficult_task_b",
                "in_legacy_exact_filter",
            ]
        ),
        on=["screen_id", "direction", "entrez_id"],
        how="inner",
    )
    simple_j = j.filter(
        (pl.col("benchmark_scope") == "simple_v2")
        & pl.col("in_simple_v2")
        & pl.col("in_legacy_exact_filter")
        & pl.col("screen_id").is_in([1835, 1733, 1885, 1837])
    )
    full_hard_j = j.filter(
        (pl.col("benchmark_scope") == "ood_frontier")
        & pl.col("screen_id").is_in([-17, -18])
        & (
            ((pl.col("screen_id") == -17) & (pl.col("direction") == 1))
            | ((pl.col("screen_id") == -18) & (pl.col("direction") == -1))
        )
    )
    hits_hard_j = j.filter(
        (pl.col("benchmark_scope") == "difficult_task_b")
        & pl.col("in_difficult_task_b")
        & pl.col("screen_id").is_in([-17, -18])
    )
    return {
        "simple_j": simple_j,
        "full_hard_j": full_hard_j,
        "m_simple": compute_metrics(simple_j, ["branch", "model_family", "prompt_name", "screen_id"]),
        "m_full_hard": compute_metrics(full_hard_j, ["branch", "model_family", "prompt_name", "screen_id", "direction"]),
        "m_hits_hard": compute_metrics(hits_hard_j, ["branch", "model_family", "prompt_name", "screen_id", "direction"]),
    }


def write_table_values(runs: dict[str, pl.DataFrame], out_dir: Path) -> None:
    """Write the metric values of the slide 5 and slide 15 tables to table_values.json."""
    m_simple, m_full_hard = runs["m_simple"], runs["m_full_hard"]
    tables: dict[str, list[dict]] = {"slide5_table1": [], "slide15_apple_valid": []}

    # Slide 5: Grok-4-fast (2-shot-neg-pos-enhanced) & GPT-5-mini (0-shot_5_50) on Simple + SCREEN_17
    for fam, pname, label in [
        ("grok-4-fast-non-reasoning", "2-shot-neg-pos-enhanced", "Grok-4-fast (2-shot enh.)"),
        ("gpt-5-mini", "0-shot_5_50", "GPT-5-mini (0-shot 50%)"),
    ]:
        for sid in [1835, 1733, 1885, 1837]:
            r = m_simple.filter(
                (pl.col("model_family") == fam)
                & (pl.col("prompt_name") == pname)
                & (pl.col("screen_id") == sid)
            ).to_dicts()
            if r:
                d = r[0]
                tables["slide5_table1"].append(
                    {
                        "benchmark": "simple",
                        "screen": f"BIOGRID-{sid}",
                        "model": label,
                        "f1": round(d["f1"], 4),
                        "fpr": round(d["fpr"], 4),
                        "tpr": round(d["tpr"], 4),
                        "spec": round(d["spec"], 4),
                    }
                )
    for fam, pname, label in [
        ("gpt-5-mini", "0-shot_5_85", "GPT-5-mini (0-shot 85%)"),
        ("grok-4-fast-non-reasoning", "2-shot-neg-pos-enhanced", "Grok-4-fast (2-shot enh.)"),
    ]:
        r = m_full_hard.filter(
            (pl.col("model_family") == fam) & (pl.col("prompt_name") == pname) & (pl.col("screen_id") == -17)
        ).to_dicts()
        if r:
            d = r[0]
            tables["slide5_table1"].append(
                {
                    "benchmark": "difficult",
                    "screen": "SCREEN_17",
                    "model": label,
                    "f1": round(d["f1"], 4),
                    "fpr": round(d["fpr"], 4),
                    "tpr": round(d["tpr"], 4),
                    "spec": round(d["spec"], 4),
                }
            )

    # Slide 15: Hrishi Apple & Valid on 1733, 1835, 1837, 1885
    for pname, tag in [("benchmark-simple-0shot-apple", "Apple"), ("benchmark-simple-0shot-valid", "Valid")]:
        for sid in [1733, 1835, 1837, 1885]:
            r = m_simple.filter(
                (pl.col("branch") == "origin/Hrishi")
                & (pl.col("prompt_name") == pname)
                & (pl.col("screen_id") == sid)
            ).to_dicts()
            if r:
                d = r[0]
                tables["slide15_apple_valid"].append(
                    {
                        "label": f"{sid}-{tag}",
                        "fpr": round(d["fpr"], 4),
                        "tpr": round(d["tpr"], 4),
                        "f1": round(d["f1"], 4),
                        "prec": round(d["prec"], 4),
                    }
                )

    (out_dir / "table_values.json").write_text(json.dumps(tables, indent=2) + "\n", encoding="utf-8")


def plot_s6_grok_simple(runs: dict[str, pl.DataFrame], out_dir: Path) -> None:
    """Slide 6: Grok-4-fast on the four Simple screens (2 x 2)."""
    grok_s = runs["m_simple"].filter(pl.col("model_family") == "grok-4-fast-non-reasoning")
    fig, axes = plt.subplots(2, 2, figsize=(5.2, 4.1), dpi=220)
    for ax, sid in zip(axes.flat, [1837, 1885, 1835, 1733]):
        sub = grok_s.filter(pl.col("screen_id") == sid).to_dicts()
        style_roc_ax(ax, f"BIOGRID-{sid}")
        p0 = p2 = None
        for d in sub:
            pn = d["prompt_name"]
            if pn == "0-shot":
                ax.scatter(d["fpr"], d["tpr"], s=80, c="#DC2626", edgecolors="black", lw=0.9, zorder=5, label=f"0-shot (F1={d['f1']:.2f})")
                p0 = (d["fpr"], d["tpr"])
            elif pn == "2-shot-neg-pos-enhanced":
                ax.scatter(d["fpr"], d["tpr"], s=75, c="#B45309", edgecolors="black", lw=0.9, zorder=5, label=f"2-shot enh (F1={d['f1']:.2f})")
                p2 = (d["fpr"], d["tpr"])
            elif pn == "1-shot-neg":
                ax.scatter(d["fpr"], d["tpr"], s=50, c="#2563EB", edgecolors="black", lw=0.7, zorder=4, label=f"1-shot-neg (F1={d['f1']:.2f})")
            else:
                ax.scatter(d["fpr"], d["tpr"], s=24, c="#475569", alpha=0.7, zorder=3)
        if p0 and p2:
            ax.annotate("", xy=p2, xytext=p0, arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=1.2, shrinkA=6, shrinkB=6))
        ax.legend(fontsize=5.8, loc="lower right", framealpha=0.9)
    fig.suptitle("Grok-4-fast: TPR vs. FPR on the Four Simple Screens", fontsize=9.5, fontweight="bold", color="#13294B")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_dir / "s6_grok_simple.png")
    plt.close(fig)


def plot_s6_grok_hard_full(runs: dict[str, pl.DataFrame], out_dir: Path) -> None:
    """Slide 6: Grok-4-fast on the full SCREEN_17 and SCREEN_18 (1 x 2)."""
    grok_fh = runs["m_full_hard"].filter(pl.col("model_family") == "grok-4-fast-non-reasoning")
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.2), dpi=220)
    for ax, sid, lbl in zip(axes, [-17, -18], ["Full SCREEN_17 (anti-PD-1)", "Full SCREEN_18 (gliocidin)"]):
        sub = grok_fh.filter(pl.col("screen_id") == sid).to_dicts()
        style_roc_ax(ax, lbl)
        for d in sub:
            pn = d["prompt_name"]
            if pn == "0-shot":
                ax.scatter(d["fpr"], d["tpr"], s=75, c="#DC2626", edgecolors="black", lw=0.8, zorder=5, label=f"0-shot (F1={d['f1']:.3f})")
            elif pn == "2-shot-neg-pos-enhanced":
                ax.scatter(d["fpr"], d["tpr"], s=70, c="#B45309", edgecolors="black", lw=0.8, zorder=5, label=f"2-shot enh (F1={d['f1']:.3f})")
            elif pn == "1-shot-neg":
                ax.scatter(d["fpr"], d["tpr"], s=55, c="#EC4899", edgecolors="black", lw=0.8, zorder=4, label=f"1-shot-neg (F1={d['f1']:.3f})")
            else:
                ax.scatter(d["fpr"], d["tpr"], s=24, c="#475569", alpha=0.7, zorder=3)
        ax.legend(fontsize=5.5, loc="lower right", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out_dir / "s6_grok_hard_full.png")
    plt.close(fig)


def plot_s6_grok_hard_hits(runs: dict[str, pl.DataFrame], out_dir: Path) -> None:
    """Slide 6: Grok-4-fast on the directional HITS_ONLY sets, FPR from directional negatives (2 x 2)."""
    grok_hh = runs["m_hits_hard"].filter(pl.col("model_family") == "grok-4-fast-non-reasoning")
    fig, axes = plt.subplots(2, 2, figsize=(4.6, 3.8), dpi=220)
    for ax, (sid, direc, ttl) in zip(axes.flat, HITS_PANELS):
        sub = grok_hh.filter((pl.col("screen_id") == sid) & (pl.col("direction") == direc)).to_dicts()
        style_roc_ax(ax, ttl)
        for d in sub:
            pn = d["prompt_name"]
            if pn == "0-shot":
                ax.scatter(d["fpr"], d["tpr"], s=75, c="#DC2626", edgecolors="black", lw=0.8, zorder=5, label=f"0-shot (FPR={d['fpr']:.2f})")
            elif pn == "2-shot-neg-pos-enhanced":
                ax.scatter(d["fpr"], d["tpr"], s=65, c="#B45309", edgecolors="black", lw=0.8, zorder=5, label=f"2-shot (FPR={d['fpr']:.2f})")
            elif pn == "1-shot-neg":
                ax.scatter(d["fpr"], d["tpr"], s=50, c="#16A34A", edgecolors="black", lw=0.7, zorder=4, label="1-shot-neg")
            else:
                ax.scatter(d["fpr"], d["tpr"], s=22, c="#475569", alpha=0.7, zorder=3)
        ax.legend(fontsize=5.3, loc="lower right", framealpha=0.88)
    fig.suptitle("HITS_ONLY Sets, FPR from Directional Negatives", fontsize=8.8, fontweight="bold", color="#13294B")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_dir / "s6_grok_hard_hits.png")
    plt.close(fig)


def plot_s7_models_s17(runs: dict[str, pl.DataFrame], out_dir: Path) -> None:
    """Slide 7: TPR vs. FPR of six models on the full SCREEN_17."""
    m_full_hard = runs["m_full_hard"]
    model_specs = [
        ("gpt-4o-mini", "gpt4o-mini-difficult-all", "gpt-4o-mini (0-shot)", "#F472B6"),
        ("gpt-5-mini", "0-shot_5_85", "gpt-5-mini (0-shot 85%)", "#D97706"),
        ("gpt-5-nano", "gpt5-nano-0-shot-difficult", "gpt-5-nano (0-shot)", "#22C55E"),
        ("grok-4-fast-non-reasoning", "0-shot", "grok-4-fast (0-shot)", "#14B8A6"),
        ("gpt-4.1-nano", "gpt41nano-difficult0-shot_41nano", "gpt-4.1-nano (custom)", "#3B82F6"),
        ("gpt-4.1-mini", "gpt41mini-difficult_0-shot_41min", "gpt-4.1-mini (custom)", "#A855F7"),
    ]
    fig, ax = plt.subplots(figsize=(5.4, 4.3), dpi=220)
    style_roc_ax(ax, "Model TPR vs. FPR on Full SCREEN_17 (N=159, 14.5% pos)")
    for fam, pn, lbl, col in model_specs:
        r = m_full_hard.filter((pl.col("model_family") == fam) & (pl.col("prompt_name") == pn) & (pl.col("screen_id") == -17)).to_dicts()
        if not r:
            # Fallback to best F1 for that family on SCREEN_17
            r = m_full_hard.filter((pl.col("model_family") == fam) & (pl.col("screen_id") == -17)).sort("f1", descending=True).to_dicts()
        if r:
            d = r[0]
            ax.scatter(d["fpr"], d["tpr"], s=110, c=col, edgecolors="black", lw=0.9, zorder=5, label=f"{lbl}  (F1={d['f1']:.3f})")
            if fam == "gpt-5-mini":
                ax.annotate(
                    f"gpt-5-mini\nF1 = {d['f1']:.3f}",
                    xy=(d["fpr"], d["tpr"]),
                    xytext=(d["fpr"] + 0.14, d["tpr"] + 0.08),
                    fontsize=7.5,
                    fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.3", fc="#FEF3C7", ec="#D97706"),
                    arrowprops=dict(arrowstyle="->", color="#D97706", lw=1.2),
                )
    ax.legend(fontsize=6.8, loc="lower right", framealpha=0.92)
    fig.tight_layout()
    fig.savefig(out_dir / "s7_models_s17.png")
    plt.close(fig)


def plot_s7_models_simple(runs: dict[str, pl.DataFrame], out_dir: Path) -> None:
    """Slide 7: six models, 0-shot, on BIOGRID-1837 and BIOGRID-1835 (2 x 1)."""
    m_simple = runs["m_simple"]
    fig, axes = plt.subplots(2, 1, figsize=(3.1, 4.3), dpi=220)
    simple_specs = [
        ("gpt-4o-mini", "benchmark-simple-gpt4o-mini-0shot", "#DC2626"),
        ("grok-4-fast-non-reasoning", "0-shot", "#FACC15"),
        ("gpt-5-mini", "0-shot", "#D97706"),
        ("gpt-5-nano", "benchmark-simple-gpt5-nano-0shot", "#22C55E"),
        ("gpt-4.1-nano", "gpt41nano-simple-all", "#3B82F6"),
        ("gpt-4.1-mini", "gpt41mini-simple-all", "#A855F7"),
    ]
    for ax, sid in zip(axes, [1837, 1835]):
        style_roc_ax(ax, f"BIOGRID-{sid} (0-shot)")
        for fam, pn, col in simple_specs:
            r = m_simple.filter((pl.col("model_family") == fam) & (pl.col("prompt_name") == pn) & (pl.col("screen_id") == sid)).to_dicts()
            if r:
                d = r[0]
                ax.scatter(d["fpr"], d["tpr"], s=65, c=col, edgecolors="black", lw=0.7, zorder=5)
    fig.tight_layout()
    fig.savefig(out_dir / "s7_models_simple.png")
    plt.close(fig)


def plot_s9_gpt5_simple(runs: dict[str, pl.DataFrame], out_dir: Path) -> None:
    """Slide 9: GPT-5-mini prompt sweep on the four Simple screens (2 x 2)."""
    g5_s = runs["m_simple"].filter(pl.col("model_family") == "gpt-5-mini")
    fig, axes = plt.subplots(2, 2, figsize=(5.3, 4.3), dpi=220)
    for ax, sid in zip(axes.flat, [1837, 1885, 1835, 1733]):
        sub = g5_s.filter(pl.col("screen_id") == sid).to_dicts()
        lim = (-0.02, 0.58)
        style_roc_ax(ax, f"BIOGRID-{sid}", lim=lim)
        p0 = p50 = None
        for d in sub:
            pn = d["prompt_name"]
            if pn == "0-shot":
                ax.scatter(d["fpr"], d["tpr"], s=80, c="#DC2626", edgecolors="black", lw=0.9, zorder=5, label=f"0-shot (F1={d['f1']:.3f})")
                p0 = (d["fpr"], d["tpr"])
            elif pn == "0-shot_5_50":
                ax.scatter(d["fpr"], d["tpr"], s=80, c="#2563EB", edgecolors="black", lw=0.9, zorder=5, label=f"0-shot 50% (F1={d['f1']:.3f})")
                p50 = (d["fpr"], d["tpr"])
            elif pn in ("0-shot_5_30", "0-shot_5_70", "0-shot_5_85", "1-shot-neg", "1-shot-pos", "2-shot-neg-pos-enhanced"):
                ax.scatter(d["fpr"], d["tpr"], s=26, c="#475569", alpha=0.75, zorder=3)
        if p0 and p50:
            ax.annotate("", xy=p50, xytext=p0, arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=1.2, shrinkA=6, shrinkB=6))
        ax.legend(fontsize=5.6, loc="upper left", framealpha=0.92)
    fig.suptitle("GPT-5-mini Prompt Sweep on the Four Simple Screens", fontsize=9.2, fontweight="bold", color="#13294B")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_dir / "s9_gpt5_simple.png")
    plt.close(fig)


def plot_s9_gpt5_s17(runs: dict[str, pl.DataFrame], out_dir: Path) -> None:
    """Slide 9: GPT-5-mini prompts on the full SCREEN_17."""
    g5_fh = runs["m_full_hard"].filter(pl.col("model_family") == "gpt-5-mini")
    fig, ax = plt.subplots(figsize=(3.8, 3.0), dpi=220)
    style_roc_ax(ax, "GPT-5-mini on Full SCREEN_17", lim=(-0.02, 0.78))
    for d in g5_fh.filter(pl.col("screen_id") == -17).to_dicts():
        pn = d["prompt_name"]
        if pn == "0-shot":
            ax.scatter(d["fpr"], d["tpr"], s=80, c="#DC2626", edgecolors="black", lw=0.9, zorder=5, label=f"0-shot (F1={d['f1']:.3f})")
        elif pn == "0-shot_5_50":
            ax.scatter(d["fpr"], d["tpr"], s=80, c="#2563EB", edgecolors="black", lw=0.9, zorder=5, label=f"0-shot 50% (F1={d['f1']:.3f})")
        elif pn == "0-shot_5_85":
            ax.scatter(d["fpr"], d["tpr"], s=85, c="#16A34A", edgecolors="black", lw=0.9, zorder=5, label=f"0-shot 85% (F1={d['f1']:.3f})")
        else:
            ax.scatter(d["fpr"], d["tpr"], s=28, c="#475569", alpha=0.75, zorder=3)
    ax.legend(fontsize=6.2, loc="lower right", framealpha=0.92)
    fig.tight_layout()
    fig.savefig(out_dir / "s9_gpt5_s17.png")
    plt.close(fig)


def plot_s10_gpt5_hits(runs: dict[str, pl.DataFrame], out_dir: Path) -> None:
    """Slide 10: GPT-5-mini on SCREEN_17 HITS_ONLY, forward and inverse (1 x 2)."""
    g5_hh = runs["m_hits_hard"].filter(pl.col("model_family") == "gpt-5-mini")
    fig, axes = plt.subplots(1, 2, figsize=(5.8, 3.0), dpi=220)
    for ax, direc, ttl in zip(axes, [1, -1], ["SCREEN_17 HITS_ONLY (Fwd)", "SCREEN_17 HITS_ONLY (Inv)"]):
        style_roc_ax(ax, ttl)
        for d in g5_hh.filter((pl.col("screen_id") == -17) & (pl.col("direction") == direc)).to_dicts():
            pn = d["prompt_name"]
            if pn == "0-shot":
                ax.scatter(d["fpr"], d["tpr"], s=80, c="#DC2626", edgecolors="black", lw=0.9, zorder=5, label=f"0-shot (F1={d['f1']:.2f})")
            elif pn == "0-shot_5_50":
                ax.scatter(d["fpr"], d["tpr"], s=80, c="#2563EB", edgecolors="black", lw=0.9, zorder=5, label=f"0-shot 50% (F1={d['f1']:.2f})")
            elif pn == "0-shot_5_85":
                ax.scatter(d["fpr"], d["tpr"], s=80, c="#16A34A", edgecolors="black", lw=0.9, zorder=5, label=f"0-shot 85% (F1={d['f1']:.2f})")
            else:
                ax.scatter(d["fpr"], d["tpr"], s=25, c="#475569", alpha=0.75, zorder=3)
        ax.legend(fontsize=5.8, loc="lower right", framealpha=0.92)
    fig.suptitle("GPT-5-mini on SCREEN_17 HITS_ONLY, FPR from Directional Negatives", fontsize=9.0, fontweight="bold", color="#13294B")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "s10_gpt5_hits.png")
    plt.close(fig)


def plot_s10_gpt5_s18(runs: dict[str, pl.DataFrame], out_dir: Path) -> None:
    """Slide 10: GPT-5-mini prompts on the full SCREEN_18."""
    g5_fh = runs["m_full_hard"].filter(pl.col("model_family") == "gpt-5-mini")
    fig, ax = plt.subplots(figsize=(3.3, 2.9), dpi=220)
    style_roc_ax(ax, "Full SCREEN_18 (gliocidin, N=17,052)", lim=(-0.02, 0.45))
    for d in g5_fh.filter(pl.col("screen_id") == -18).to_dicts():
        pn = d["prompt_name"]
        if pn == "0-shot":
            ax.scatter(d["fpr"], d["tpr"], s=80, c="#DC2626", edgecolors="black", lw=0.9, zorder=5, label="0-shot (0/73 TPs)")
        elif pn == "0-shot_5_50":
            ax.scatter(d["fpr"], d["tpr"], s=80, c="#2563EB", edgecolors="black", lw=0.9, zorder=5, label=f"0-shot 50% (F1={d['f1']:.3f})")
        else:
            ax.scatter(d["fpr"], d["tpr"], s=25, c="#475569", alpha=0.7, zorder=3)
    ax.legend(fontsize=6.0, loc="upper left", framealpha=0.92)
    fig.tight_layout()
    fig.savefig(out_dir / "s10_gpt5_s18.png")
    plt.close(fig)


def plot_s11_models_hits(runs: dict[str, pl.DataFrame], out_dir: Path) -> None:
    """Slide 11: six models on the directional HITS_ONLY sets, FPR from directional negatives (2 x 2)."""
    m_hits_hard = runs["m_hits_hard"]
    hits_specs = [
        ("gpt-4o-mini", "gpt4o-mini-difficult-all", "gpt-4o-mini", "#F472B6"),
        ("grok-4-fast-non-reasoning", "0-shot", "grok-4-fast", "#14B8A6"),
        ("gpt-5-mini", "0-shot", "gpt-5-mini", "#D97706"),
        ("gpt-5-nano", "gpt5-nano-0-shot-difficult", "gpt-5-nano", "#22C55E"),
        ("gpt-4.1-nano", "gpt41nano-difficult0-shot_41nano", "gpt-4.1-nano", "#3B82F6"),
        ("gpt-4.1-mini", "gpt41mini-difficult_0-shot_41min", "gpt-4.1-mini", "#A855F7"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(5.5, 4.4), dpi=220)
    for ax, (sid, direc, ttl) in zip(axes.flat, HITS_PANELS):
        style_roc_ax(ax, ttl)
        for fam, pn, lbl, col in hits_specs:
            r = m_hits_hard.filter((pl.col("model_family") == fam) & (pl.col("prompt_name") == pn) & (pl.col("screen_id") == sid) & (pl.col("direction") == direc)).to_dicts()
            if not r:
                r = m_hits_hard.filter((pl.col("model_family") == fam) & (pl.col("screen_id") == sid) & (pl.col("direction") == direc)).to_dicts()
            if r:
                d = r[0]
                ax.scatter(d["fpr"], d["tpr"], s=70, c=col, edgecolors="black", lw=0.7, zorder=5, label=lbl)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=6.5, framealpha=0.92)
    fig.suptitle("Six Models on the HITS_ONLY Sets, FPR from Directional Negatives", fontsize=9.2, fontweight="bold", color="#13294B")
    fig.tight_layout(rect=[0, 0.08, 1, 0.94])
    fig.savefig(out_dir / "s11_models_hits.png")
    plt.close(fig)


def plot_s12_valid_apple(runs: dict[str, pl.DataFrame], out_dir: Path) -> None:
    """Slide 12: gpt-4o-mini with Yes/No, Valid/Invalid and Apple/Banana labels."""
    simple_j, full_hard_j = runs["simple_j"], runs["full_hard_j"]
    fig, ax = plt.subplots(figsize=(5.0, 4.1), dpi=220)
    style_roc_ax(ax, "gpt-4o-mini: Yes/No vs. Neutral Answer Labels")
    # Plot Simple pooled & Full SCREEN_17 for 0-shot, 0-shot-valid, 0-shot-apple
    hrishi_points = [
        ("Simple Pooled: 0-shot (Yes/No)", simple_j.filter((pl.col("branch") == "origin/Hrishi") & (pl.col("prompt_name") == "benchmark-simple-0shot")), "#DC2626", "o"),
        ("Simple Pooled: 0-shot-valid", simple_j.filter((pl.col("branch") == "origin/Hrishi") & (pl.col("prompt_name") == "benchmark-simple-0shot-valid")), "#2563EB", "s"),
        ("Simple Pooled: 0-shot-apple", simple_j.filter((pl.col("branch") == "origin/Hrishi") & (pl.col("prompt_name") == "benchmark-simple-0shot-apple")), "#16A34A", "^"),
        ("SCREEN_17: 0-shot (Yes/No)", full_hard_j.filter((pl.col("branch") == "origin/Hrishi") & (pl.col("prompt_name") == "benchmark-difficult-0shot") & (pl.col("screen_id") == -17)), "#F97316", "o"),
        ("SCREEN_17: 0-shot-apple", full_hard_j.filter((pl.col("branch") == "origin/Hrishi") & (pl.col("prompt_name").str.contains("apple")) & (pl.col("screen_id") == -17)), "#0D9488", "^"),
        ("SCREEN_17: 0-shot-valid", full_hard_j.filter((pl.col("branch") == "origin/Hrishi") & (pl.col("prompt_name").str.contains("valid")) & (pl.col("screen_id") == -17)), "#7C3AED", "s"),
    ]
    for lbl, sub_df, col, mk in hrishi_points:
        if sub_df.height > 0:
            tp = sub_df.filter((pl.col("pred_hit") == 1) & (pl.col("is_hit") == 1)).height
            fp = sub_df.filter((pl.col("pred_hit") == 1) & (pl.col("is_hit") == 0)).height
            tn = sub_df.filter((pl.col("pred_hit") == 0) & (pl.col("is_hit") == 0)).height
            fn = sub_df.filter((pl.col("pred_hit") == 0) & (pl.col("is_hit") == 1)).height
            tpr = tp / max(tp + fn, 1)
            fpr = fp / max(fp + tn, 1)
            f1 = 2 * tp / max(2 * tp + fp + fn, 1)
            ax.scatter(fpr, tpr, s=110, c=col, marker=mk, edgecolors="black", lw=0.9, zorder=5, label=f"{lbl} (FPR={fpr:.2f}, F1={f1:.2f})")
    ax.legend(fontsize=6.3, loc="lower right", framealpha=0.94)
    fig.tight_layout()
    fig.savefig(out_dir / "s12_valid_apple.png")
    plt.close(fig)


# =============================================================================
# Report-figure panels at slide size
# =============================================================================
# Slides 11, 16, 17 and 18 show single panels of the report figures, one panel per slot: a report
# panel needs about half the report width at the report's font sizes, which is all a slot holds. The panels are drawn by the
# panel functions of report_figures, so the numbers are those of the report. Each figure is drawn
# at SLIDE_SCALE times the size of its slot on the slide: the report's font sizes (labels 14 pt,
# ticks 12 pt, titles 16 pt at the drawn size) then appear at half size, the size of the slide's
# own small text. A slot is (fraction of \textwidth, fraction of \textheight), as in the
# \includegraphics line of the slide.
SLIDE_TEXT_WIDTH_IN = 398.34 / 72.27  # \textwidth of the 16:9 beamer deck
SLIDE_TEXT_HEIGHT_IN = 224.19 / 72.27  # \textheight of the 16:9 beamer deck
SLIDE_SCALE = 2.0
PANEL_DPI = 300


def _slot_figure(slot: tuple[float, float]) -> Figure:
    w, h = slot
    return Figure(figsize=(SLIDE_SCALE * w * SLIDE_TEXT_WIDTH_IN, SLIDE_SCALE * h * SLIDE_TEXT_HEIGHT_IN),
                  layout="constrained")


def _save_panel_figure(fig: Figure, out_dir: Path, name: str) -> None:
    fig.savefig(out_dir / name, dpi=PANEL_DPI, facecolor="#FFFFFF")


def plot_s11_entrez_quartile(inp: dict, out_dir: Path) -> None:
    """Slide 11: report figure 1B, the 'Yes' rate by Entrez-ID quartile (pattern 2 of the slide)."""
    fig = _slot_figure((0.49, 0.56))
    rf.fig1_entrez_quartile(fig.subplots(), inp, fig, legend_loc="outside right lower")
    _save_panel_figure(fig, out_dir, "s11_entrez_quartile.png")


def plot_s16_regimes(inp: dict, out_dir: Path) -> None:
    """Slide 16, left: report figure 2C, the size, task count and hit rate of each evaluation regime."""
    fig = _slot_figure((0.49, 0.58))
    rf.fig2_regimes(fig.subplots(), inp)
    _save_panel_figure(fig, out_dir, "s16_regimes.png")


def plot_s16_memory(inp: dict, out_dir: Path) -> None:
    """Slide 16, right: report figure 3A, memory, with the figure's note on the hatched reference bar."""
    fig = _slot_figure((0.49, 0.58))
    rf.fig3_memory(fig.subplots(), inp)
    fig.supxlabel(textwrap.fill(" ".join(rf.FIG3_REFERENCE_NOTE.split()), 62),
                  fontsize=rf.FS_TEXT, color="#475569")
    _save_panel_figure(fig, out_dir, "s16_memory.png")


def plot_s17_ef50_cell(inp: dict, out_dir: Path) -> None:
    """Slide 17: report figure 4E, EF@50 mean (median) of the eight models on unseen cell lines,
    the regime of the slide's footnote."""
    fig = _slot_figure((0.48, 0.71))
    rf.fig4_ef50_cell(fig.subplots(), inp)
    _save_panel_figure(fig, out_dir, "s17_ef50_cell.png")


def plot_s18_checkpoint(inp: dict, out_dir: Path) -> None:
    """Slide 18: report figure 6B, the checkpoint criterion (the slide's first finding)."""
    fig = _slot_figure((0.54, 0.71))
    rf.fig6_checkpoint(fig.subplots(), inp)
    _save_panel_figure(fig, out_dir, "s18_checkpoint.png")


PANEL_FIGURES = [
    plot_s11_entrez_quartile,
    plot_s16_regimes,
    plot_s16_memory,
    plot_s17_ef50_cell,
    plot_s18_checkpoint,
]


CHARTS = [
    plot_s6_grok_simple,
    plot_s6_grok_hard_full,
    plot_s6_grok_hard_hits,
    plot_s7_models_s17,
    plot_s7_models_simple,
    plot_s9_gpt5_simple,
    plot_s9_gpt5_s17,
    plot_s10_gpt5_hits,
    plot_s10_gpt5_s18,
    plot_s11_models_hits,
    plot_s12_valid_apple,
]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build the image assets of the VirtualCRISPR v2 slide deck.")
    p.add_argument("--data-dir", type=Path, default=DATA_V2_DIR,
                   help="folder with legacy_predictions.parquet and ground_truth.parquet (default: vcrispr/data_v2)")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                   help="folder the assets are written to (default: vcrispr/docs/assets)")
    p.add_argument("--deck-screenshots", type=Path, default=None,
                   help="folder with the 2025-deck screenshots orig_full_01.png ... orig_full_16.png; "
                        "these are not in the repository, and without this option the tracked crops are kept")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    fig = draw_roc_schematic()
    fig.savefig(out_dir / "roc_schematic.png", dpi=220, facecolor="white")
    plt.close(fig)

    if args.deck_screenshots is not None:
        crop_deck_screenshots(args.deck_screenshots, out_dir)

    runs = load_legacy_runs(args.data_dir)
    write_table_values(runs, out_dir)
    for chart in CHARTS:
        chart(runs, out_dir)

    inp = rf.load_inputs(args.data_dir)
    with matplotlib.rc_context(rf.STYLE):
        for panel_figure in PANEL_FIGURES:
            panel_figure(inp, out_dir)

    print(f"Slide assets written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
