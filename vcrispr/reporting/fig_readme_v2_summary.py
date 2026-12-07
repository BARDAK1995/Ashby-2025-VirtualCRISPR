"""README summary figure for version 2: median EF@50 per model on the three main held-out regimes.

Reads the Round 5-B medians from section 1 of vcrispr/docs/ROUND5_DIAGNOSTICS.md and writes
vcrispr/docs/figures/fig7_v2_summary_median_ef50.png and .pdf.
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DOCS = Path(__file__).resolve().parents[1] / "docs"
SOURCE = DOCS / "ROUND5_DIAGNOSTICS.md"
OUT = DOCS / "figures" / "fig7_v2_summary_median_ef50"

REGIMES = [
    ("ood_temporal_2023", "Screens from 2023 (60 tasks)", "#1f5fa8", "o"),
    ("ood_cell", "Unseen cell lines (55 tasks)", "#e07b00", "s"),
    ("ood_modality", "Activation and interference (33 tasks)", "#8a8a8a", "D"),
]
MODELS = [
    ("ridge", "Ridge (linear baseline)"),
    ("lgbm", "LightGBM"),
    ("summer_knn", "SUMMER kNN"),
    ("moddrop", "Set ranker, ModDrop"),
    ("no_moddrop", "Set ranker, no ModDrop"),
    ("hybrid", "Stacked hybrid"),
    ("simple_hybrid", "Simple hybrid"),
]


def read_medians() -> dict[tuple[str, str], float]:
    """Return {(regime, model): R5-B median EF@50} from the section 1 table."""
    text = SOURCE.read_text(encoding="utf-8")
    section = text.split("## 1.", 1)[1].split("\n## ", 1)[0]
    medians = {}
    for line in section.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 6:
            continue
        match = re.search(r"\(([-0-9.]+)\)", cells[5])
        if match:
            medians[(cells[0], cells[1])] = float(match.group(1))
    return medians


def main() -> None:
    medians = read_medians()
    fig, ax = plt.subplots(figsize=(10, 6.2))
    n = len(MODELS)
    offsets = {r[0]: (i - 1) * 0.22 for i, r in enumerate(REGIMES)}
    for regime, label, color, marker in REGIMES:
        ys = [n - 1 - k + offsets[regime] for k in range(n)]
        xs = [medians[(regime, m)] for m, _ in MODELS]
        ax.scatter(xs, ys, s=110, color=color, marker=marker, edgecolor="black",
                   linewidth=0.6, label=label, zorder=3)
    ax.axvline(1.0, color="black", linestyle="--", linewidth=1.5, zorder=2)
    ax.text(0.97, -0.35, "random ranking = 1", fontsize=13, va="center", ha="right")
    ax.set_yticks(range(n))
    ax.set_yticklabels([name for _, name in MODELS][::-1], fontsize=13)
    ax.tick_params(axis="x", labelsize=13)
    ax.set_xlim(0, 3.0)
    ax.set_ylim(-0.6, n - 0.2)
    ax.set_xlabel("Median EF@50 over held-out tasks", fontsize=15)
    ax.set_title("On a typical held-out screen, no model reaches 2.5 times random", fontsize=16)
    ax.grid(axis="x", color="#dddddd", zorder=0)
    ax.legend(fontsize=12, loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(OUT.with_suffix(".png"), dpi=200)
    fig.savefig(OUT.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
