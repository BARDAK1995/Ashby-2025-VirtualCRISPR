"""End-to-end Step 2b finalizer: hybrid meta-judge and master leaderboard."""

from __future__ import annotations

import json
import time

import polars as pl

from vcrispr import DATA_V2_DIR
from vcrispr.agents.falsification_swarm import build_hybrid_predictions, build_simple_hybrid_predictions
from vcrispr.reporting.dashboard import build_master_leaderboard


def run_all() -> None:
    t0 = time.perf_counter()
    hybrid_df, hybrid_summary, weights = build_hybrid_predictions()
    t_hyb = time.perf_counter() - t0

    # Round 5-A ablation: ungated z-score average of ModDrop ensemble + SUMMER kNN (weight fit on cal_fit)
    t1 = time.perf_counter()
    _, _, simple_info = build_simple_hybrid_predictions()
    t_simple = time.perf_counter() - t1
    print(
        f"[Step 2b Final] Simple Hybrid in {t_simple:.2f}s | w_ensemble={simple_info['w_ensemble']:.2f} "
        f"w_summer={simple_info['w_summer']:.2f} | cal_conf null rows={simple_info['cal_conf_null_rows']}"
    )

    master_lb, _ = build_master_leaderboard()

    print(f"[Step 2b Final] Hybrid fusion completed in {t_hyb:.2f}s | master leaderboard rows: {master_lb.height}")
    print("Judge Learned Weights (cal_fit):", json.dumps({k: round(v, 4) for k, v in weights.items()}, indent=2))

    v2_only = master_lb.filter(pl.col("generation") == "vcrispr_v2").select(
        [
            "regime",
            "run_id",
            "ef_at_50",
            "ef_at_100",
            "auroc",
            "auprc_lift",
            "ndcg_at_100",
            "recall_q4_at_200",
            "fbi",
            "csfc",
            "atr",
            "conformal_empirical_fdp",
            "f1",
            "mcc",
        ]
    )
    for reg in [
        "ood_temporal_2023",
        "ood_cell",
        "ood_modality",
        "ood_frontier",
        "simple_v2",
        "difficult_task_b",
        "cal_2022",
    ]:
        print(f"\n=== REGIME: {reg} ===")
        print(v2_only.filter(pl.col("regime") == reg))

    # Inspect rescued Nmrk1 (Entrez 225994) rank on SCREEN_18 (+1 resistance)
    gc = pl.read_parquet(DATA_V2_DIR / "gene_catalog.parquet")
    s18_pos = (
        hybrid_df.filter((pl.col("screen_id") == -18) & (pl.col("direction") == 1))
        .sort("score", descending=True)
        .with_row_index("rank_1based", offset=1)
        .join(gc.select(["entrez_id", "official_symbol"]), on="entrez_id", how="left")
    )
    nmrk1_row = s18_pos.filter(pl.col("entrez_id") == 225994).to_dicts()
    print("\nSCREEN_18 (+1 Resistance) Top 12 Predicted Genes:")
    print(s18_pos.head(12).select(["rank_1based", "official_symbol", "entrez_id", "score"]).to_dicts())
    print("Rescued Nmrk1 (Nrk1, Entrez 225994) Rank:", nmrk1_row)

    s18_neg = (
        hybrid_df.filter((pl.col("screen_id") == -18) & (pl.col("direction") == -1))
        .sort("score", descending=True)
        .with_row_index("rank_1based", offset=1)
        .join(gc.select(["entrez_id", "official_symbol"]), on="entrez_id", how="left")
    )
    print("\nSCREEN_18 (-1 Sensitivity) Top 10 Predicted Genes:")
    print(s18_neg.head(10).select(["rank_1based", "official_symbol", "entrez_id", "score"]).to_dicts())


if __name__ == "__main__":
    run_all()
