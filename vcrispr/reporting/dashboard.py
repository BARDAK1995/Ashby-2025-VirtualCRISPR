"""Consolidate the legacy and VirtualCRISPR v2 runs into the master leaderboard.

Writes vcrispr/data_v2/master_leaderboard.parquet and master_leaderboard.csv.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

from vcrispr import DATA_V2_DIR
from vcrispr.benchmark.metrics import evaluate_predictions

V2_MODEL_SPECS: list[tuple[str, str, str, str, str]] = [
    # (run_id, relative_parquet_path, provider, model_family, prompt_or_arch)
    (
        "vcrispr_v2_summer_hybrid",
        "predictions_rag/vcrispr_v2_summer_hybrid.parquet",
        "local_vcrispr_v2",
        "Hybrid fusion (Platt): set ranker + LightGBM/Ridge/hit prior + SUMMER kNN + rule-based gene features",
        "cal_fit stacking + cal_conf conformal, rule-based essentiality/paralog/silent-gene features",
    ),
    (
        "vcrispr_v2_simple_hybrid",
        "predictions_rag/vcrispr_v2_simple_hybrid.parquet",
        "local_vcrispr_v2",
        "VirtualCRISPR-v2 Simple Hybrid (ablation)",
        "z-score average of ModDrop ensemble + SUMMER kNN, weight fit on cal_fit, no gates",
    ),
    (
        "vcrispr_v2_ensemble",
        "predictions_models/vcrispr_v2_ensemble.parquet",
        "local_rtx4070ti",
        "VirtualCRISPR-v2 Set Ranker (3-Seed)",
        "Induced-Set Cross-Attn + ModDrop(0.4) + CoEss-SVD",
    ),
    (
        "vcrispr_v2_no_moddrop",
        "predictions_models/vcrispr_v2_no_moddrop.parquet",
        "local_rtx4070ti",
        "VirtualCRISPR-v2 Ablation (No ModDrop)",
        "Set Ranker p_drop=0.0 (no-ModDrop ablation)",
    ),
    (
        "b2_lgbm_multimodal",
        "predictions_models/b2_lgbm_multimodal.parquet",
        "local_cpu_32c",
        "Ahlmann-Eltze Tier-2 LightGBM LambdaRank",
        "Kronecker OOF + Cosine + CoEss-SVD",
    ),
    (
        "summer_knn",
        "predictions_rag/summer_knn.parquet",
        "local_rag_zero_cost",
        "SUMMER kNN retrieval (nearest BioGRID train screens)",
        "PMID-disjoint cosine kNN, signed hit transfer",
    ),
    (
        "b1_kronecker_ridge",
        "predictions_models/b1_kronecker_ridge.parquet",
        "local_rtx4070ti",
        "Ahlmann-Eltze Tier-1 Kronecker Ridge",
        "Closed-Form Bilinear ZCA Ridge",
    ),
    (
        "b0_hit_prior",
        "predictions_models/b0_hit_prior.parquet",
        "local_baseline",
        "Ahlmann-Eltze Tier-0 Empirical Hit Prior",
        "Modality-Stratified Signed Hit Frequency",
    ),
]


def build_master_leaderboard(
    data_v2_dir: Path | None = None,
) -> tuple[pl.DataFrame, dict[str, pl.DataFrame]]:
    """Evaluate all v2 models + merge leaderboard_legacy.parquet -> master_leaderboard.{parquet,csv}."""
    d_v2 = data_v2_dir or DATA_V2_DIR
    gt_df = pl.read_parquet(d_v2 / "ground_truth.parquet")
    legacy_lb = pl.read_parquet(d_v2 / "leaderboard_legacy.parquet").with_columns(
        pl.lit("legacy_llm").alias("generation")
    )

    v2_summaries: list[pl.DataFrame] = []
    per_screen_by_model: dict[str, pl.DataFrame] = {}

    for run_id, rel_pq, provider, family, arch_desc in V2_MODEL_SPECS:
        pq_path = d_v2 / rel_pq
        if not pq_path.exists():
            continue
        pred_df = pl.read_parquet(pq_path)
        per_scr, reg_sum = evaluate_predictions(pred_df, gt_df, fdr_alpha=0.10, only_scored_tasks=True)
        per_screen_by_model[run_id] = per_scr
        reg_sum = reg_sum.with_columns(
            pl.lit(run_id).alias("run_id"),
            pl.lit("vcrispr_v2").alias("branch"),
            pl.lit(provider).alias("provider"),
            pl.lit(family).alias("model_family"),
            pl.lit(arch_desc).alias("prompt_name"),
            pl.lit("all_v2_regimes").alias("benchmark_scope"),
            pl.lit("vcrispr_v2").alias("generation"),
        )
        v2_summaries.append(reg_sum)

    front_cols = [
        "run_id",
        "generation",
        "branch",
        "provider",
        "model_family",
        "prompt_name",
        "benchmark_scope",
        "regime",
    ]
    all_parts = [*v2_summaries, legacy_lb]
    combined = pl.concat(all_parts, how="diagonal_relaxed")
    rest_cols = [c for c in combined.columns if c not in front_cols]
    master_lb = combined.select([*front_cols, *rest_cols]).sort(
        ["regime", "generation", "ef_at_100", "mcc"],
        descending=[False, True, True, True],
    )

    pq.write_table(
        master_lb.to_arrow(),
        d_v2 / "master_leaderboard.parquet",
        compression="zstd",
        compression_level=9,
    )
    master_lb.write_csv(d_v2 / "master_leaderboard.csv")
    return master_lb, per_screen_by_model
