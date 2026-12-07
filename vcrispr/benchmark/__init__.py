"""VirtualCRISPR-Bench v2 benchmark builder, BioGRID score parser, and wet-lab metrics engine."""

from vcrispr.benchmark.metrics import (
    compute_binary_confusion_metrics,
    compute_split_conformal_bh,
    evaluate_predictions,
    evaluate_run_collection,
    query_v2_duckdb,
)
from vcrispr.benchmark.screen_scoring import (
    determine_screen_directions,
    extract_biogrid_signed_scores,
    rank_gauss_signed,
)

__all__ = [
    "compute_binary_confusion_metrics",
    "compute_split_conformal_bh",
    "determine_screen_directions",
    "evaluate_predictions",
    "evaluate_run_collection",
    "extract_biogrid_signed_scores",
    "query_v2_duckdb",
    "rank_gauss_signed",
]
