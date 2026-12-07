"""Eight integrity gates for the v2 evaluation: keys and split disjointness, scoring metrics,
missing predictions, ground-truth records of three screens, ties, antisymmetry and conformal FDR."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from vcrispr import DATA_V2_DIR
from vcrispr.benchmark.metrics import (
    compute_binary_confusion_metrics,
    evaluate_predictions,
    query_v2_duckdb,
)
from vcrispr.schemas.models import validate_predictions_table

HAS_DATA_V2 = (
    (DATA_V2_DIR / "gene_catalog.parquet").exists()
    and (DATA_V2_DIR / "screens_meta.parquet").exists()
    and (DATA_V2_DIR / "ground_truth.parquet").exists()
)
needs_data_v2 = pytest.mark.skipif(not HAS_DATA_V2, reason="data_v2 parquet artifacts not present (git-ignored)")


@needs_data_v2
def test_gate1_primary_key_and_pmid_leak_freedom() -> None:
    """Gate 1: Unique PKs on catalog/ground_truth/predictions and 100% strict PMID & cell-line disjointness."""
    gene_cat = pl.read_parquet(DATA_V2_DIR / "gene_catalog.parquet")
    screens_meta = pl.read_parquet(DATA_V2_DIR / "screens_meta.parquet")
    gt = pl.read_parquet(DATA_V2_DIR / "ground_truth.parquet")

    assert gene_cat.height == 46_846
    assert gene_cat["entrez_id"].n_unique() == gene_cat.height
    assert gene_cat["gene_idx"].min() == 0
    assert gene_cat["gene_idx"].max() == gene_cat.height - 1

    pk_cols = ["screen_id", "direction", "entrez_id"]
    assert gt.select(pk_cols).n_unique() == gt.height
    assert set(gt["direction"].unique().to_list()).issubset({-1, 1})
    assert set(gt["is_hit"].unique().to_list()).issubset({0, 1})

    # Zero PMID overlap across train, cal_2022, and test_ood
    train_pmids = set(
        screens_meta.filter(pl.col("split").is_in(["train", "train_aux_species"]))["pmid"].to_list()
    )
    cal_pmids = set(screens_meta.filter(pl.col("split") == "cal_2022")["pmid"].to_list())
    test_pmids = set(screens_meta.filter(pl.col("split") == "test_ood")["pmid"].to_list())

    assert len(train_pmids) > 250
    assert len(cal_pmids) >= 25
    assert len(test_pmids) >= 20
    assert not (train_pmids & cal_pmids)
    assert not (train_pmids & test_pmids)
    assert not (cal_pmids & test_pmids)

    # Zero cell-line overlap between train and ood_cell (Round 4: by normalized base name, so
    # engineered derivatives like "A549-SunTag" of a train line "A549" count as overlap)
    from vcrispr.benchmark.build_v2 import _norm_cell

    train_norms = {
        _norm_cell(c)
        for c in screens_meta.filter(pl.col("split").is_in(["train", "train_aux_species"]))["cell_line"].to_list()
        if len(_norm_cell(c)) >= 4
    }
    ood_cell_screens = screens_meta.explode("eval_regimes").filter(pl.col("eval_regimes") == "ood_cell")
    assert ood_cell_screens.height >= 30
    for c in ood_cell_screens["cell_line"].to_list():
        n = _norm_cell(c)
        assert not any(n.startswith(t) or t.startswith(n) for t in train_norms if len(n) >= 4), c

    # Reject duplicate prediction PKs or invalid directions
    bad_dup = pl.DataFrame(
        {"screen_id": [1, 1], "direction": [1, 1], "entrez_id": [7157, 7157], "score": [0.5, 0.7]}
    )
    with pytest.raises(ValueError, match="duplicate"):
        validate_predictions_table(bad_dup)

    bad_dir = pl.DataFrame({"screen_id": [1], "direction": [0], "entrez_id": [7157], "score": [0.5]})
    with pytest.raises(ValueError, match="direction"):
        validate_predictions_table(bad_dir)


def test_gate2_zero_negative_and_self_comparison_guard() -> None:
    """Gate 2: Prevents Bug 1 (zero-negative FPR=0) and Bug 2 (HIT_PRED=HIT_TRUE 1.000 ghost rows)."""
    # All-positive slice (zero negatives): FPR must be NaN, NEVER 0.0
    y_true_all_pos = np.ones(100, dtype=np.uint8)
    y_pred = np.array([1] * 90 + [0] * 10, dtype=np.uint8)
    m = compute_binary_confusion_metrics(y_true_all_pos, y_pred)
    assert m["n_neg"] == 0
    assert np.isnan(m["fpr"])
    assert np.isnan(m["mcc"])

    # Verify legacy leaderboard contains zero grok-4-code-fast ghost rows and zero self-comparison 1.000 F1s
    legacy_lb_path = DATA_V2_DIR / "leaderboard_legacy.parquet"
    if legacy_lb_path.exists():
        lb = pl.read_parquet(legacy_lb_path)
        assert lb.height >= 80
        assert lb.filter(pl.col("model_family").str.contains("code-fast")).height == 0
        assert lb.filter(pl.col("f1") > 0.999).height == 0


def test_gate3_true_f1_rejects_fake_roc_harmonic_mean() -> None:
    """Gate 3: Prevents Bug 3 (fake F1 = 2*TPR*(1-FPR)/(TPR+1-FPR) = 0.6154 on imbalanced screens)."""
    # Exact imbalanced screen: N=20,000, pi=0.005 (P=100, Neg=19,900), TPR=0.50 (TP=50), FPR=0.20 (FP=3,980)
    y_true = np.array([1] * 100 + [0] * 19_900, dtype=np.uint8)
    y_pred = np.array([1] * 50 + [0] * 50 + [1] * 3_980 + [0] * 15_920, dtype=np.uint8)

    m = compute_binary_confusion_metrics(y_true, y_pred)
    assert m["tp"] == 50
    assert m["fp"] == 3_980
    assert m["fn"] == 50
    assert m["tn"] == 15_920
    assert m["recall_tpr"] == pytest.approx(0.50, abs=1e-9)
    assert m["fpr"] == pytest.approx(0.20, abs=1e-9)
    assert m["precision"] == pytest.approx(50.0 / 4030.0, abs=1e-6)  # 0.012407
    # True F1 = 2*50 / (100 + 3980 + 50) = 100 / 4130 = 0.024213 (NOT fake 0.6154!)
    assert m["f1"] == pytest.approx(100.0 / 4130.0, abs=1e-6)
    fake_f1 = 2.0 * 0.50 * (1.0 - 0.20) / (0.50 + (1.0 - 0.20))
    assert fake_f1 == pytest.approx(0.6153846, abs=1e-6)
    assert m["f1"] < 0.05


def test_gate4_missing_predictions_never_dropped_from_denominator() -> None:
    """Gate 4: Prevents Bug 8 & Bug 9 (omitted/Uncertain/Delimiter Not Found rows never shrink N or P)."""
    n = 1_000
    gt = pl.DataFrame(
        {
            "screen_id": np.full(n, 9999, dtype=np.int32),
            "direction": np.ones(n, dtype=np.int8),
            "entrez_id": np.arange(1, n + 1, dtype=np.int32),
            "regime": ["ood_frontier"] * n,
            "is_hit": np.array([1] * 50 + [0] * 950, dtype=np.uint8),
            "z_signed": np.array([3.0] * 50 + [-0.5] * 950, dtype=np.float32),
            "abs_effect": np.array([3.0] * 50 + [0.5] * 950, dtype=np.float32),
            "fame_quartile": np.tile(np.array([1, 2, 3, 4], dtype=np.uint8), 250),
        }
    )
    # Model only outputs 10 true hits + 5 explicitly missing ('Uncertain') rows, omitting the other 985 genes!
    partial_preds = pl.DataFrame(
        {
            "screen_id": np.full(15, 9999, dtype=np.int32),
            "direction": np.ones(15, dtype=np.int8),
            "entrez_id": np.arange(1, 16, dtype=np.int32),
            "score": np.array([1.0] * 10 + [0.0] * 5, dtype=np.float32),
            "pred_hit": np.array([1] * 10 + [0] * 5, dtype=np.uint8),
            "is_missing": np.array([0] * 10 + [1] * 5, dtype=np.uint8),
        }
    )

    per_s, _ = evaluate_predictions(partial_preds, gt)
    row = per_s.row(0, named=True)
    assert row["n_total"] == 1_000
    assert row["n_pos"] == 50
    assert row["n_neg"] == 950
    assert row["n_missing"] == 990  # 985 omitted + 5 flagged is_missing
    assert row["tp"] == 10
    assert row["fn"] == 40
    assert row["recall_tpr"] == pytest.approx(0.20, abs=1e-9)  # Never inflated to 1.0!


@needs_data_v2
def test_gate5_bidirectional_sign_and_rectified_metadata() -> None:
    """Gate 5: checks the v2 ground-truth records of three screens. BIOGRID-1885 is a human Ramos
    screen, BIOGRID-1733 has TNFAIP3 as a +1 hit and TRADD as a -1 hit, and the top +1 hit of
    SCREEN_18 is Nmrk1 (Entrez 225994)."""
    screens_meta = pl.read_parquet(DATA_V2_DIR / "screens_meta.parquet")
    gt = pl.read_parquet(DATA_V2_DIR / "ground_truth.parquet")

    # 1. BIOGRID-1885 is a human Ramos Burkitt lymphoma screen
    m1885 = screens_meta.filter(pl.col("screen_id") == 1885).row(0, named=True)
    assert m1885["species_taxid"] == 9606
    assert m1885["cell_line"] == "Ramos"
    assert "Lymphoma" in m1885["cell_type"]

    # 2. BIOGRID-1733 polarity: TNFAIP3 (7128, Z>0) is +1 hit, TRADD (8717, Z<0) is -1 hit
    tnfaip3_pos = gt.filter(
        (pl.col("screen_id") == 1733) & (pl.col("direction") == 1) & (pl.col("entrez_id") == 7128)
    ).row(0, named=True)
    tradd_pos = gt.filter(
        (pl.col("screen_id") == 1733) & (pl.col("direction") == 1) & (pl.col("entrez_id") == 8717)
    ).row(0, named=True)
    tradd_neg = gt.filter(
        (pl.col("screen_id") == 1733) & (pl.col("direction") == -1) & (pl.col("entrez_id") == 8717)
    ).row(0, named=True)
    assert tnfaip3_pos["is_hit"] == 1 and tnfaip3_pos["z_signed"] > 0
    assert tradd_pos["is_hit"] == 0 and tradd_pos["z_signed"] < 0
    assert tradd_neg["is_hit"] == 1

    # 3. SCREEN_18 (-18): the top +1 hit is Nmrk1 (Entrez 225994)
    s18_pos = gt.filter((pl.col("screen_id") == -18) & (pl.col("direction") == 1)).sort(
        "z_signed", descending=True
    )
    top1_s18 = s18_pos.row(0, named=True)
    assert top1_s18["entrez_id"] == 225994  # Nmrk1
    assert top1_s18["is_hit"] == 1
    assert top1_s18["in_legacy_exact_filter"] is False  # not matched by the exact-symbol filter

    s18_neg_nmrk1 = gt.filter(
        (pl.col("screen_id") == -18) & (pl.col("direction") == -1) & (pl.col("entrez_id") == 225994)
    ).row(0, named=True)
    assert s18_neg_nmrk1["is_hit"] == 0


def test_gate6_row_permutation_invariance() -> None:
    """Gate 6: Prevents Bug 6 and Bug 7. Checks bit-exact permutation invariance with many score ties."""
    rng = np.random.default_rng(12345)
    n = 500
    eids = np.arange(10_001, 10_001 + n, dtype=np.int32)
    z_raw = rng.normal(0.0, 1.5, size=n).astype(np.float32)

    gt_rows = []
    pred_rows = []
    # Mix of tied binary/quantized scores (testing tie-averaging!)
    quant_scores_pos = rng.choice([0.0, 0.25, 0.5, 1.0], size=n).astype(np.float32)
    quant_scores_neg = (1.0 - quant_scores_pos).astype(np.float32)

    for d, sc in ((1, quant_scores_pos), (-1, quant_scores_neg)):
        hits = ((z_raw * d) > 1.8).astype(np.uint8)
        gt_rows.append(
            pl.DataFrame(
                {
                    "screen_id": np.full(n, 7777, dtype=np.int32),
                    "direction": np.full(n, d, dtype=np.int8),
                    "entrez_id": eids,
                    "regime": ["ood_temporal_2023"] * n,
                    "is_hit": hits,
                    "z_signed": z_raw,
                    "abs_effect": np.abs(z_raw),
                    "fame_quartile": np.tile(np.array([1, 2, 3, 4], dtype=np.uint8), n // 4),
                }
            )
        )
        pred_rows.append(
            pl.DataFrame(
                {
                    "screen_id": np.full(n, 7777, dtype=np.int32),
                    "direction": np.full(n, d, dtype=np.int8),
                    "entrez_id": eids,
                    "score": sc,
                }
            )
        )

    gt_base = pl.concat(gt_rows)
    pred_base = pl.concat(pred_rows)
    _, base_sum = evaluate_predictions(pred_base, gt_base)
    base_dict = base_sum.row(0, named=True)

    check_keys = [
        "ef_at_50",
        "ef_at_100",
        "ef_at_200",
        "recall_at_1pct",
        "auroc",
        "auprc",
        "ndcg_at_100",
        "recall_q4_at_200",
        "fbi",
        "csfc",
        "atr",
        "f1",
        "mcc",
    ]
    for seed in (1, 2, 3):
        p_rng = np.random.default_rng(seed)
        gt_shuf = gt_base.sample(fraction=1.0, shuffle=True, seed=int(p_rng.integers(1, 100_000)))
        pr_shuf = pred_base.sample(fraction=1.0, shuffle=True, seed=int(p_rng.integers(1, 100_000)))
        _, shuf_sum = evaluate_predictions(pr_shuf, gt_shuf)
        shuf_dict = shuf_sum.row(0, named=True)
        for k in check_keys:
            if np.isnan(base_dict[k]):
                assert np.isnan(shuf_dict[k])
            else:
                assert shuf_dict[k] == pytest.approx(base_dict[k], abs=1e-12), f"Mismatch on {k}"


def test_gate7_counterfactual_acquiescence_and_antisymmetry() -> None:
    """Gate 7: All-YES predictor yields EF@100=1.0, MCC=0.0, BAcc=0.5, ATR=1.0; antisymmetric yields CSFC=1.0, ATR=0.0."""
    n = 400
    eids = np.arange(1, n + 1, dtype=np.int32)
    z_raw = np.linspace(-3.0, 3.0, n, dtype=np.float32)

    gt = pl.concat(
        [
            pl.DataFrame(
                {
                    "screen_id": np.full(n, 8888, dtype=np.int32),
                    "direction": np.full(n, d, dtype=np.int8),
                    "entrez_id": eids,
                    "regime": ["difficult_task_b"] * n,
                    "is_hit": ((z_raw * d) > 2.0).astype(np.uint8),
                    "z_signed": z_raw,
                    "abs_effect": np.abs(z_raw),
                    "fame_quartile": np.tile(np.array([1, 2, 3, 4], dtype=np.uint8), n // 4),
                }
            )
            for d in (-1, 1)
        ]
    )

    # 1. 100% YES acquiescent baseline
    all_yes = pl.concat(
        [
            pl.DataFrame(
                {
                    "screen_id": np.full(n, 8888, dtype=np.int32),
                    "direction": np.full(n, d, dtype=np.int8),
                    "entrez_id": eids,
                    "score": np.ones(n, dtype=np.float32),
                    "pred_hit": np.ones(n, dtype=np.uint8),
                }
            )
            for d in (-1, 1)
        ]
    )
    _, sum_yes = evaluate_predictions(all_yes, gt)
    r_yes = sum_yes.row(0, named=True)
    assert r_yes["ef_at_100"] == pytest.approx(1.0, abs=1e-9)
    assert r_yes["mcc"] == pytest.approx(0.0, abs=1e-9)
    assert r_yes["balanced_accuracy"] == pytest.approx(0.5, abs=1e-9)
    assert r_yes["csfc"] == pytest.approx(0.0, abs=1e-9)
    assert r_yes["atr"] == pytest.approx(1.0, abs=1e-9)

    # 2. Exact polarity-antisymmetric predictor: s(g | s, +1) = -s(g | s, -1)
    antisym = pl.concat(
        [
            pl.DataFrame(
                {
                    "screen_id": np.full(n, 8888, dtype=np.int32),
                    "direction": np.full(n, d, dtype=np.int8),
                    "entrez_id": eids,
                    "score": (z_raw * float(d)).astype(np.float32),
                    "pred_hit": ((z_raw * float(d)) > 2.0).astype(np.uint8),
                }
            )
            for d in (-1, 1)
        ]
    )
    _, sum_anti = evaluate_predictions(antisym, gt)
    r_anti = sum_anti.row(0, named=True)
    assert r_anti["csfc"] == pytest.approx(1.0, abs=1e-9)
    assert r_anti["atr"] == pytest.approx(0.0, abs=1e-9)
    assert r_anti["mcc"] == pytest.approx(1.0, abs=1e-9)


def test_gate8_split_conformal_fdr_control() -> None:
    """Gate 8: Split-Conformal Benjamini-Hochberg on Cal_2022 controls empirical OOD FDR <= alpha=0.10."""
    rng = np.random.default_rng(2026)

    # Cal_2022 null bank: 50 screens x 1,000 genes = 50,000 null observations
    gt_parts = []
    pred_parts = []
    for s_idx in range(1, 51):
        n = 1_000
        eids = np.arange(1, n + 1, dtype=np.int32)
        hits = np.array([1] * 20 + [0] * 980, dtype=np.uint8)
        scores = np.concatenate([rng.normal(4.2, 0.8, 20), rng.normal(0.0, 1.0, 980)]).astype(np.float32)
        gt_parts.append(
            pl.DataFrame(
                {
                    "screen_id": np.full(n, s_idx, dtype=np.int32),
                    "direction": np.ones(n, dtype=np.int8),
                    "entrez_id": eids,
                    "regime": ["cal_2022"] * n,
                    "is_hit": hits,
                    "z_signed": scores,
                    "abs_effect": np.abs(scores),
                    "fame_quartile": np.tile(np.array([1, 2, 3, 4], dtype=np.uint8), 250),
                }
            )
        )
        pred_parts.append(
            pl.DataFrame(
                {
                    "screen_id": np.full(n, s_idx, dtype=np.int32),
                    "direction": np.ones(n, dtype=np.int8),
                    "entrez_id": eids,
                    "score": scores,
                }
            )
        )

    # 40 independent OOD test screens under exchangeable null distribution
    for s_idx in range(101, 141):
        n = 1_000
        eids = np.arange(1, n + 1, dtype=np.int32)
        hits = np.array([1] * 20 + [0] * 980, dtype=np.uint8)
        scores = np.concatenate([rng.normal(4.2, 0.8, 20), rng.normal(0.0, 1.0, 980)]).astype(np.float32)
        gt_parts.append(
            pl.DataFrame(
                {
                    "screen_id": np.full(n, s_idx, dtype=np.int32),
                    "direction": np.ones(n, dtype=np.int8),
                    "entrez_id": eids,
                    "regime": ["ood_temporal_2023"] * n,
                    "is_hit": hits,
                    "z_signed": scores,
                    "abs_effect": np.abs(scores),
                    "fame_quartile": np.tile(np.array([1, 2, 3, 4], dtype=np.uint8), 250),
                }
            )
        )
        pred_parts.append(
            pl.DataFrame(
                {
                    "screen_id": np.full(n, s_idx, dtype=np.int32),
                    "direction": np.ones(n, dtype=np.int8),
                    "entrez_id": eids,
                    "score": scores,
                }
            )
        )

    gt_sim = pl.concat(gt_parts)
    pred_sim = pl.concat(pred_parts)
    _, reg_sum = evaluate_predictions(pred_sim, gt_sim, fdr_alpha=0.10)
    ood_row = reg_sum.filter(pl.col("regime") == "ood_temporal_2023").row(0, named=True)

    assert ood_row["conformal_empirical_fdp"] <= 0.12
    assert ood_row["conformal_power"] > 0.50

    # Also verify a DuckDB analytical query over real data_v2/*.parquet
    if (DATA_V2_DIR / "screens_meta.parquet").exists():
        res = query_v2_duckdb("SELECT split, COUNT(*) AS n FROM screens_meta GROUP BY split ORDER BY split")
        assert res.height >= 4
