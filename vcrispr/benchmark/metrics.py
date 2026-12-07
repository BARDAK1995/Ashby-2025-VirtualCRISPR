"""Vectorized Wet-Lab Ranking, Dark-Genome, Counterfactual, and Conformal Metrics Engine."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import polars as pl
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from vcrispr import DATA_V2_DIR
from vcrispr.schemas.models import validate_ground_truth_table, validate_predictions_table


def compute_binary_confusion_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float | int]:
    """Compute exact confusion matrix and binary classification metrics.

    Strictly prevents Bug 1 (zero-negative FPR=0) and Bug 3 (fake ROC harmonic-mean F1).
    """
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}")

    n_total = int(yt.size)
    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fn = int(np.sum((yt == 1) & (yp == 0)))

    n_pos = tp + fn
    n_neg = fp + tn
    pred_pos = tp + fp

    pos_rate = float(pred_pos / n_total) if n_total > 0 else float("nan")
    precision = float(tp / pred_pos) if pred_pos > 0 else 0.0
    recall_tpr = float(tp / n_pos) if n_pos > 0 else float("nan")
    # Gate 2: When n_neg == 0 (e.g., HITS_ONLY unfiltered fallacy), FPR is undefined (NaN), NEVER 0.0!
    fpr = float(fp / n_neg) if n_neg > 0 else float("nan")

    # Gate 3: True F1 = 2*TP / (2*TP + FP + FN), NEVER 2*TPR*(1-FPR)/(TPR+1-FPR)
    denom_f1 = 2 * tp + fp + fn
    if n_pos == 0:
        f1 = float("nan")
    else:
        f1 = float((2 * tp) / denom_f1) if denom_f1 > 0 else 0.0

    if n_pos > 0 and n_neg > 0:
        tnr = tn / n_neg
        balanced_accuracy = float(0.5 * (recall_tpr + tnr))
        mcc_denom = float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn)
        mcc = float(((tp * tn) - (fp * fn)) / np.sqrt(mcc_denom)) if mcc_denom > 0.0 else 0.0
    else:
        balanced_accuracy = float("nan")
        mcc = float("nan")

    return {
        "n_total": n_total,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "pos_rate": pos_rate,
        "precision": precision,
        "recall_tpr": recall_tpr,
        "fpr": fpr,
        "f1": f1,
        "balanced_accuracy": balanced_accuracy,
        "mcc": mcc,
    }


def _expected_hits_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> tuple[float, int]:
    """Exact permutation-invariant expected true hits in top-K under arbitrary score ties."""
    n = y_true.size
    if n == 0 or k <= 0:
        return 0.0, 0
    k_eff = min(int(k), n)
    if k_eff == n:
        return float(np.sum(y_true)), k_eff

    # Find the k_eff-th largest score threshold
    part_idx = n - k_eff
    thresh = float(np.partition(scores, part_idx)[part_idx])

    strictly_greater = scores > thresh
    n_gt = int(np.sum(strictly_greater))
    h_gt = float(np.sum(y_true[strictly_greater]))

    remaining = k_eff - n_gt
    if remaining <= 0:
        return h_gt, k_eff

    tied = scores == thresh
    n_eq = int(np.sum(tied))
    h_eq = float(np.sum(y_true[tied]))
    expected = h_gt + remaining * (h_eq / max(n_eq, 1))
    return float(expected), k_eff


def _tie_invariant_ndcg_at_k(gains: np.ndarray, scores: np.ndarray, k: int) -> float:
    """Permutation-invariant graded NDCG@K averaging discount weights across tied score groups."""
    n = gains.size
    if n == 0 or k <= 0 or float(np.max(gains)) <= 0.0:
        return float("nan")
    k_eff = min(int(k), n)

    discounts = np.zeros(n, dtype=np.float64)
    discounts[:k_eff] = 1.0 / np.log2(np.arange(2, k_eff + 2, dtype=np.float64))

    ideal_gains = np.sort(gains)[::-1]
    idcg = float(np.dot(ideal_gains[:k_eff], discounts[:k_eff]))
    if idcg <= 0.0:
        return float("nan")

    # Sort descending by score; average discounts inside any tied score block
    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_gains = gains[order]

    # Fast check: if all adjacent scores in top-(k_eff+1) are distinct, no tie crosses boundary
    check_end = min(k_eff + 1, n)
    if check_end <= 1 or np.all(np.diff(sorted_scores[:check_end]) != 0.0):
        dcg = float(np.dot(sorted_gains[:k_eff], discounts[:k_eff]))
        return float(dcg / idcg)

    # Exact tie-block discount averaging across tied groups intersecting top-k_eff
    _, idx_start, counts = np.unique(-sorted_scores, return_index=True, return_counts=True)
    dcg = 0.0
    for start, cnt in zip(idx_start, counts):
        if start >= k_eff:
            break
        end = start + cnt
        avg_disc = float(np.mean(discounts[start:end]))
        if avg_disc > 0.0:
            dcg += float(np.sum(sorted_gains[start:end])) * avg_disc
    return float(dcg / idcg)


CAL_FOLD_FIT = "cal_fit"
CAL_FOLD_CONF = "cal_conf"


def _stable_pmid_key(pmid: str) -> str:
    """Deterministic, platform-independent ordering key for a PMID string."""
    return hashlib.sha256(f"vcrispr_cal_fold_v1::{pmid}".encode("utf-8")).hexdigest()


def assign_cal_folds(screens_meta: pl.DataFrame) -> dict[int, str]:
    """Deterministic PMID-grouped split of the cal_2022 screens into ``cal_fit`` and ``cal_conf``.

    * Every screen sharing a PMID lands in the same fold (no PMID crosses folds).
    * Folds are balanced on the number of evaluated (screen, direction) tasks with a greedy
      longest-processing-time assignment; PMIDs that contain an Activation-modality evaluated
      screen are assigned first and balanced separately so both folds see that stratum.
    * Ties are broken by a salted SHA-256 hash of the PMID, so the result does not depend on row
      order, Python hash seeds, or platform.

    ``cal_fit`` is used for every tuning / model-selection decision; ``cal_conf`` only supplies
    split-conformal null scores.
    """
    cal = screens_meta.filter(pl.col("split") == "cal_2022")
    if cal.height == 0:
        return {}

    has_regs = "eval_regimes" in cal.columns
    has_dirs = "eval_directions" in cal.columns
    pmid_tasks: dict[str, float] = {}
    pmid_act_tasks: dict[str, float] = {}
    pmid_sids: dict[str, list[int]] = {}
    for r in cal.to_dicts():
        pm = str(r["pmid"])
        sid = int(r["screen_id"])
        regs = list(r["eval_regimes"] or []) if has_regs else ["cal_2022"]
        n_dir = len(list(r["eval_directions"] or [])) if has_dirs else 1
        n_tasks = float(n_dir) if regs else 0.0
        is_act = str(r.get("crispr_modality", "")) == "Activation"
        pmid_sids.setdefault(pm, []).append(sid)
        # small per-screen weight also balances non-evaluated screens
        pmid_tasks[pm] = pmid_tasks.get(pm, 0.0) + n_tasks + 0.01
        pmid_act_tasks[pm] = pmid_act_tasks.get(pm, 0.0) + (n_tasks if is_act else 0.0)

    folds = (CAL_FOLD_FIT, CAL_FOLD_CONF)
    load_total = {f: 0.0 for f in folds}
    load_act = {f: 0.0 for f in folds}
    pmid_fold: dict[str, str] = {}

    act_pmids = [p for p in pmid_tasks if pmid_act_tasks[p] > 0.0]
    other_pmids = [p for p in pmid_tasks if pmid_act_tasks[p] <= 0.0]

    def _greedy(pmids: list[str], use_act: bool) -> None:
        key_load = pmid_act_tasks if use_act else pmid_tasks
        ordered = sorted(pmids, key=lambda p: (-key_load[p], _stable_pmid_key(p)))
        for p in ordered:
            loads = load_act if use_act else load_total
            # least-loaded fold; deterministic tie-break on fold order derived from the PMID hash
            tie_first = folds if int(_stable_pmid_key(p)[:8], 16) % 2 == 0 else folds[::-1]
            f_sel = min(tie_first, key=lambda f: (loads[f], load_total[f]))
            pmid_fold[p] = f_sel
            load_total[f_sel] += pmid_tasks[p]
            load_act[f_sel] += pmid_act_tasks[p]

    _greedy(act_pmids, use_act=True)
    _greedy(other_pmids, use_act=False)

    out: dict[int, str] = {}
    for p, sids in pmid_sids.items():
        for s in sids:
            out[int(s)] = pmid_fold[p]
    return out


def load_cal_fold_map(data_dir: Path | None = None) -> dict[int, str]:
    """Return {screen_id: 'cal_fit' | 'cal_conf'} for all cal_2022 screens.

    Reads the ``cal_fold`` column of screens_meta.parquet when present, otherwise recomputes the
    deterministic assignment from the same table.
    """
    d_dir = data_dir or DATA_V2_DIR
    sm = pl.read_parquet(d_dir / "screens_meta.parquet")
    if "cal_fold" in sm.columns:
        sub = sm.filter((pl.col("split") == "cal_2022") & pl.col("cal_fold").is_not_null())
        fmap = {int(s): str(f) for s, f in zip(sub["screen_id"].to_list(), sub["cal_fold"].to_list())}
        if fmap:
            return fmap
    return assign_cal_folds(sm)


def cal_fold_row_masks(
    gt_df: pl.DataFrame,
    fold_map: dict[int, str] | None = None,
    data_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Boolean row masks (cal_fit, cal_conf) over ``gt_df`` restricted to regime == 'cal_2022'."""
    fmap = fold_map if fold_map is not None else load_cal_fold_map(data_dir)
    cal_mask = gt_df["regime"].to_numpy() == "cal_2022"
    sids = gt_df["screen_id"].to_numpy()
    fit_ids = np.array(sorted(s for s, f in fmap.items() if f == CAL_FOLD_FIT), dtype=np.int64)
    conf_ids = np.array(sorted(s for s, f in fmap.items() if f == CAL_FOLD_CONF), dtype=np.int64)
    fit_mask = cal_mask & np.isin(sids, fit_ids)
    conf_mask = cal_mask & np.isin(sids, conf_ids)
    unassigned = int(np.sum(cal_mask & ~(fit_mask | conf_mask)))
    if unassigned > 0:
        raise ValueError(f"{unassigned} cal_2022 ground-truth rows have no cal_fold assignment")
    return fit_mask, conf_mask


def conformal_pvalues_from_cal_conf(
    scores: np.ndarray,
    is_hit: np.ndarray,
    cal_conf_mask: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Split-conformal p-values whose null bank is the non-hit rows of ``cal_conf`` only."""
    s = np.asarray(scores)
    null_mask = np.asarray(cal_conf_mask, dtype=bool) & (np.asarray(is_hit) == 0)
    null_scores = s[null_mask]
    return compute_split_conformal_pvalues(s, null_scores), int(null_scores.size)


def compute_split_conformal_pvalues(
    test_scores: np.ndarray,
    cal_null_scores: np.ndarray,
) -> np.ndarray:
    """Compute exact finite-sample split-conformal p-values from Cal_2022 null scores.

    p_i = (1 + #{m in Cal_0 : S_m >= s_i}) / (1 + |Cal_0|)
    """
    cal_sorted = np.sort(np.asarray(cal_null_scores, dtype=np.float64))
    m = cal_sorted.size
    if m == 0:
        return np.ones(test_scores.shape[0], dtype=np.float32)

    # Number of calibration null scores >= test_score
    idx = np.searchsorted(cal_sorted, np.asarray(test_scores, dtype=np.float64), side="left")
    n_geq = m - idx
    pvals = (1.0 + n_geq) / (1.0 + m)
    return pvals.astype(np.float32)


def compute_split_conformal_bh(
    pvalues: np.ndarray,
    fdr_alpha: float = 0.10,
) -> np.ndarray:
    """Apply Benjamini-Hochberg step-up procedure at target FDR <= fdr_alpha within a screen."""
    p = np.asarray(pvalues, dtype=np.float64)
    n = p.size
    if n == 0:
        return np.zeros(0, dtype=np.uint8)

    order = np.argsort(p, kind="mergesort")
    p_sorted = p[order]
    thresholds = (np.arange(1, n + 1, dtype=np.float64) / n) * fdr_alpha
    passing = np.nonzero(p_sorted <= thresholds)[0]
    calls = np.zeros(n, dtype=np.uint8)
    if passing.size > 0:
        k_star = int(passing[-1]) + 1
        # Include exact ties at the boundary p-value for permutation invariance
        p_cutoff = p_sorted[k_star - 1]
        calls[p <= p_cutoff] = 1
    return calls


def _score_single_screen_task(
    y_true: np.ndarray,
    scores: np.ndarray,
    target_z: np.ndarray,
    fame_q: np.ndarray,
    entrez_ids: np.ndarray,
    pred_hit: np.ndarray,
    conformal_pval: np.ndarray | None,
    n_missing: int,
    fdr_alpha: float,
) -> dict[str, float | int]:
    """Compute all ranking, fame-bias, conformal, and binary metrics on one (screen_id, direction, regime) slice."""
    n = y_true.size
    n_pos = int(np.sum(y_true))
    n_neg = n - n_pos
    base_rate = float(n_pos / n) if n > 0 else float("nan")

    # 1. Enrichment Factor EF@50, EF@100, EF@200 and Recall@1%
    ef_metrics: dict[str, float] = {}
    for k in (50, 100, 200):
        if n_pos > 0 and n > 0:
            exp_hits, k_eff = _expected_hits_at_k(y_true, scores, k)
            prec_k = exp_hits / k_eff
            ef_metrics[f"ef_at_{k}"] = float(prec_k / base_rate) if base_rate > 0 else float("nan")
        else:
            ef_metrics[f"ef_at_{k}"] = float("nan")

    if n_pos > 0 and n > 0:
        k_1pct = max(1, int(round(0.01 * n)))
        exp_hits_1pct, _ = _expected_hits_at_k(y_true, scores, k_1pct)
        recall_at_1pct = float(exp_hits_1pct / n_pos)
    else:
        recall_at_1pct = float("nan")

    # 2. AUROC, AUPRC, AUPRC-Lift, NDCG@100
    if n_pos > 0 and n_neg > 0:
        auroc = float(roc_auc_score(y_true, scores))
        auprc = float(average_precision_score(y_true, scores))
        auprc_lift = float(auprc / base_rate) if base_rate > 0 else float("nan")
    else:
        auroc = float("nan")
        auprc = float("nan")
        auprc_lift = float("nan")

    gains = y_true.astype(np.float64) * (1.0 + np.maximum(0.0, target_z.astype(np.float64)))
    ndcg_at_100 = _tie_invariant_ndcg_at_k(gains, scores, 100) if n_pos > 0 else float("nan")

    # 3. Dark-Genome Recall_Q4@200 & Fame-Bias Index (FBI)
    q1_hits = (y_true == 1) & (fame_q == 1)
    q4_hits = (y_true == 1) & (fame_q == 4)
    n_q1 = int(np.sum(q1_hits))
    n_q4 = int(np.sum(q4_hits))

    if n_q1 > 0:
        exp_q1, _ = _expected_hits_at_k(q1_hits.astype(np.uint8), scores, 200)
        recall_q1_200 = float(exp_q1 / n_q1)
    else:
        recall_q1_200 = float("nan")

    if n_q4 > 0:
        exp_q4, _ = _expected_hits_at_k(q4_hits.astype(np.uint8), scores, 200)
        recall_q4_200 = float(exp_q4 / n_q4)
    else:
        recall_q4_200 = float("nan")

    if np.isfinite(recall_q1_200) and np.isfinite(recall_q4_200):
        fbi = float((recall_q1_200 + 0.01) / (recall_q4_200 + 0.01))
    else:
        fbi = float("nan")

    # Continuous fame bias on non-hits: Spearman(score, -entrez_id)
    neg_mask = y_true == 0
    if int(np.sum(neg_mask)) >= 10 and np.std(scores[neg_mask]) > 0.0:
        rho_fame, _ = spearmanr(scores[neg_mask], -entrez_ids[neg_mask].astype(np.float64))
        fbi_spearman = float(rho_fame) if np.isfinite(rho_fame) else 0.0
    else:
        fbi_spearman = 0.0

    # 4. Conformal discovery metrics
    if conformal_pval is not None and n_neg > 0:
        conf_calls = compute_split_conformal_bh(conformal_pval, fdr_alpha=fdr_alpha)
        conf_n = int(np.sum(conf_calls))
        conf_tp = int(np.sum((conf_calls == 1) & (y_true == 1)))
        conf_fp = conf_n - conf_tp
        conf_fdp = float(conf_fp / conf_n) if conf_n > 0 else 0.0
        conf_power = float(conf_tp / n_pos) if n_pos > 0 else float("nan")
    else:
        conf_n = 0
        conf_fdp = float("nan")
        conf_power = float("nan")

    # 5. Binary confusion metrics
    bin_metrics = compute_binary_confusion_metrics(y_true, pred_hit)

    return {
        **bin_metrics,
        "n_missing": int(n_missing),
        "base_hit_rate": base_rate,
        **ef_metrics,
        "recall_at_1pct": recall_at_1pct,
        "auroc": auroc,
        "auprc": auprc,
        "auprc_lift": auprc_lift,
        "ndcg_at_100": ndcg_at_100,
        "recall_q1_at_200": recall_q1_200,
        "recall_q4_at_200": recall_q4_200,
        "fbi": fbi,
        "fbi_spearman": fbi_spearman,
        "conformal_n_discoveries": conf_n,
        "conformal_empirical_fdp": conf_fdp,
        "conformal_power": conf_power,
    }


def evaluate_predictions(
    predictions: pl.DataFrame | Path | str,
    ground_truth: pl.DataFrame | Path | str | None = None,
    *,
    cal_predictions: pl.DataFrame | None = None,
    fdr_alpha: float = 0.10,
    binary_threshold: float = 0.5,
    only_scored_tasks: bool = True,
    regime_filter: str | list[str] | None = None,
    cal_null_screen_ids: set[int] | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Evaluate a model's predictions against VirtualCRISPR-Bench v2 ground truth.

    Returns
    -------
    per_screen_df : pl.DataFrame
        Per-(regime, screen_id, direction) metrics.
    regime_summary_df : pl.DataFrame
        Macro-averaged and pooled metrics per regime, including paired CSFC and ATR.
    """
    if isinstance(predictions, (str, Path)):
        pred_df = pl.read_parquet(predictions)
    else:
        pred_df = predictions

    if ground_truth is None:
        gt_df = pl.read_parquet(DATA_V2_DIR / "ground_truth.parquet")
    elif isinstance(ground_truth, (str, Path)):
        gt_df = pl.read_parquet(ground_truth)
    else:
        gt_df = ground_truth

    pred_df = validate_predictions_table(pred_df)
    gt_df = validate_ground_truth_table(gt_df)

    # Extract cal_conf null scores for Split-Conformal BH BEFORE task filtering.
    # Null bank = non-hit rows of the cal_conf half of cal_2022 (nothing is tuned on it). If the
    # ground truth is not the canonical table (e.g. synthetic unit tests whose cal screens are not
    # in screens_meta), all cal_2022 rows are used.
    cal_null_scores: np.ndarray | None = None
    cal_source = cal_predictions if cal_predictions is not None else pred_df
    if "conformal_pval" not in pred_df.columns:
        cal_sids = gt_df.filter(pl.col("regime") == "cal_2022").select("screen_id").unique()
        if cal_sids.height > 0 and cal_source.join(cal_sids, on="screen_id", how="semi").height > 0:
            null_ids = cal_null_screen_ids
            if null_ids is None:
                try:
                    fmap = load_cal_fold_map()
                except Exception:
                    fmap = {}
                gt_cal_ids = set(int(x) for x in cal_sids["screen_id"].to_list())
                if fmap and gt_cal_ids.issubset(set(fmap.keys())):
                    null_ids = {s for s, f in fmap.items() if f == CAL_FOLD_CONF}
            cal_gt = gt_df.filter((pl.col("regime") == "cal_2022") & (pl.col("is_hit") == 0))
            if null_ids is not None:
                cal_gt = cal_gt.filter(pl.col("screen_id").is_in(sorted(int(s) for s in null_ids)))
            cal_gt = cal_gt.select(["screen_id", "direction", "entrez_id"])
            cal_join = cal_gt.join(
                cal_source.select(["screen_id", "direction", "entrez_id", "score"]),
                on=["screen_id", "direction", "entrez_id"],
                how="inner",
            )
            if cal_join.height >= 100:
                cal_null_scores = cal_join["score"].to_numpy()

    # Restrict to scored (screen_id, direction) tasks BEFORE exploding regimes (50x faster on subset runs!)
    if only_scored_tasks:
        scored_tasks = pred_df.select(["screen_id", "direction"]).unique()
        gt_sub = gt_df.join(scored_tasks, on=["screen_id", "direction"], how="inner")
    else:
        gt_sub = gt_df

    if gt_sub.height == 0:
        return pl.DataFrame(), pl.DataFrame()

    # Explode multi-regime ground truth so each evaluation regime gets its exact canonical universe
    if "regimes" in gt_sub.columns:
        gt_exp = gt_sub.explode("regimes").with_columns(pl.col("regimes").alias("eval_regime"))
    else:
        gt_exp = gt_sub.with_columns(pl.col("regime").alias("eval_regime"))

    # Filter to exact subset rows for subset regimes (simple_v2, difficult_task_b)
    if "in_simple_v2" in gt_exp.columns:
        gt_exp = gt_exp.filter((pl.col("eval_regime") != "simple_v2") | pl.col("in_simple_v2"))
    if "in_difficult_task_b" in gt_exp.columns:
        gt_exp = gt_exp.filter(
            (pl.col("eval_regime") != "difficult_task_b") | pl.col("in_difficult_task_b")
        )

    if regime_filter is not None:
        regimes_keep = [regime_filter] if isinstance(regime_filter, str) else list(regime_filter)
        gt_exp = gt_exp.filter(pl.col("eval_regime").is_in(regimes_keep))

    gt_eval = gt_exp
    if gt_eval.height == 0:
        return pl.DataFrame(), pl.DataFrame()

    # Left-join ground_truth -> predictions so missing gene predictions are NEVER dropped (Gate 4!)
    pred_cols = ["screen_id", "direction", "entrez_id", "score"]
    for opt_col in ("pred_hit", "conformal_pval", "is_missing"):
        if opt_col in pred_df.columns:
            pred_cols.append(opt_col)

    joined = gt_eval.join(
        pred_df.select(pred_cols),
        on=["screen_id", "direction", "entrez_id"],
        how="left",
    )

    valid_scores = pred_df["score"].to_numpy()
    fill_score = float(min(0.0, float(np.min(valid_scores)))) if valid_scores.size > 0 else 0.0

    # Track missing rows (either omitted from pred_df or explicitly flagged is_missing == 1)
    if "is_missing" in joined.columns:
        missing_expr = pl.col("score").is_null() | (pl.col("is_missing") > 0)
    else:
        missing_expr = pl.col("score").is_null()

    joined = joined.with_columns(
        missing_expr.cast(pl.UInt8).alias("_missing_flag"),
        pl.col("score").fill_null(fill_score).cast(pl.Float32).alias("_score_clean"),
    )

    if "conformal_pval" not in joined.columns and cal_null_scores is not None:
        all_pvals = compute_split_conformal_pvalues(
            joined["_score_clean"].to_numpy(),
            cal_null_scores,
        )
        joined = joined.with_columns(pl.Series("conformal_pval", all_pvals))

    has_pval = "conformal_pval" in joined.columns
    has_pred_hit = "pred_hit" in joined.columns

    # Compute Counterfactual Sign-Flip Consistency (CSFC) & Acquiescence Trap Rate (ATR) per (eval_regime, screen_id)
    csfc_map: dict[tuple[str, int], tuple[float, float]] = {}
    pos_slice = joined.filter(pl.col("direction") == 1).select(
        [
            "eval_regime",
            "screen_id",
            "entrez_id",
            pl.col("_score_clean").alias("s_pos"),
            (
                pl.col("pred_hit").fill_null(0).cast(pl.UInt8)
                if has_pred_hit
                else (pl.col("_score_clean") >= binary_threshold).cast(pl.UInt8)
            ).alias("h_pos"),
        ]
    )
    neg_slice = joined.filter(pl.col("direction") == -1).select(
        [
            "eval_regime",
            "screen_id",
            "entrez_id",
            pl.col("_score_clean").alias("s_neg"),
            (
                pl.col("pred_hit").fill_null(0).cast(pl.UInt8)
                if has_pred_hit
                else (pl.col("_score_clean") >= binary_threshold).cast(pl.UInt8)
            ).alias("h_neg"),
        ]
    )
    if pos_slice.height > 0 and neg_slice.height > 0:
        paired = pos_slice.join(neg_slice, on=["eval_regime", "screen_id", "entrez_id"], how="inner")
        if paired.height > 0:
            for (reg_key, sid_key), grp in paired.group_by(["eval_regime", "screen_id"], maintain_order=False):
                sp = grp["s_pos"].to_numpy()
                sn = grp["s_neg"].to_numpy()
                hp = grp["h_pos"].to_numpy()
                hn = grp["h_neg"].to_numpy()
                if sp.size >= 2 and np.std(sp) > 0.0 and np.std(sn) > 0.0:
                    # Handle near-exact linear antisymmetry cleanly without floating-point rank noise
                    if np.allclose(sp, -sn, atol=1e-6):
                        csfc_val = 1.0
                    else:
                        rho, _ = spearmanr(sp, -sn)
                        csfc_val = float(rho) if np.isfinite(rho) else 0.0
                else:
                    csfc_val = 0.0
                atr_val = float(np.mean((hp == 1) & (hn == 1)))
                csfc_map[(str(reg_key), int(sid_key))] = (csfc_val, atr_val)

    # Evaluate each (eval_regime, screen_id, direction) task
    screen_rows: list[dict[str, Any]] = []
    target_z_col = "target_z" if "target_z" in joined.columns else None

    for (reg_val, sid_val, dir_val), grp in joined.group_by(
        ["eval_regime", "screen_id", "direction"], maintain_order=False
    ):
        y_true = grp["is_hit"].to_numpy()
        scores = grp["_score_clean"].to_numpy()
        if target_z_col is not None:
            tz = grp[target_z_col].to_numpy()
        else:
            tz = grp["z_signed"].to_numpy() * float(dir_val)
        fame_q = grp["fame_quartile"].to_numpy()
        eids = grp["entrez_id"].to_numpy()
        n_miss = int(grp["_missing_flag"].sum())
        pvals = grp["conformal_pval"].fill_null(1.0).to_numpy() if has_pval else None

        if has_pred_hit:
            phit = grp["pred_hit"].fill_null(0).cast(pl.UInt8).to_numpy()
        elif pvals is not None and int(np.sum(y_true == 0)) > 0:
            phit = compute_split_conformal_bh(pvals, fdr_alpha=fdr_alpha)
        else:
            phit = (scores >= binary_threshold).astype(np.uint8)

        m = _score_single_screen_task(
            y_true=y_true,
            scores=scores,
            target_z=tz,
            fame_q=fame_q,
            entrez_ids=eids,
            pred_hit=phit,
            conformal_pval=pvals,
            n_missing=n_miss,
            fdr_alpha=fdr_alpha,
        )
        csfc_v, atr_v = csfc_map.get((str(reg_val), int(sid_val)), (float("nan"), float("nan")))
        screen_rows.append(
            {
                "regime": str(reg_val),
                "screen_id": int(sid_val),
                "direction": int(dir_val),
                **m,
                "csfc": csfc_v,
                "atr": atr_v,
            }
        )

    per_screen_df = pl.DataFrame(screen_rows).sort(["regime", "screen_id", "direction"])

    # Aggregate macro-averaged + pooled regime summary
    summary_rows: list[dict[str, Any]] = []
    macro_cols = [
        "ef_at_50",
        "ef_at_100",
        "ef_at_200",
        "recall_at_1pct",
        "auroc",
        "auprc",
        "auprc_lift",
        "ndcg_at_100",
        "recall_q1_at_200",
        "recall_q4_at_200",
        "fbi",
        "fbi_spearman",
        "conformal_empirical_fdp",
        "conformal_power",
        "csfc",
        "atr",
    ]
    for (reg_val,), rgrp in per_screen_df.group_by(["regime"], maintain_order=True):
        tp_sum = int(rgrp["tp"].sum())
        fp_sum = int(rgrp["fp"].sum())
        tn_sum = int(rgrp["tn"].sum())
        fn_sum = int(rgrp["fn"].sum())
        n_tot = tp_sum + fp_sum + tn_sum + fn_sum
        n_p = tp_sum + fn_sum
        n_n = fp_sum + tn_sum

        prec_pool = float(tp_sum / (tp_sum + fp_sum)) if (tp_sum + fp_sum) > 0 else 0.0
        rec_pool = float(tp_sum / n_p) if n_p > 0 else float("nan")
        fpr_pool = float(fp_sum / n_n) if n_n > 0 else float("nan")
        f1_denom = 2 * tp_sum + fp_sum + fn_sum
        f1_pool = float((2 * tp_sum) / f1_denom) if (n_p > 0 and f1_denom > 0) else (float("nan") if n_p == 0 else 0.0)
        if n_p > 0 and n_n > 0:
            bacc_pool = float(0.5 * (rec_pool + (tn_sum / n_n)))
            m_den = float(tp_sum + fp_sum) * float(tp_sum + fn_sum) * float(tn_sum + fp_sum) * float(tn_sum + fn_sum)
            mcc_pool = float(((tp_sum * tn_sum) - (fp_sum * fn_sum)) / np.sqrt(m_den)) if m_den > 0 else 0.0
        else:
            bacc_pool = float("nan")
            mcc_pool = float("nan")

        macro_vals: dict[str, float] = {}
        for mc in macro_cols:
            arr = rgrp[mc].to_numpy()
            finite = arr[np.isfinite(arr)]
            macro_vals[mc] = float(np.mean(finite)) if finite.size > 0 else float("nan")

        summary_rows.append(
            {
                "regime": str(reg_val),
                "n_screen_tasks": rgrp.height,
                "n_total": n_tot,
                "n_pos": n_p,
                "n_neg": n_n,
                "n_missing": int(rgrp["n_missing"].sum()),
                "tp": tp_sum,
                "fp": fp_sum,
                "tn": tn_sum,
                "fn": fn_sum,
                "pos_rate": float((tp_sum + fp_sum) / n_tot) if n_tot > 0 else float("nan"),
                "precision": prec_pool,
                "recall_tpr": rec_pool,
                "fpr": fpr_pool,
                "f1": f1_pool,
                "balanced_accuracy": bacc_pool,
                "mcc": mcc_pool,
                "conformal_total_discoveries": int(rgrp["conformal_n_discoveries"].sum()),
                **macro_vals,
            }
        )

    regime_summary_df = pl.DataFrame(summary_rows).sort("regime")
    return per_screen_df, regime_summary_df


def evaluate_run_collection(
    multi_run_predictions: pl.DataFrame | Path | str,
    ground_truth: pl.DataFrame | Path | str | None = None,
    *,
    fdr_alpha: float = 0.10,
    regime_filter: str | list[str] | None = None,
) -> pl.DataFrame:
    """Evaluate a multi-run prediction table (keyed by run_id) and return a unified leaderboard."""
    if isinstance(multi_run_predictions, (str, Path)):
        all_preds = pl.read_parquet(multi_run_predictions)
    else:
        all_preds = multi_run_predictions

    if ground_truth is None:
        gt_df = pl.read_parquet(DATA_V2_DIR / "ground_truth.parquet")
    elif isinstance(ground_truth, (str, Path)):
        gt_df = pl.read_parquet(ground_truth)
    else:
        gt_df = ground_truth

    all_preds = validate_predictions_table(all_preds, require_run_id=True)
    meta_cols = [
        c
        for c in ("branch", "provider", "model_family", "prompt_name", "benchmark_scope")
        if c in all_preds.columns
    ]

    summaries: list[pl.DataFrame] = []
    for (run_id_val,), r_df in all_preds.group_by(["run_id"], maintain_order=True):
        _, reg_sum = evaluate_predictions(
            r_df.drop("run_id"),
            gt_df,
            fdr_alpha=fdr_alpha,
            only_scored_tasks=True,
            regime_filter=regime_filter,
        )
        if reg_sum.height == 0:
            continue
        extra = [pl.lit(str(run_id_val)).alias("run_id")]
        for mc in meta_cols:
            extra.append(pl.lit(str(r_df[mc][0])).alias(mc))
        reg_sum = reg_sum.with_columns(extra)
        front = ["run_id", *meta_cols]
        rest = [c for c in reg_sum.columns if c not in front]
        summaries.append(reg_sum.select([*front, *rest]))

    if not summaries:
        return pl.DataFrame()
    return pl.concat(summaries, how="diagonal_relaxed").sort(["regime", "mcc"], descending=[False, True])


def query_v2_duckdb(sql: str, data_dir: Path | None = None) -> pl.DataFrame:
    """Execute read-only analytical SQL directly over data_v2/*.parquet via DuckDB."""
    d_dir = data_dir or DATA_V2_DIR
    con = duckdb.connect(database=":memory:")
    for pq_file in sorted(d_dir.glob("*.parquet")):
        view_name = pq_file.stem
        escaped = str(pq_file).replace("'", "''")
        con.execute(f"CREATE VIEW {view_name} AS SELECT * FROM read_parquet('{escaped}')")
    return pl.from_arrow(con.sql(sql).to_arrow_table())
