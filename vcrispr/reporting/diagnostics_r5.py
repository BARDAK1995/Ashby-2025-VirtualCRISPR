"""Round 5 diagnostics: 3-way (R4 vs R5-A vs R5-B) paired comparisons, sensitivity, and conformal FDP/power.

Outputs
-------
vcrispr/data_v2/diagnostics_r5.json
vcrispr/data_v2/diagnostics_r5_per_task.parquet
vcrispr/docs/ROUND5_DIAGNOSTICS.md

Held-out claims use only the held-out regimes below; cal_2022 is excluded (its cal_fit half is used
for tuning and its cal_conf half supplies conformal null scores).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy.stats import wilcoxon

from vcrispr import DATA_V2_DIR, PACKAGE_DIR
from vcrispr.benchmark.metrics import evaluate_predictions, load_cal_fold_map

R4_DIR = PACKAGE_DIR / "data_v2_round4_backup"
R5A_DIR = PACKAGE_DIR / "data_v2_round5a_backup"

HELD_OUT_REGIMES = [
    "ood_temporal_2023",
    "ood_cell",
    "ood_modality",
    "ood_frontier",
    "simple_v2",
    "difficult_task_b",
]
FULL_UNIVERSE_REGIMES = ["ood_temporal_2023", "ood_cell", "ood_modality", "ood_frontier"]

MODELS: dict[str, str] = {
    "ridge": "predictions_models/b1_kronecker_ridge.parquet",
    "lgbm": "predictions_models/b2_lgbm_multimodal.parquet",
    "moddrop": "predictions_models/vcrispr_v2_ensemble.parquet",
    "no_moddrop": "predictions_models/vcrispr_v2_no_moddrop.parquet",
    "summer_knn": "predictions_rag/summer_knn.parquet",
    "hybrid": "predictions_rag/vcrispr_v2_summer_hybrid.parquet",
    "simple_hybrid": "predictions_rag/vcrispr_v2_simple_hybrid.parquet",
}
MODEL_PAIRS: list[tuple[str, str]] = [
    ("ridge", "moddrop"),
    ("ridge", "no_moddrop"),
    ("ridge", "hybrid"),
    ("ridge", "simple_hybrid"),
    ("no_moddrop", "moddrop"),
    ("moddrop", "hybrid"),
    ("moddrop", "simple_hybrid"),
    ("hybrid", "simple_hybrid"),
]
TIE_TOL = 1e-6

# Result tables of paired Wilcoxon tests that the markdown report shows. Together they form the
# one family over which the Holm adjustment runs.
PAIRED_TEST_TABLES = (
    "paired_r5b_vs_r5a",
    "paired_r5b_vs_r4",
    "paired_r5a_vs_r4",
    "paired_between_models_r5b",
    "ridge_vs_neural_gap_strata",
)
REPORTED_METRIC = "ef_at_50"


def holm_adjust(pvals: Any) -> list[float]:
    """Holm step-down adjusted p-values, in the input order, capped at 1."""
    p = np.asarray(pvals, dtype=np.float64)
    m = p.size
    order = np.argsort(p, kind="stable")
    stepped = np.maximum.accumulate((m - np.arange(m)) * p[order])
    adj = np.empty(m, dtype=np.float64)
    adj[order] = np.minimum(stepped, 1.0)
    return adj.tolist()


def _f(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _summary_stats(a: np.ndarray) -> dict[str, Any]:
    a = np.asarray(a, dtype=np.float64)
    a = a[np.isfinite(a)]
    n = int(a.size)
    if n == 0:
        return {"mean": None, "sem": None, "median": None, "n": 0}
    sem = float(np.std(a, ddof=1) / math.sqrt(n)) if n > 1 else None
    return {
        "mean": float(np.mean(a)),
        "sem": sem,
        "median": float(np.median(a)),
        "n": n,
    }


def paired_stats(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    """Paired comparison of b vs a (positive diff = b better): mean ± SEM, median, W/T/L, Wilcoxon p."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    d = b - a
    sa = _summary_stats(a)
    sb = _summary_stats(b)
    sd = _summary_stats(d)
    wins = int(np.sum(d > TIE_TOL))
    losses = int(np.sum(d < -TIE_TOL))
    ties = int(sa["n"] - wins - losses)
    p = None
    if wins + losses >= 2:
        try:
            p = float(wilcoxon(a, b, zero_method="wilcox", alternative="two-sided").pvalue)
        except ValueError:
            p = None
    return {
        "n_tasks": sa["n"],
        "mean_a": sa["mean"],
        "sem_a": sa["sem"],
        "median_a": sa["median"],
        "mean_b": sb["mean"],
        "sem_b": sb["sem"],
        "median_b": sb["median"],
        "mean_diff_b_minus_a": sd["mean"],
        "sem_diff": sd["sem"],
        "median_diff_b_minus_a": sd["median"],
        "wins_b": wins,
        "ties": ties,
        "losses_b": losses,
        "wilcoxon_p": p,
    }


def _evaluate_dir(d_dir: Path, gt_df: pl.DataFrame, tag: str) -> pl.DataFrame:
    parts: list[pl.DataFrame] = []
    for name, rel in MODELS.items():
        p = d_dir / rel
        if not p.exists():
            continue
        pred = pl.read_parquet(p)
        per_task, _ = evaluate_predictions(pred, gt_df, fdr_alpha=0.10, only_scored_tasks=True)
        parts.append(
            per_task.select(
                [
                    "regime",
                    "screen_id",
                    "direction",
                    "n_pos",
                    "n_total",
                    "base_hit_rate",
                    "ef_at_50",
                    "ef_at_100",
                    "auprc_lift",
                    "recall_q1_at_200",
                    "recall_q4_at_200",
                    "conformal_n_discoveries",
                    "conformal_empirical_fdp",
                    "conformal_power",
                ]
            ).with_columns(pl.lit(name).alias("model"), pl.lit(tag).alias("round"))
        )
        print(f"[diagnostics_r5] evaluated {tag}/{name}", flush=True)
    return pl.concat(parts, how="vertical")


def _task_vec(pt: pl.DataFrame, rnd: str, model: str, regime: str, metric: str) -> pl.DataFrame:
    return pt.filter((pl.col("round") == rnd) & (pl.col("model") == model) & (pl.col("regime") == regime)).select(
        ["screen_id", "direction", pl.col(metric).alias(f"{metric}__{rnd}__{model}")]
    )


def _paired_from_frames(pt: pl.DataFrame, regime: str, a: tuple[str, str], b: tuple[str, str], metric: str):
    va = _task_vec(pt, a[0], a[1], regime, metric)
    vb = _task_vec(pt, b[0], b[1], regime, metric)
    if va.height == 0 or vb.height == 0:
        return None
    j = va.join(vb, on=["screen_id", "direction"], how="inner")
    return paired_stats(j[j.columns[2]].to_numpy(), j[j.columns[3]].to_numpy())


def _nearest_train_similarity() -> dict[int, float]:
    """Max cosine similarity of each screen's (phenotype-summary + cell-summary) embedding to train screens."""
    sdir = DATA_V2_DIR / "tensor_store"
    sm = pl.read_parquet(sdir / "screens_ordered.parquet")
    ph = np.load(sdir / "screen_pheno_sum.npy", mmap_mode="r").astype(np.float32)
    ce = np.load(sdir / "screen_cell_sum.npy", mmap_mode="r").astype(np.float32)
    emb = np.concatenate([ph, 0.5 * ce], axis=1)
    emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8)
    is_train = sm["split"].is_in(["train", "train_aux_species"]).to_numpy() & sm["full_size_available"].to_numpy()
    tr = emb[is_train]
    tr_pm = sm["pmid"].to_numpy()[is_train]
    out: dict[int, float] = {}
    sims = emb @ tr.T
    for i, (sid, pm) in enumerate(zip(sm["screen_id"].to_list(), sm["pmid"].to_list())):
        row = np.where(tr_pm == pm, -np.inf, sims[i])
        out[int(sid)] = float(np.max(row)) if row.size else float("nan")
    return out


def _tercile_labels(vals: np.ndarray, prefix: str) -> list[str]:
    q1, q2 = np.nanquantile(vals, [1 / 3, 2 / 3])
    return [f"{prefix}_T1_low" if v <= q1 else (f"{prefix}_T2_mid" if v <= q2 else f"{prefix}_T3_high") for v in vals]


def _fdp_power(pt: pl.DataFrame, rnd: str, model: str, regime: str) -> dict[str, Any] | None:
    sub = pt.filter((pl.col("round") == rnd) & (pl.col("model") == model) & (pl.col("regime") == regime))
    if sub.height == 0:
        return None
    n_disc = sub["conformal_n_discoveries"].to_numpy().astype(np.float64)
    fdp = sub["conformal_empirical_fdp"].to_numpy().astype(np.float64)
    pw = sub["conformal_power"].to_numpy().astype(np.float64)
    n_pos = sub["n_pos"].to_numpy().astype(np.float64)
    fp = np.where(np.isfinite(fdp), np.round(fdp * n_disc), 0.0)
    tp = n_disc - fp
    tot_disc = float(n_disc.sum())
    tot_tp = float(tp.sum())
    tot_fp = float(fp.sum())
    tot_pos = float(n_pos.sum())
    m_fdp = _summary_stats(fdp)
    m_pw = _summary_stats(pw)
    return {
        "n_tasks": int(sub.height),
        "macro_fdp": m_fdp["mean"],
        "sem_fdp": m_fdp["sem"],
        "pooled_fdp": (float(tot_fp / tot_disc) if tot_disc > 0 else None),
        "total_discoveries": int(tot_disc),
        "total_tp": int(tot_tp),
        "total_fp": int(tot_fp),
        "total_pos": int(tot_pos),
        "tasks_with_discoveries": int(np.sum(n_disc > 0)),
        "zero_precision_tasks": int(np.sum((n_disc > 0) & (tp == 0))),
        "macro_power": m_pw["mean"],
        "sem_power": m_pw["sem"],
        "pooled_power": (float(tot_tp / tot_pos) if tot_pos > 0 else None),
    }


def _nonhit_tail_diagnostics(d_dir: Path, gt_df: pl.DataFrame, rnd: str) -> list[dict[str, Any]]:
    """Compare non-hit extreme upper quantiles across cal_conf vs ood_temporal_2023 / ood_cell."""
    fmap = load_cal_fold_map()
    cconf_sids = [int(s) for s, ff in fmap.items() if ff == "cal_conf"]
    gt_non = gt_df.filter(pl.col("is_hit") == 0).select(["screen_id", "direction", "entrez_id", "regime"]).unique()
    rows: list[dict[str, Any]] = []
    for m in ("ridge", "moddrop", "hybrid", "simple_hybrid"):
        p = d_dir / MODELS[m]
        if not p.exists():
            continue
        pred = pl.read_parquet(p)
        if "score" not in pred.columns:
            continue
        j = pred.select(["screen_id", "direction", "entrez_id", "score"]).join(
            gt_non, on=["screen_id", "direction", "entrez_id"], how="inner"
        )
        splits = [
            ("cal_conf", j.filter(pl.col("screen_id").is_in(cconf_sids))),
            ("ood_temporal_2023", j.filter(pl.col("regime") == "ood_temporal_2023")),
            ("ood_cell", j.filter(pl.col("regime") == "ood_cell")),
        ]
        for sname, sub in splits:
            if sub.height == 0:
                continue
            arr = sub["score"].to_numpy().astype(np.float64)
            q99, q999, q9999 = np.quantile(arr, [0.99, 0.999, 0.9999])
            tmeans = (
                sub.group_by(["screen_id", "direction"]).agg(pl.col("score").mean().alias("m"))["m"].to_numpy()
            )
            rows.append(
                {
                    "round": rnd,
                    "model": m,
                    "slice": sname,
                    "n_nonhits": int(arr.size),
                    "score_mean": float(np.mean(arr)),
                    "score_std": float(np.std(arr)),
                    "task_mean_std": float(np.std(tmeans)) if tmeans.size else 0.0,
                    "q99": float(q99),
                    "q999": float(q999),
                    "q9999": float(q9999),
                }
            )
    return rows


def _seed_auprc(d_dir: Path) -> dict[str, Any]:
    p = d_dir / "predictions_models" / "set_ranker_telemetry.json"
    if not p.exists():
        return {}
    tel = json.loads(p.read_text(encoding="utf-8"))
    out: dict[str, Any] = {}
    for key in ("ensemble_seeds", "ablation_seeds"):
        rows = tel.get(key, [])
        vals = [r.get("final_avg_cal_fit_auprc", r.get("best_cal_auprc")) for r in rows]
        out[key] = [
            {
                "seed": r.get("seed"),
                "best_epoch": r.get("best_epoch"),
                "topk_epochs": r.get("topk_epochs"),
                "best_cal_auprc": r.get("best_cal_auprc"),
                "final_avg_cal_fit_auprc": r.get("final_avg_cal_fit_auprc"),
                "final_avg_cal_fit_pooled_auprc": r.get("final_avg_cal_fit_pooled_auprc"),
                "ep1_pooled_auprc": (r.get("epoch_cal_fit_pooled_auprc") or [None])[0],
                "has_external_features": r.get("has_external_features"),
            }
            for r in rows
        ]
        vals = [v for v in vals if v is not None]
        out[f"{key}_spread"] = (max(vals) - min(vals)) if vals else None
    out["epochs_per_seed"] = tel.get("epochs_per_seed")
    return out


def _gap_strata(pt: pl.DataFrame, rnd: str, notes: list[str]) -> tuple[list[dict[str, Any]], int]:
    meta = pl.read_parquet(DATA_V2_DIR / "screens_meta.parquet").select(["screen_id", "crispr_modality"])
    try:
        sim_map = _nearest_train_similarity()
    except Exception as exc:  # pragma: no cover - optional diagnostic
        sim_map = {}
        notes.append(f"nearest-train similarity unavailable: {exc}")
    base = (
        pt.filter((pl.col("round") == rnd) & pl.col("regime").is_in(FULL_UNIVERSE_REGIMES))
        .sort(["screen_id", "direction", "regime"])
        .unique(subset=["model", "screen_id", "direction"], keep="first", maintain_order=True)
    )
    wide = None
    for m in ("ridge", "moddrop", "no_moddrop", "hybrid", "simple_hybrid"):
        v = base.filter(pl.col("model") == m).select(
            ["screen_id", "direction", "base_hit_rate", pl.col("ef_at_50").alias(f"ef50_{m}")]
        )
        if v.height == 0:
            continue
        wide = v if wide is None else wide.join(v.drop("base_hit_rate"), on=["screen_id", "direction"], how="inner")
    strata_rows: list[dict[str, Any]] = []
    if wide is None or wide.height == 0:
        return strata_rows, 0
    wide = wide.join(meta, on="screen_id", how="left").with_columns(
        pl.Series("hit_rate_tercile", _tercile_labels(wide["base_hit_rate"].to_numpy(), "hitrate")),
        pl.Series(
            "nearest_train_sim",
            np.array([sim_map.get(int(s), np.nan) for s in wide["screen_id"].to_list()], dtype=np.float64),
        ),
    )
    if sim_map:
        wide = wide.with_columns(
            pl.Series("similarity_tercile", _tercile_labels(wide["nearest_train_sim"].to_numpy(), "sim"))
        )
    strat_cols = ["hit_rate_tercile", "crispr_modality"] + (["similarity_tercile"] if sim_map else [])
    for sc in strat_cols:
        for (lvl,), g in wide.group_by([sc], maintain_order=False):
            for neural in ("moddrop", "no_moddrop", "hybrid", "simple_hybrid"):
                if f"ef50_{neural}" not in g.columns:
                    continue
                st = paired_stats(g["ef50_ridge"].to_numpy(), g[f"ef50_{neural}"].to_numpy())
                strata_rows.append({"stratum": sc, "level": str(lvl), "neural": neural, "metric": "ef_at_50", **st})
    strata_rows.sort(key=lambda r: (r["stratum"], r["level"], r["neural"]))
    return strata_rows, int(wide.height)


def _ood_cell_sensitivity(pt: pl.DataFrame, round_tags: list[str]) -> list[dict[str, Any]]:
    """Measure ood_cell sensitivity to single-positive (n_pos == 1) ultra-sparse tasks."""
    rows: list[dict[str, Any]] = []
    for rnd in round_tags:
        for m in MODELS:
            sub = pt.filter((pl.col("round") == rnd) & (pl.col("model") == m) & (pl.col("regime") == "ood_cell"))
            if sub.height == 0:
                continue
            no_single = sub.filter(pl.col("n_pos") > 1)
            s_all = _summary_stats(sub["ef_at_50"].to_numpy())
            s_ns = _summary_stats(no_single["ef_at_50"].to_numpy())
            n1 = int(sub.filter(pl.col("n_pos") == 1).height)
            rows.append(
                {
                    "round": rnd,
                    "model": m,
                    "n_all": s_all["n"],
                    "n_single_pos_excluded": n1,
                    "ef50_all_mean": s_all["mean"],
                    "ef50_all_sem": s_all["sem"],
                    "ef50_all_median": s_all["median"],
                    "ef50_ex_single_mean": s_ns["mean"],
                    "ef50_ex_single_sem": s_ns["sem"],
                    "ef50_ex_single_median": s_ns["median"],
                }
            )
    return rows


def _fmt(v: Any, d: int = 2) -> str:
    return "n/a" if v is None else f"{v:.{d}f}"


def _fmt_p(p: Any) -> str:
    if p is None:
        return "n/a"
    return f"{p:.2e}" if p < 1e-3 else f"{p:.3g}"


def _paired_round_block(pt: pl.DataFrame, rnd_a: str, rnd_b: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for reg in HELD_OUT_REGIMES:
        for m in MODELS:
            for metric in ("ef_at_50", "ef_at_100"):
                st = _paired_from_frames(pt, reg, (rnd_a, m), (rnd_b, m), metric)
                if st is not None:
                    rows.append({"regime": reg, "model": m, "metric": metric, **st})
    return rows


def _paired_between_block(pt: pl.DataFrame, rnd: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for reg in HELD_OUT_REGIMES:
        for a, b in MODEL_PAIRS:
            st = _paired_from_frames(pt, reg, (rnd, a), (rnd, b), "ef_at_50")
            if st is not None:
                rows.append({"regime": reg, "a": a, "b": b, "metric": "ef_at_50", **st})
    return rows


def _reported_rows(res: dict[str, Any], key: str) -> list[dict[str, Any]]:
    """Rows of one paired-test table that the markdown report shows."""
    return [r for r in res.get(key, []) if r["metric"] == REPORTED_METRIC]


def _add_holm(res: dict[str, Any]) -> None:
    """Holm-adjust the Wilcoxon p of every reported paired test, as one family over all tables."""
    rows = [r for key in PAIRED_TEST_TABLES for r in _reported_rows(res, key)]
    tested = [r for r in rows if r["wilcoxon_p"] is not None]
    for r in rows:
        r["wilcoxon_p_holm"] = None
    for r, q in zip(tested, holm_adjust([r["wilcoxon_p"] for r in tested])):
        r["wilcoxon_p_holm"] = q
    res["holm_family_size"] = len(tested)


def run_diagnostics(out_json: Path | None = None, out_md: Path | None = None) -> dict[str, Any]:
    gt_df = pl.read_parquet(DATA_V2_DIR / "ground_truth.parquet")
    round_dirs: list[tuple[str, Path]] = []
    for tag, name, d_dir in (("r4", "Round 4", R4_DIR), ("r5a", "Round 5-A", R5A_DIR)):
        if d_dir.exists():
            round_dirs.append((tag, d_dir))
        else:
            print(f"[diagnostics_r5] skipping {name}: backup folder {d_dir} not found", flush=True)
    round_dirs.append(("r5b", DATA_V2_DIR))
    round_tags = [r for r, _ in round_dirs]

    gt_checks: dict[str, bool] = {}
    keys = ["screen_id", "direction", "entrez_id"]
    for tag, d_dir in round_dirs[:-1]:
        gt_other = pl.read_parquet(d_dir / "ground_truth.parquet")
        gt_checks[tag] = bool(
            gt_df.height == gt_other.height and gt_df.select([*keys, "is_hit"]).equals(gt_other.select([*keys, "is_hit"]))
        )

    pt = pl.concat([_evaluate_dir(d_dir, gt_df, tag) for tag, d_dir in round_dirs], how="vertical")
    pt.write_parquet(DATA_V2_DIR / "diagnostics_r5_per_task.parquet", compression="zstd")

    notes = [
        "Round 4 conformal p-values used all cal_2022 non-hits; Round 5-A and 5-B use only cal_conf non-hits and tune on cal_fit.",
        "Round 5-B adds leak-safe external gene priors (ESM-2 PCA, DepMap <= held-out cell exclusion, STRING <= 2021-12-31) and within-task mean AUPRC checkpointing.",
        "cal_2022 is excluded from all held-out claims.",
    ]
    fmap = load_cal_fold_map()
    res: dict[str, Any] = {
        "rounds_evaluated": round_tags,
        "held_out_regimes": HELD_OUT_REGIMES,
        "ground_truth_identical_to_round4": gt_checks.get("r4"),
        "ground_truth_identical": gt_checks,
        "notes": notes,
        "cal_folds": {f: sorted(int(s) for s, ff in fmap.items() if ff == f) for f in ("cal_fit", "cal_conf")},
    }

    board: list[dict[str, Any]] = []
    for reg in [*HELD_OUT_REGIMES, "cal_2022"]:
        for rnd in round_tags:
            for m in MODELS:
                sub = pt.filter((pl.col("round") == rnd) & (pl.col("model") == m) & (pl.col("regime") == reg))
                if sub.height == 0:
                    continue
                e50 = _summary_stats(sub["ef_at_50"].to_numpy())
                e100 = _summary_stats(sub["ef_at_100"].to_numpy())
                ap = _summary_stats(sub["auprc_lift"].to_numpy())
                fp = _fdp_power(pt, rnd, m, reg) or {}
                board.append(
                    {
                        "regime": reg,
                        "round": rnd,
                        "model": m,
                        "n_tasks": e50["n"],
                        "ef50_mean": e50["mean"],
                        "ef50_sem": e50["sem"],
                        "ef50_median": e50["median"],
                        "ef100_mean": e100["mean"],
                        "ef100_sem": e100["sem"],
                        "auprc_lift_mean": ap["mean"],
                        "auprc_lift_sem": ap["sem"],
                        "macro_fdp": fp.get("macro_fdp"),
                        "pooled_fdp": fp.get("pooled_fdp"),
                        "macro_power": fp.get("macro_power"),
                        "pooled_power": fp.get("pooled_power"),
                        "total_discoveries": fp.get("total_discoveries"),
                        "tasks_with_discoveries": fp.get("tasks_with_discoveries"),
                        "zero_precision_tasks": fp.get("zero_precision_tasks"),
                    }
                )
    res["leaderboard"] = board

    if "r4" in round_tags and "r5a" in round_tags:
        res["paired_r5a_vs_r4"] = _paired_round_block(pt, "r4", "r5a")
        res["paired_between_models_r5a"] = _paired_between_block(pt, "r5a")
    if "r5a" in round_tags:
        res["paired_r5b_vs_r5a"] = _paired_round_block(pt, "r5a", "r5b")
    if "r4" in round_tags:
        res["paired_r5b_vs_r4"] = _paired_round_block(pt, "r4", "r5b")
    res["paired_between_models_r5b"] = _paired_between_block(pt, "r5b")

    res["ood_cell_outlier_sensitivity"] = _ood_cell_sensitivity(pt, round_tags)
    strata_rows, strata_n = _gap_strata(pt, "r5b", notes)
    res["gap_strata_task_count"] = strata_n
    res["ridge_vs_neural_gap_strata"] = strata_rows

    fdp_rows: list[dict[str, Any]] = []
    for reg in HELD_OUT_REGIMES:
        for m in MODELS:
            for rnd in round_tags:
                fp = _fdp_power(pt, rnd, m, reg)
                if fp is not None:
                    fdp_rows.append({"regime": reg, "model": m, "round": rnd, **fp})
    res["conformal_fdp_power"] = fdp_rows

    tail_rows: list[dict[str, Any]] = []
    for tag, d_dir in round_dirs:
        if tag in ("r5a", "r5b"):
            tail_rows.extend(_nonhit_tail_diagnostics(d_dir, gt_df, tag))
    res["nonhit_tail_diagnostics"] = tail_rows

    res["seed_auprc"] = {tag: _seed_auprc(d_dir) for tag, d_dir in round_dirs}
    sh_by_round: dict[str, Any] = {}
    for tag, d_dir in round_dirs:
        st_path = d_dir / "predictions_rag" / "simple_hybrid_telemetry.json"
        if st_path.exists():
            sh_by_round[tag] = json.loads(st_path.read_text(encoding="utf-8"))
    if sh_by_round:
        res["simple_hybrid_by_round"] = sh_by_round
        if "r5b" in sh_by_round:
            res["simple_hybrid"] = sh_by_round["r5b"]

    _add_holm(res)
    out_json = out_json or (DATA_V2_DIR / "diagnostics_r5.json")
    out_json.write_text(json.dumps(res, indent=2, default=_f), encoding="utf-8")
    out_md = out_md or (PACKAGE_DIR / "docs" / "ROUND5_DIAGNOSTICS.md")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(_render_markdown(res), encoding="utf-8")
    return res


def _render_paired_table(L: list[str], title: str, col_a: str, col_b: str, rows: list[dict[str, Any]]) -> None:
    L.append(title)
    L.append("")
    L.append(f"| Regime | Model | n | {col_a} | {col_b} | Δ ({col_b} − {col_a}) | W/T/L | p (nominal) | p (Holm) |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        L.append(
            f"| {r['regime']} | {r['model']} | {r['n_tasks']} | {_fmt(r['mean_a'])} ± {_fmt(r['sem_a'])} | "
            f"{_fmt(r['mean_b'])} ± {_fmt(r['sem_b'])} | {_fmt(r['mean_diff_b_minus_a'])} ± {_fmt(r['sem_diff'])} | "
            f"{r['wins_b']}/{r['ties']}/{r['losses_b']} | {_fmt_p(r['wilcoxon_p'])} | {_fmt_p(r['wilcoxon_p_holm'])} |"
        )
    L.append("")


def _render_markdown(res: dict[str, Any]) -> str:
    L: list[str] = []
    tags = res.get("rounds_evaluated", ["r5b"])
    L.append("# Round 5 Complete Diagnostics (`R4` -> `R5-A` -> `R5-B`)")
    L.append("")
    L.append("Generated by `vcrispr/reporting/diagnostics_r5.py`. Per-task metrics report mean ± SEM and median over tasks.")
    L.append("Held-out regimes only for claims; `cal_2022` rows are shown for reference and are not held out.")
    L.append(
        "`p (nominal)` is the two-sided Wilcoxon signed-rank p of each paired test, and `p (Holm)` adjusts it "
        f"for multiple comparisons by Holm's step-down method over all {res['holm_family_size']} paired tests "
        "in this file; only adjusted values below 0.05 are treated as significant."
    )
    L.append(f"Ground truth identical across rounds: `{res.get('ground_truth_identical')}`.")
    L.append("")
    cf = res.get("cal_folds", {})
    L.append(
        f"`cal_2022` split: `cal_fit` = {len(cf.get('cal_fit', []))} screens (tuning), "
        f"`cal_conf` = {len(cf.get('cal_conf', []))} screens (conformal null only), PMID-disjoint."
    )
    sh_map = res.get("simple_hybrid_by_round", {})
    for rnd in ("r5a", "r5b"):
        sh = sh_map.get(rnd)
        if sh:
            ap_map = sh.get("cal_fit_mean_task_ap_by_w", {})
            best_ap = sh.get("cal_fit_auprc") or ap_map.get(f"{sh['w_ensemble']:.2f}")
            L.append(
                f"Simple Hybrid (`{rnd.upper()}` fit on `cal_fit`): "
                f"`w_ensemble = {sh['w_ensemble']:.2f}`, `w_summer = {sh['w_summer']:.2f}` "
                f"(mean task AP on `cal_fit` = {_fmt(best_ap, 4)})."
            )
    L.append("")

    L.append("## 1. 3-Way Leaderboard (`R4` -> `R5-A` -> `R5-B`)")
    L.append("")
    L.append(
        "| Regime | Model | n | R4 EF@50 | R5-A EF@50 | R5-B EF@50 (Med) | "
        "R5-B EF@100 | R5-B AUPRC-Lift | R5-B macro FDP | R5-B pooled FDP |"
    )
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    idx = {(r["regime"], r["round"], r["model"]): r for r in res["leaderboard"]}
    for reg in [*HELD_OUT_REGIMES, "cal_2022"]:
        for m in MODELS:
            r4 = idx.get((reg, "r4", m))
            r5a = idx.get((reg, "r5a", m))
            r5b = idx.get((reg, "r5b", m))
            if r4 is None and r5a is None and r5b is None:
                continue
            n = (r5b or r5a or r4)["n_tasks"]

            def efs(r, k="ef50"):
                return "n/a" if r is None or r[f"{k}_mean"] is None else f"{r[f'{k}_mean']:.2f} ± {_fmt(r[f'{k}_sem'])}"

            r5b_ef50_med = (
                "n/a"
                if r5b is None or r5b["ef50_mean"] is None
                else f"{r5b['ef50_mean']:.2f} ± {_fmt(r5b['ef50_sem'])} ({_fmt(r5b['ef50_median'])})"
            )
            L.append(
                f"| {reg} | {m} | {n} | {efs(r4)} | {efs(r5a)} | {r5b_ef50_med} | "
                f"{efs(r5b, 'ef100')} | {efs(r5b, 'auprc_lift')} | "
                f"{_fmt(r5b and r5b['macro_fdp'], 3)} | {_fmt(r5b and r5b['pooled_fdp'], 3)} |"
            )
    L.append("")

    if "paired_r5b_vs_r5a" in res:
        _render_paired_table(
            L, "## 2A. Paired Comparison: `R5-B` (External Priors + Task-AP Ckpt) vs `R5-A` (EF@50)", "R5-A", "R5-B",
            _reported_rows(res, "paired_r5b_vs_r5a"),
        )
    if "paired_r5b_vs_r4" in res:
        _render_paired_table(
            L, "## 2B. Paired Comparison: `R5-B` vs `R4` (Net End-to-End Change, EF@50)", "R4", "R5-B",
            _reported_rows(res, "paired_r5b_vs_r4"),
        )
    if "paired_r5a_vs_r4" in res:
        _render_paired_table(
            L, "## 2C. Paired Comparison: `R5-A` vs `R4` (Calibration Split + Stability, EF@50)", "R4", "R5-A",
            _reported_rows(res, "paired_r5a_vs_r4"),
        )

    L.append("## 3. Paired Between-Model Comparisons in `R5-B` (EF@50)")
    L.append("")
    L.append("| Regime | A | B | n | A | B | Δ (B − A) | W/T/L (B) | p (nominal) | p (Holm) |")
    L.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in _reported_rows(res, "paired_between_models_r5b"):
        L.append(
            f"| {r['regime']} | {r['a']} | {r['b']} | {r['n_tasks']} | {_fmt(r['mean_a'])} ± {_fmt(r['sem_a'])} | "
            f"{_fmt(r['mean_b'])} ± {_fmt(r['sem_b'])} | {_fmt(r['mean_diff_b_minus_a'])} ± {_fmt(r['sem_diff'])} | "
            f"{r['wins_b']}/{r['ties']}/{r['losses_b']} | {_fmt_p(r['wilcoxon_p'])} | {_fmt_p(r['wilcoxon_p_holm'])} |"
        )
    L.append("")

    L.append("## 4. `ood_cell` Single-Hit (`n_pos == 1`) Sensitivity (EF@50)")
    L.append("")
    L.append("| Round | Model | n_all | n_pos==1 | All EF@50 (Med) | Excl. n_pos==1 EF@50 (Med) |")
    L.append("|---|---|---:|---:|---:|---:|")
    for r in res.get("ood_cell_outlier_sensitivity", []):
        if r["round"] in ("r5a", "r5b"):
            L.append(
                f"| {r['round']} | {r['model']} | {r['n_all']} | {r['n_single_pos_excluded']} | "
                f"{_fmt(r['ef50_all_mean'])} ± {_fmt(r['ef50_all_sem'])} ({_fmt(r['ef50_all_median'])}) | "
                f"{_fmt(r['ef50_ex_single_mean'])} ± {_fmt(r['ef50_ex_single_sem'])} ({_fmt(r['ef50_ex_single_median'])}) |"
            )
    L.append("")

    L.append("## 5. Ridge-vs-Neural EF@50 Gap by Stratum (`R5-B`)")
    L.append("")
    L.append(f"Unique (screen, direction) tasks across {', '.join(FULL_UNIVERSE_REGIMES)} (n = {res.get('gap_strata_task_count', 0)}).")
    L.append("")
    L.append("| Stratum | Level | Neural model | n | Ridge | Neural | Δ (neural − Ridge) | W/T/L | p (nominal) | p (Holm) |")
    L.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in _reported_rows(res, "ridge_vs_neural_gap_strata"):
        L.append(
            f"| {r['stratum']} | {r['level']} | {r['neural']} | {r['n_tasks']} | {_fmt(r['mean_a'])} | {_fmt(r['mean_b'])} | "
            f"{_fmt(r['mean_diff_b_minus_a'])} ± {_fmt(r['sem_diff'])} | {r['wins_b']}/{r['ties']}/{r['losses_b']} | "
            f"{_fmt_p(r['wilcoxon_p'])} | {_fmt_p(r['wilcoxon_p_holm'])} |"
        )
    L.append("")

    L.append("## 6. Conformal FDP, Power & Non-Hit Extreme Tail Comparison (α = 0.10)")
    L.append("")
    L.append("| Regime | Model | Round | n | macro FDP | pooled FDP | disc. | tasks (zero-prec) | macro power | pooled power |")
    L.append("|---|---|---|---:|---:|---:|---:|---|---:|---:|")
    for r in res["conformal_fdp_power"]:
        if r["round"] in tags:
            L.append(
                f"| {r['regime']} | {r['model']} | {r['round']} | {r['n_tasks']} | {_fmt(r['macro_fdp'], 3)} | "
                f"{_fmt(r['pooled_fdp'], 3)} | {r['total_discoveries']} | "
                f"{r['tasks_with_discoveries']} ({r['zero_precision_tasks']}) | "
                f"{_fmt(r['macro_power'], 3)} | {_fmt(r['pooled_power'], 4)} |"
            )
    L.append("")
    if res.get("nonhit_tail_diagnostics"):
        L.append("### Non-Hit Extreme Upper Tail Quantiles (`cal_conf` Null Bank vs Held-Out OOD)")
        L.append("")
        L.append("| Round | Model | Slice | n_nonhits | std | task_mean std | q99 | q99.9 | q99.99 |")
        L.append("|---|---|---|---:|---:|---:|---:|---:|---:|")
        for r in res["nonhit_tail_diagnostics"]:
            L.append(
                f"| {r['round']} | {r['model']} | {r['slice']} | {r['n_nonhits']:,} | {_fmt(r['score_std'], 3)} | "
                f"{_fmt(r['task_mean_std'], 3)} | {_fmt(r['q99'], 3)} | {_fmt(r['q999'], 3)} | {_fmt(r['q9999'], 3)} |"
            )
        L.append("")

    L.append("## 7. Set-Ranker Seed & Epoch Checkpointing (`R4` -> `R5-A` -> `R5-B`)")
    L.append("")
    labels = {
        "r4": "Round 4 (best checkpoint, pooled `cal_2022`, every 2 epochs)",
        "r5a": "Round 5-A (EMA, top-3 avg, pooled `cal_fit` AUPRC, which selects epoch 1)",
        "r5b": "Round 5-B (EMA, top-3 avg, within-task mean `cal_fit` AUPRC + external gene priors)",
    }
    for rnd in tags:
        sa = res["seed_auprc"].get(rnd, {})
        if not sa:
            continue
        L.append(f"**{labels.get(rnd, rnd)}** ({sa.get('epochs_per_seed') or 28} epochs per seed)")
        L.append("")
        L.append("| Run | Seed | best epoch | top-k epochs | best ckpt AUPRC | final model AUPRC | final pooled AUPRC |")
        L.append("|---|---:|---:|---|---:|---:|---:|")
        for key in ("ensemble_seeds", "ablation_seeds"):
            for r in sa.get(key, []):
                L.append(
                    f"| {key.split('_')[0]} | {r['seed']} | {r['best_epoch']} | {r.get('topk_epochs') or 'n/a'} | "
                    f"{_fmt(r['best_cal_auprc'], 5)} | {_fmt(r.get('final_avg_cal_fit_auprc'), 5)} | "
                    f"{_fmt(r.get('final_avg_cal_fit_pooled_auprc'), 5)} |"
                )
        L.append("")
        L.append(
            f"Spread (max − min): ModDrop {_fmt(sa.get('ensemble_seeds_spread'), 5)}, "
            f"No-ModDrop {_fmt(sa.get('ablation_seeds_spread'), 5)}."
        )
        L.append("")
    for n_ in res.get("notes", []):
        L.append(f"- {n_}")
    L.append("")
    return "\n".join(L)


def main(argv=None) -> dict[str, Any]:
    """Orchestrator / CLI entry point running Round 5 diagnostics."""
    return run_diagnostics()


if __name__ == "__main__":
    out = run_diagnostics()
    print(json.dumps({k: v for k, v in out.items() if k in ("rounds_evaluated", "seed_auprc", "simple_hybrid_by_round")}, indent=2, default=_f))
