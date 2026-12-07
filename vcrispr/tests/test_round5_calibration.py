"""Round 5-A tests: cal_fit / cal_conf split, conformal null provenance, EMA / top-k averaging antisymmetry."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch

from vcrispr import DATA_V2_DIR
from vcrispr.agents.falsification_swarm import StatisticalJudge, fit_simple_hybrid_weight
from vcrispr.benchmark.metrics import (
    CAL_FOLD_CONF,
    CAL_FOLD_FIT,
    assign_cal_folds,
    cal_fold_row_masks,
    compute_split_conformal_pvalues,
    conformal_pvalues_from_cal_conf,
    load_cal_fold_map,
)
from vcrispr.engine.tensor_store import _build_external_gene_tables
from vcrispr.models.set_ranker import (
    VirtualCRISPRSetRanker,
    _ema_decay_at,
    _ema_update,
    _mean_task_auprc,
    _warmup_cosine_lambda,
    average_state_dicts,
    predict_eval_universe,
)


# ----------------------------------------------------------------------------------------------
# 1. cal_fit / cal_conf split
# ----------------------------------------------------------------------------------------------
@pytest.mark.skipif(not (DATA_V2_DIR / "screens_meta.parquet").exists(), reason="screens_meta.parquet not present (git-ignored)")
def test_cal_folds_pmid_disjoint_and_cover_all_cal_2022_screens() -> None:
    sm = pl.read_parquet(DATA_V2_DIR / "screens_meta.parquet")
    cal = sm.filter(pl.col("split") == "cal_2022")
    assert cal.height > 0
    fmap = load_cal_fold_map()

    # Coverage: every cal_2022 screen has exactly one fold; no non-cal screen has one
    assert set(fmap.keys()) == set(int(s) for s in cal["screen_id"].to_list())
    assert set(fmap.values()) == {CAL_FOLD_FIT, CAL_FOLD_CONF}

    # PMID disjointness
    pm = dict(zip(cal["screen_id"].to_list(), cal["pmid"].to_list()))
    fit_pmids = {pm[s] for s, f in fmap.items() if f == CAL_FOLD_FIT}
    conf_pmids = {pm[s] for s, f in fmap.items() if f == CAL_FOLD_CONF}
    assert fit_pmids and conf_pmids
    assert not (fit_pmids & conf_pmids)

    # The stored column (if present) agrees with the deterministic recomputation
    assert assign_cal_folds(sm) == fmap
    if "cal_fold" in sm.columns:
        assert sm.filter(pl.col("split") != "cal_2022")["cal_fold"].null_count() == sm.filter(
            pl.col("split") != "cal_2022"
        ).height

    # Both folds contain evaluated tasks and are roughly balanced
    ev = cal.filter(pl.col("eval_regimes").list.len() > 0)
    n_fit = sum(len(d) for s, d in zip(ev["screen_id"], ev["eval_directions"]) if fmap[int(s)] == CAL_FOLD_FIT)
    n_conf = sum(len(d) for s, d in zip(ev["screen_id"], ev["eval_directions"]) if fmap[int(s)] == CAL_FOLD_CONF)
    assert n_fit > 0 and n_conf > 0
    assert abs(n_fit - n_conf) <= max(4, 0.15 * (n_fit + n_conf))


def test_cal_fold_assignment_deterministic_and_groups_pmids() -> None:
    rows = []
    sid = 1
    for p in range(12):
        for _ in range(1 + (p % 3)):
            rows.append(
                {
                    "screen_id": sid,
                    "pmid": f"P{p:03d}",
                    "split": "cal_2022",
                    "eval_regimes": ["cal_2022"],
                    "eval_directions": [1] if sid % 2 else [-1, 1],
                    "crispr_modality": "Activation" if p == 3 else "Knockout",
                }
            )
            sid += 1
    rows.append(
        {"screen_id": 999, "pmid": "TRAIN", "split": "train", "eval_regimes": [], "eval_directions": [1],
         "crispr_modality": "Knockout"}
    )
    df = pl.DataFrame(rows)
    a = assign_cal_folds(df)
    b = assign_cal_folds(df.sample(fraction=1.0, shuffle=True, seed=7))
    assert a == b
    assert 999 not in a
    by_pmid: dict[str, set[str]] = {}
    for r in rows[:-1]:
        by_pmid.setdefault(r["pmid"], set()).add(a[r["screen_id"]])
    assert all(len(v) == 1 for v in by_pmid.values())


def test_cal_fold_row_masks_raise_on_unassigned_rows() -> None:
    gt = pl.DataFrame({"screen_id": [1, 2, 3], "regime": ["cal_2022", "cal_2022", "ood_cell"]})
    fit, conf = cal_fold_row_masks(gt, fold_map={1: CAL_FOLD_FIT, 2: CAL_FOLD_CONF})
    assert fit.tolist() == [True, False, False]
    assert conf.tolist() == [False, True, False]
    with pytest.raises(ValueError):
        cal_fold_row_masks(gt, fold_map={1: CAL_FOLD_FIT})


# ----------------------------------------------------------------------------------------------
# 2. Conformal null rows come only from cal_conf
# ----------------------------------------------------------------------------------------------
def _synthetic_judge_table(seed: int = 0):
    rng = np.random.default_rng(seed)
    parts = []
    # screens 1-2 -> cal_fit, 3-4 -> cal_conf, 10 -> held-out
    for sid, reg in ((1, "cal_2022"), (2, "cal_2022"), (3, "cal_2022"), (4, "cal_2022"), (10, "ood_cell")):
        n = 400
        y = np.zeros(n, dtype=np.uint8)
        y[:20] = 1
        for d in (-1, 1):
            parts.append(
                pl.DataFrame(
                    {
                        "screen_id": np.full(n, sid, dtype=np.int32),
                        "direction": np.full(n, d, dtype=np.int8),
                        "entrez_id": np.arange(n, dtype=np.int32),
                        "regime": [reg] * n,
                        "is_hit": y if d == 1 else np.zeros(n, dtype=np.uint8),
                        "target_z": (rng.normal(size=n) * d).astype(np.float32),
                    }
                )
            )
    gt = pl.concat(parts)
    n_rows = gt.height
    hit = gt["is_hit"].to_numpy().astype(np.float64)
    X = np.column_stack([hit * 2.0 + rng.normal(size=n_rows), rng.normal(size=n_rows)])
    sids = gt["screen_id"].to_numpy()
    # make cal_conf rows clearly shifted so a leak into the null bank would change the p-values
    X[np.isin(sids, [3, 4]), 0] += 3.0
    fold_map = {1: CAL_FOLD_FIT, 2: CAL_FOLD_FIT, 3: CAL_FOLD_CONF, 4: CAL_FOLD_CONF}
    return gt, X, fold_map


def test_conformal_helper_uses_only_cal_conf_nonhits() -> None:
    scores = np.array([0.0, 1.0, 2.0, 3.0, 10.0, 11.0], dtype=np.float32)
    is_hit = np.array([0, 0, 1, 0, 0, 0])
    conf = np.array([False, True, True, True, False, False])
    p, n_null = conformal_pvalues_from_cal_conf(scores, is_hit, conf)
    assert n_null == 2  # rows 1 and 3 (row 2 is a hit)
    np.testing.assert_allclose(p, compute_split_conformal_pvalues(scores, scores[[1, 3]]))


def test_statistical_judge_fits_on_cal_fit_and_nulls_from_cal_conf() -> None:
    gt, X, fold_map = _synthetic_judge_table()
    fit_mask, conf_mask = cal_fold_row_masks(gt, fold_map=fold_map)
    n = gt.height
    judge = StatisticalJudge(fdr_alpha=0.10)
    out = judge.fit_on_cal_2022_and_predict(
        X, ["f0", "f1"], [True, True], np.zeros(n), np.full(n, -3.8), gt,
        cal_fit_mask=fit_mask, cal_conf_mask=conf_mask,
    )
    aligned = gt.select(["screen_id", "direction", "entrez_id", "is_hit"]).join(
        out, on=["screen_id", "direction", "entrez_id"], how="left"
    )
    s = aligned["score"].to_numpy()
    expected_null = s[conf_mask & (gt["is_hit"].to_numpy() == 0)]
    assert judge.last_cal_conf_null_rows == expected_null.size
    assert judge.last_cal_fit_rows == int(fit_mask.sum())
    np.testing.assert_allclose(aligned["conformal_pval"].to_numpy(), compute_split_conformal_pvalues(s, expected_null))

    # Null bank built from all cal_2022 rows would differ (sanity check that the test can detect a leak)
    all_cal_null = s[(fit_mask | conf_mask) & (gt["is_hit"].to_numpy() == 0)]
    assert not np.allclose(compute_split_conformal_pvalues(s, all_cal_null), aligned["conformal_pval"].to_numpy())

    # Nothing is fit on cal_conf: changing cal_conf features / labels leaves the fitted weights unchanged
    X2 = X.copy()
    X2[conf_mask] = np.random.default_rng(5).normal(size=(int(conf_mask.sum()), 2)) * 5.0
    gt2 = gt.with_columns(
        pl.when(pl.Series(conf_mask)).then(1 - pl.col("is_hit")).otherwise(pl.col("is_hit")).cast(pl.UInt8).alias("is_hit")
    )
    judge2 = StatisticalJudge(fdr_alpha=0.10)
    judge2.fit_on_cal_2022_and_predict(
        X2, ["f0", "f1"], [True, True], np.zeros(n), np.full(n, -3.8), gt2,
        cal_fit_mask=fit_mask, cal_conf_mask=conf_mask,
    )
    for k, v in judge.weights_summary.items():
        assert judge2.weights_summary[k] == pytest.approx(v, abs=1e-9), k


def test_simple_hybrid_weight_selected_on_cal_fit_only() -> None:
    rng = np.random.default_rng(1)
    n_task, n_g = 6, 300
    tc = np.repeat(np.arange(n_task), n_g)
    y = np.zeros(n_task * n_g, dtype=np.int64)
    y[np.arange(n_task) * n_g] = 1
    y[np.arange(n_task) * n_g + 1] = 1
    za = rng.normal(size=y.size) + 3.0 * y
    zb = rng.normal(size=y.size)
    fit = tc < 3
    # On cal_conf tasks invert the relationship; the chosen weight must not react to it
    za_conf = za.copy()
    za_conf[~fit] = rng.normal(size=int((~fit).sum())) - 3.0 * y[~fit]
    w1, _ = fit_simple_hybrid_weight(za, zb, y, tc, fit)
    w2, _ = fit_simple_hybrid_weight(za_conf, zb, y, tc, fit)
    assert w1 == w2
    assert w1 >= 0.5


# ----------------------------------------------------------------------------------------------
# 3. EMA / top-k averaging keeps exact antisymmetry
# ----------------------------------------------------------------------------------------------
def _tiny_store(n_genes: int = 40, n_slots: int = 3, seed: int = 0) -> SimpleNamespace:
    g = torch.Generator().manual_seed(seed)
    unit = lambda *s: torch.nn.functional.normalize(torch.randn(*s, generator=g), dim=-1)  # noqa: E731
    return SimpleNamespace(
        device=torch.device("cpu"),
        gene_emb_raw=unit(n_genes, 3072),
        gene_emb_sum=unit(n_genes, 3072),
        gene_coess_svd=torch.randn(n_genes, 64, generator=g),
        gene_prior_stats=torch.randn(n_genes, 20, generator=g),
        gene_is_sparse_text=torch.zeros(n_genes, dtype=torch.bool),
        screen_pheno_raw=unit(n_slots, 3072),
        screen_pheno_sum=unit(n_slots, 3072),
        screen_cell_raw=unit(n_slots, 3072),
        screen_cell_sum=unit(n_slots, 3072),
        modality_idx=torch.tensor([0, 1, 2][:n_slots], dtype=torch.long),
        modality_emb_sum=unit(4, 3072),
    )


def test_ema_and_topk_average_keep_exact_antisymmetry() -> None:
    store = _tiny_store()
    torch.manual_seed(0)
    model = VirtualCRISPRSetRanker(d_model=32, n_heads=4, n_inducing=8, n_blocks=1, mod_drop_p=0.4)
    ema = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _warmup_cosine_lambda(30, 0.05, 0.05))
    snapshots = []
    slots = torch.tensor([0, 1, 2])
    genes = torch.arange(24).unsqueeze(0).repeat(3, 1)
    for step in range(30):
        model.train()
        out = model.forward_from_store(store, slots, genes)
        loss = (out["signed_score"] ** 2).mean() - out["signed_score"][:, :4].mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        _ema_update(ema, model, _ema_decay_at(step, 0.999))
        if step % 10 == 9:
            snapshots.append({k: v.detach().clone() for k, v in ema.state_dict().items()})

    avg = average_state_dicts(snapshots)
    final = VirtualCRISPRSetRanker(d_model=32, n_heads=4, n_inducing=8, n_blocks=1, mod_drop_p=0.4)
    final.load_state_dict(avg)
    final.eval()

    # (a) eval-universe scoring: paired rows are exact negatives
    eval_slots = np.repeat(np.array([0, 1, 2], dtype=np.int32), 2 * 24)
    eval_dirs = np.tile(np.concatenate([np.ones(24), -np.ones(24)]).astype(np.int8), 3)
    eval_g = np.tile(np.concatenate([np.arange(24), np.arange(24)]).astype(np.int32), 3)
    scores, _ = predict_eval_universe(final, store, eval_slots, eval_dirs, eval_g)
    s = scores.reshape(3, 2, 24)
    assert np.array_equal(s[:, 0, :], -s[:, 1, :])
    assert float(np.abs(s).max()) > 0.0

    # (b) structural check: swapping the polarity embeddings negates the signed score exactly
    with torch.no_grad():
        o1 = final.forward_from_store(store, slots, genes)["signed_score"]
        swapped = copy.deepcopy(final)
        swapped.dir_pos_emb.copy_(final.dir_neg_emb)
        swapped.dir_neg_emb.copy_(final.dir_pos_emb)
        o2 = swapped.forward_from_store(store, slots, genes)["signed_score"]
    assert torch.allclose(o1, -o2, atol=1e-6)

    # (c) averaging is a true uniform mean
    k0 = next(k for k, v in avg.items() if torch.is_floating_point(v))
    manual = sum(sn[k0] for sn in snapshots) / len(snapshots)
    assert torch.allclose(avg[k0], manual, atol=1e-6)


def test_warmup_cosine_and_ema_decay_schedules() -> None:
    fn = _warmup_cosine_lambda(1000, warmup_frac=0.05, min_ratio=0.05)
    assert fn(0) == pytest.approx(1 / 50)
    assert fn(49) == pytest.approx(1.0)
    assert fn(999) == pytest.approx(0.05, abs=1e-3)
    assert all(fn(i) >= fn(i + 1) - 1e-12 for i in range(50, 999))
    assert _ema_decay_at(0) == pytest.approx(0.1)
    assert _ema_decay_at(100_000) == pytest.approx(0.999)


def test_external_gene_tables_train_only_scaling_and_zero_missingness(tmp_path) -> None:
    n = 12
    eids = np.arange(100, 100 + n, dtype=np.int32)
    tr_mask = np.array([True] * 6 + [False] * 6, dtype=bool)

    def _write_ext(dir_path, heldout_scale: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(7)
        dir_path.mkdir(parents=True, exist_ok=True)
        esm_emb = rng.normal(size=(8, 1280)).astype(np.float16)
        esm_emb[6:] = np.float16(heldout_scale)
        np.save(dir_path / "esm2_gene_emb.npy", esm_emb)
        pl.DataFrame({
            "row": pl.Series(list(range(8)), dtype=pl.UInt32),
            "entrez_id": pl.Series([100, 101, 102, 103, 106, 107, 108, 109], dtype=pl.Int32),
            "species_taxid": pl.Series([9606] * 8, dtype=pl.Int32),
        }).write_parquet(dir_path / "esm2_gene.parquet")

        dep_mean = [float(i) for i in range(6)] + [heldout_scale * 10.0] * 4 + [None, None]
        dep_svd = [rng.normal(size=32).astype(np.float32).tolist() for _ in range(10)] + [None, None]
        str_deg = [float(i) for i in range(6)] + [heldout_scale * 5.0] * 4 + [None, None]
        str_spec = [rng.normal(size=64).astype(np.float32).tolist() for _ in range(10)] + [None, None]
        pl.DataFrame({
            "entrez_id": pl.Series(eids.tolist(), dtype=pl.Int32),
            "species_taxid": pl.Series([9606] * n, dtype=pl.Int32),
            "depmap_mean": pl.Series(dep_mean, dtype=pl.Float32),
            "depmap_sd": pl.Series([1.0] * 10 + [None, None], dtype=pl.Float32),
            "depmap_frac_lt_m05": pl.Series([0.2] * 10 + [None, None], dtype=pl.Float32),
            "depmap_svd": dep_svd,
            "string_log_degree": pl.Series(str_deg, dtype=pl.Float32),
            "string_spec": str_spec,
            "has_depmap": [True] * 10 + [False, False],
            "has_string": [True] * 10 + [False, False],
            "has_esm": [True, True, True, True, False, False, True, True, True, True, False, False],
        }).write_parquet(dir_path / "gene_features_external.parquet")
        return _build_external_gene_tables(eids, tr_mask, ext_dir=dir_path)[:4]

    e1, d1, s1, a1 = _write_ext(tmp_path / "ext1", heldout_scale=1.0)
    e2, d2, s2, a2 = _write_ext(tmp_path / "ext2", heldout_scale=50.0)
    # Train-gene rows (0..5) must be bit-identical even when held-out-only genes shift wildly
    np.testing.assert_allclose(e1[:6], e2[:6], atol=1e-4)
    np.testing.assert_allclose(d1[:6], d2[:6], atol=1e-4)
    np.testing.assert_allclose(s1[:6], s2[:6], atol=1e-4)
    np.testing.assert_array_equal(a1, a2)
    # Missing genes remain strictly zero
    assert np.all(e1[4:6] == 0.0)
    assert np.all(e1[10:] == 0.0)
    assert np.all(d1[10:] == 0.0)
    assert np.all(s1[10:] == 0.0)
    assert np.all(np.isfinite(d1)) and np.all(np.isfinite(s1)) and np.all(np.isfinite(e1))


def test_set_ranker_with_external_tables_preserves_antisymmetry_and_missing_mask() -> None:
    store = _tiny_store(n_genes=20, n_slots=2, seed=3)
    g = torch.Generator().manual_seed(9)
    store.gene_ext_esm2 = torch.randn(20, 1280, generator=g)
    store.gene_ext_depmap = torch.randn(20, 35, generator=g)
    store.gene_ext_string = torch.randn(20, 65, generator=g)
    av = torch.ones(20, 3)
    av[15:, :] = 0.0
    store.gene_ext_avail = av
    # Put non-zero garbage in masked rows to verify gating ignores them cleanly
    store_dirty = copy.copy(store)
    store_dirty.gene_ext_esm2 = store.gene_ext_esm2.clone()
    store_dirty.gene_ext_depmap = store.gene_ext_depmap.clone()
    store_dirty.gene_ext_string = store.gene_ext_string.clone()
    store_dirty.gene_ext_esm2[15:] = 99.0
    store_dirty.gene_ext_depmap[15:] = 99.0
    store_dirty.gene_ext_string[15:] = 99.0

    torch.manual_seed(1)
    model = VirtualCRISPRSetRanker(d_model=32, n_heads=4, n_inducing=8, n_blocks=1, mod_drop_p=1.0)
    model.train()
    slots = torch.tensor([0, 1])
    genes = torch.arange(20).unsqueeze(0).repeat(2, 1)
    out_tr = model.forward_from_store(store, slots, genes)
    # Even when mod_drop_p=1.0 drops all text, external channels remain active
    assert torch.isfinite(out_tr["signed_score"]).all()
    assert float(out_tr["signed_score"].detach().abs().max()) > 0.0

    model.eval()
    eval_slots = np.repeat(np.array([0, 1], dtype=np.int32), 40)
    eval_dirs = np.tile(np.concatenate([np.ones(20), -np.ones(20)]).astype(np.int8), 2)
    eval_g = np.tile(np.concatenate([np.arange(20), np.arange(20)]).astype(np.int32), 2)
    s_clean, _ = predict_eval_universe(model, store, eval_slots, eval_dirs, eval_g)
    s_dirty, _ = predict_eval_universe(model, store_dirty, eval_slots, eval_dirs, eval_g)
    s_r = s_clean.reshape(2, 2, 20)
    assert np.array_equal(s_r[:, 0, :], -s_r[:, 1, :])
    # Verify missing rows (15..19, avail=0) give identical scores regardless of dirty unmasked storage values
    s_dirty_r = s_dirty.reshape(2, 2, 20)
    np.testing.assert_allclose(s_r[:, :, 15:], s_dirty_r[:, :, 15:], atol=1e-5)


def test_mean_task_auprc_invariant_to_per_screen_offset_drift() -> None:
    from sklearn.metrics import average_precision_score

    # Screen 0 has 1 positive in 200 genes; Screen 1 has 10 positives in 200 genes
    y0 = np.zeros(200, dtype=np.int64)
    y0[0] = 1
    y1 = np.zeros(200, dtype=np.int64)
    y1[:10] = 1
    s0 = np.linspace(1.0, 0.0, 200)
    s1 = np.linspace(1.0, 0.0, 200) + 10.0  # large additive offset on s1 would rank negatives over s0 positive
    y = np.concatenate([y0, y1])
    s = np.concatenate([s0, s1])
    slots = np.concatenate([np.zeros(200, dtype=np.int32), np.ones(200, dtype=np.int32)])
    dirs = np.ones(400, dtype=np.int8)
    assert _mean_task_auprc(s, y, slots, dirs) == pytest.approx(1.0)
    assert average_precision_score(y, s) < 0.99
