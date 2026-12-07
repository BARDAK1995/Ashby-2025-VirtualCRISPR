"""Ahlmann-Eltze et al. (Nature Methods 2025) Mandatory Perturbation Baseline Ladder.

Implements train-only (fit only on split in {'train', 'train_aux_species'}, YEAR <= 2021,
tuned on the cal_fit half of cal_2022, conformal null scores from the cal_conf half) baselines scored across all rows of ground_truth.parquet:
  1. b0_hit_prior        : Modality-stratified signed empirical hit-rate & effect prior
  2. b1_kronecker_ridge  : Exact cuBLAS GEMM Masked Kronecker Bilinear Ridge over whitened features
  3. b2_lgbm_multimodal  : LightGBM LambdaRank fusing 5-fold PMID-OOF Kronecker Ridge + Co-Ess SVD + cosines
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score
import torch

from vcrispr import DATA_V2_DIR
from vcrispr.benchmark.metrics import (
    cal_fold_row_masks,
    conformal_pvalues_from_cal_conf,
    evaluate_predictions,
)
from vcrispr.engine.tensor_store import (
    FLAG_HIT_YES,
    FLAG_NEG_HIT,
    FLAG_POS_HIT,
    UNMAPPED_GENE_SENTINEL,
    VRAMTensorStore,
    load_vram_tensor_store,
)
from vcrispr.schemas import validate_predictions_table


def _build_eval_universe(
    gt_df: pl.DataFrame,
    store: VRAMTensorStore,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Map ground_truth.parquet rows to contiguous (slot_idx, direction, gene_idx) arrays."""
    sids = gt_df["screen_id"].to_numpy()
    dirs = gt_df["direction"].to_numpy().astype(np.int8)
    eids = gt_df["entrez_id"].to_numpy()

    slot_map = store.screen_id_to_slot
    gene_map = store.entrez_to_gidx
    slots = np.array([slot_map[int(s)] for s in sids], dtype=np.int32)
    gidxs = np.array([gene_map[int(e)] for e in eids], dtype=np.int32)
    return sids, dirs, eids, slots, gidxs


def _calibrate_odd_scale_on_cal2022(
    raw_scores: np.ndarray,
    cal_mask: np.ndarray,
    cal_y: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Scale scores by k > 0 fit on the given calibration rows (cal_fit) so threshold 0.5 maximizes MCC while keeping s(+1) == -s(-1)."""
    cal_s = raw_scores[cal_mask]
    pos_vals = cal_s[cal_y == 1]
    if pos_vals.size == 0:
        return raw_scores.astype(np.float32), 1.0
    quants = np.quantile(pos_vals, [0.25, 0.40, 0.55, 0.70, 0.85])
    best_k = 1.0
    best_mcc = -2.0
    for qv in quants:
        if qv <= 1e-5:
            continue
        k_cand = 0.5 / float(qv)
        yp = (cal_s * k_cand >= 0.5).astype(np.int64)
        tp = float(np.sum((cal_y == 1) & (yp == 1)))
        fp = float(np.sum((cal_y == 0) & (yp == 1)))
        tn = float(np.sum((cal_y == 0) & (yp == 0)))
        fn = float(np.sum((cal_y == 1) & (yp == 0)))
        den = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
        mcc = ((tp * tn) - (fp * fn)) / math.sqrt(den) if den > 0 else 0.0
        if mcc > best_mcc:
            best_mcc = mcc
            best_k = k_cand
    return (raw_scores * best_k).astype(np.float32), float(best_k)


def _attach_cal_conformal_and_save(
    sids: np.ndarray,
    dirs: np.ndarray,
    eids: np.ndarray,
    raw_scores: np.ndarray,
    gt_df: pl.DataFrame,
    out_path: Path,
    cal_fit_mask: np.ndarray | None = None,
    cal_conf_mask: np.ndarray | None = None,
) -> pl.DataFrame:
    """Fit the odd scale on cal_fit, take split-conformal null scores from cal_conf, validate, and save."""
    if cal_fit_mask is None or cal_conf_mask is None:
        cal_fit_mask, cal_conf_mask = cal_fold_row_masks(gt_df)
    is_hit = gt_df["is_hit"].to_numpy()
    cal_y = is_hit[cal_fit_mask]
    scores_f32, _ = _calibrate_odd_scale_on_cal2022(raw_scores, cal_fit_mask, cal_y)

    pvals, _ = conformal_pvalues_from_cal_conf(scores_f32, is_hit, cal_conf_mask)

    pred_df = pl.DataFrame(
        {
            "screen_id": pl.Series("screen_id", sids, dtype=pl.Int32),
            "direction": pl.Series("direction", dirs, dtype=pl.Int8),
            "entrez_id": pl.Series("entrez_id", eids, dtype=pl.Int32),
            "score": pl.Series("score", scores_f32, dtype=pl.Float32),
            "conformal_pval": pl.Series("conformal_pval", pvals, dtype=pl.Float32),
        }
    )
    validate_predictions_table(pred_df)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pred_df.write_parquet(out_path, compression="zstd")
    return pred_df


def _compute_b0_signed_prior(store: VRAMTensorStore) -> np.ndarray:
    """Compute (4, 46846) modality-specific signed empirical score strictly from train <= 2021 stats."""
    pri = store.gene_prior_stats.detach().cpu().numpy().astype(np.float32)
    g_log_diff = pri[:, 2] - pri[:, 3]
    o_log_diff = pri[:, 4] - pri[:, 5]
    ko_signed = 0.45 * pri[:, 8] + 0.45 * pri[:, 12] + 0.50 * g_log_diff + 0.50 * o_log_diff
    act_gate = 1.0 / (1.0 + np.exp(-(1.2 * pri[:, 11] + 2.0 * pri[:, 13] - 0.5)))

    b0_by_mod = np.zeros((4, pri.shape[0]), dtype=np.float32)
    b0_by_mod[0] = ko_signed * (0.4 + 0.6 * act_gate)
    b0_by_mod[1] = (0.65 * pri[:, 14] - 0.25 * pri[:, 12] + 0.35 * o_log_diff) * (
        0.4 + 0.6 * act_gate
    )
    b0_by_mod[2] = (0.55 * pri[:, 15] + 0.45 * ko_signed) * (0.4 + 0.6 * act_gate)
    b0_by_mod[3] = 0.80 * b0_by_mod[0] + 0.20 * b0_by_mod[2]
    return b0_by_mod


def _extract_compact_subspaces(
    store: VRAMTensorStore,
    d_gene_text: int = 320,
    d_ctx_text: int = 192,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit randomized GPU PCA subspaces strictly on train entities for Kronecker Bilinear Ridge."""
    dev = store.device
    sm_splits = np.array(store.splits)
    train_screen_mask = np.isin(sm_splits, ["train", "train_aux_species"])

    # Fit gene PCA strictly on genes observed in train screens
    ptr_cpu = store.screen_ptr.detach().cpu().numpy()
    obs_g_cpu = store.obs_gene_idx.detach().cpu().numpy()
    tr_gene_obs = np.zeros(46846, dtype=bool)
    for sl_i, is_tr in enumerate(train_screen_mask):
        if is_tr:
            g_s = obs_g_cpu[ptr_cpu[sl_i] : ptr_cpu[sl_i + 1]]
            tr_gene_obs[g_s[g_s < UNMAPPED_GENE_SENTINEL]] = True
    tr_gene_t = torch.from_numpy(tr_gene_obs).to(dev)

    g_cat = torch.cat([store.gene_emb_raw.float(), store.gene_emb_sum.float()], dim=1)
    g_mean = g_cat[tr_gene_t].mean(dim=0, keepdim=True)
    g_centered = g_cat - g_mean
    torch.manual_seed(42)
    _, _, v_g = torch.pca_lowrank(g_centered[tr_gene_t], q=d_gene_text, center=False, niter=4)
    g_pca = g_centered @ v_g
    g_pca = g_pca / g_pca.norm(dim=1, keepdim=True).clamp_min(1e-6)

    g_svd = store.gene_coess_svd.float()
    g_pri = store.gene_prior_stats[:, :19].float()
    g_pri = (g_pri - g_pri[tr_gene_t].mean(dim=0, keepdim=True)) / g_pri[tr_gene_t].std(
        dim=0, keepdim=True
    ).clamp_min(1e-4)

    gene_blocks = [g_pca, 0.85 * g_svd, 0.25 * g_pri]
    if getattr(store, "gene_ext_esm2", None) is not None and getattr(store, "gene_ext_avail", None) is not None:
        ext_av = store.gene_ext_avail.float()
        g_esm = store.gene_ext_esm2.float()
        fit_esm = tr_gene_t & (ext_av[:, 2] > 0.5)
        if int(fit_esm.sum().item()) > 132:
            esm_mu = g_esm[fit_esm].mean(dim=0, keepdim=True)
            esm_c = g_esm - esm_mu
            torch.manual_seed(42)
            _, _, v_e = torch.pca_lowrank(esm_c[fit_esm], q=128, center=False, niter=4)
            esm_pca = esm_c @ v_e
            esm_pca = esm_pca / esm_pca.norm(dim=1, keepdim=True).clamp_min(1e-6)
            esm_pca = esm_pca * (ext_av[:, 2:3] > 0.5).float()
            gene_blocks.append(0.90 * esm_pca)
        if getattr(store, "gene_ext_depmap", None) is not None:
            gene_blocks.append(0.55 * store.gene_ext_depmap.float())
        if getattr(store, "gene_ext_string", None) is not None:
            gene_blocks.append(0.55 * store.gene_ext_string.float())
        av_std = (ext_av - ext_av[tr_gene_t].mean(dim=0, keepdim=True)) / ext_av[tr_gene_t].std(
            dim=0, keepdim=True
        ).clamp_min(1e-4)
        gene_blocks.append(0.15 * av_std)

    H_gene = torch.cat(gene_blocks, dim=1).contiguous()
    del g_cat, g_centered

    mod_idx = store.modality_idx
    mod_onehot = torch.nn.functional.one_hot(mod_idx, num_classes=4).float()
    c_cat = torch.cat(
        [
            store.screen_pheno_raw.float(),
            store.screen_pheno_sum.float(),
            0.7 * store.screen_cell_raw.float(),
            0.7 * store.screen_cell_sum.float(),
            0.5 * store.modality_emb_sum[mod_idx].float(),
        ],
        dim=1,
    )
    train_c_t = torch.from_numpy(train_screen_mask).to(dev)
    c_mean = c_cat[train_c_t].mean(dim=0, keepdim=True)
    c_centered = c_cat - c_mean
    q_eff = min(d_ctx_text, int(train_screen_mask.sum()) - 4)
    torch.manual_seed(42)
    _, _, v_c = torch.pca_lowrank(c_centered[train_c_t], q=q_eff, center=False, niter=4)
    c_pca = c_centered @ v_c
    c_pca = c_pca / c_pca.norm(dim=1, keepdim=True).clamp_min(1e-6)

    bias_col = torch.ones((c_pca.shape[0], 1), device=dev, dtype=torch.float32) * 0.5
    C_screen = torch.cat([c_pca, 0.6 * mod_onehot, bias_col], dim=1).contiguous()
    return H_gene, C_screen


def _prepare_species_dense_blocks(
    store: VRAMTensorStore,
    slot_list: list[int],
) -> dict[str, Any]:
    """Pack full-genome training screens into 2 contiguous GPU blocks (Human 0..20593 & Mouse 20594..46845) for 1-ms GEMM CG."""
    dev = store.device
    hs_max = int(np.sum(store.gene_species_taxid == 9606))
    n_tot = int(store.gene_species_taxid.size)

    ptr_cpu = store.screen_ptr.detach().cpu().numpy()
    obs_g_cpu = store.obs_gene_idx.detach().cpu().numpy()
    obs_z_cpu = store.obs_z_signed.detach().cpu().numpy().astype(np.float32)
    obs_fl_cpu = store.obs_flags.detach().cpu().numpy()

    hs_slots: list[int] = []
    mm_slots: list[int] = []
    for sl in slot_list:
        s0, s1 = int(ptr_cpu[sl]), int(ptr_cpu[sl + 1])
        if s1 - s0 < 200:
            continue
        if int(store.species_taxids[sl]) == 10090:
            mm_slots.append(sl)
        else:
            hs_slots.append(sl)

    def build_block(slots_sub: list[int], g_offset: int, g_len: int) -> dict[str, torch.Tensor]:
        n_s = len(slots_sub)
        z_mat = np.zeros((g_len, n_s), dtype=np.float32)
        a_mat = np.zeros((g_len, n_s), dtype=np.float32)
        w_mat = np.zeros((g_len, n_s), dtype=np.float32)
        for col_i, sl in enumerate(slots_sub):
            s0, s1 = int(ptr_cpu[sl]), int(ptr_cpu[sl + 1])
            gv = obs_g_cpu[s0:s1].astype(np.int32) - g_offset
            valid = (gv >= 0) & (gv < g_len)
            gv = gv[valid]
            zv = obs_z_cpu[s0:s1][valid]
            hit_v = ((obs_fl_cpu[s0:s1][valid] & FLAG_HIT_YES) != 0).astype(np.float32)
            z_mat[gv, col_i] = zv
            a_mat[gv, col_i] = np.abs(zv) * (0.35 + 0.65 * hit_v)
            w_mat[gv, col_i] = 1.0 + 1.5 * hit_v
        return {
            "slots_t": torch.tensor(slots_sub, device=dev, dtype=torch.long),
            "Z": torch.from_numpy(z_mat).to(dev),
            "A": torch.from_numpy(a_mat).to(dev),
            "W": torch.from_numpy(w_mat).to(dev),
        }

    return {
        "hs_max": hs_max,
        "n_tot": n_tot,
        "hs": build_block(hs_slots, 0, hs_max),
        "mm": build_block(mm_slots, hs_max, n_tot - hs_max),
    }


def _solve_gemm_kronecker_cg(
    H_gene: torch.Tensor,
    C_screen: torch.Tensor,
    blocks: dict[str, Any],
    target_key: str,
    l2_reg: float = 2200.0,
    max_iter: int = 40,
) -> torch.Tensor:
    """Zero-loop cuBLAS GEMM Conjugate Gradient solver for exact Weighted Bilinear Ridge (<50 ms/solve)."""
    hs_max = blocks["hs_max"]
    H_hs = H_gene[:hs_max]
    H_mm = H_gene[hs_max:]

    b_hs = blocks["hs"]
    b_mm = blocks["mm"]
    C_hs = C_screen[b_hs["slots_t"]]  # (S_hs, d_c)
    C_mm = C_screen[b_mm["slots_t"]]  # (S_mm, d_c)

    B = torch.zeros((H_gene.shape[1], C_screen.shape[1]), device=H_gene.device, dtype=torch.float32)
    if C_hs.shape[0] > 0:
        B.add_((H_hs.T @ (b_hs["W"] * b_hs[target_key])) @ C_hs)
    if C_mm.shape[0] > 0:
        B.add_((H_mm.T @ (b_mm["W"] * b_mm[target_key])) @ C_mm)

    def apply_hessian(V: torch.Tensor) -> torch.Tensor:
        out = l2_reg * V
        if C_hs.shape[0] > 0:
            P_hs = (H_hs @ V) @ C_hs.T  # (G_hs, S_hs)
            out.add_((H_hs.T @ (b_hs["W"] * P_hs)) @ C_hs)
        if C_mm.shape[0] > 0:
            P_mm = (H_mm @ V) @ C_mm.T  # (G_mm, S_mm)
            out.add_((H_mm.T @ (b_mm["W"] * P_mm)) @ C_mm)
        return out

    W = torch.zeros_like(B)
    R = B.clone()
    P = R.clone()
    rs_old = float(torch.sum(R * R).item())
    if rs_old < 1e-12:
        return W

    for _ in range(max_iter):
        AP = apply_hessian(P)
        p_ap = float(torch.sum(P * AP).item())
        if p_ap <= 1e-12:
            break
        alpha = rs_old / p_ap
        W.add_(P, alpha=alpha)
        R.sub_(AP, alpha=alpha)
        rs_new = float(torch.sum(R * R).item())
        if rs_new < 1e-8:
            break
        P = R + (rs_new / rs_old) * P
        rs_old = rs_new
    return W


def run_all_baselines(
    store: VRAMTensorStore | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Fit B0, B1 (Kronecker Ridge), and B2 (Multimodal LightGBM) on train <= 2021 and score all OOD benchmarks."""
    if store is None:
        store = load_vram_tensor_store()
    preds_dir = out_dir or (DATA_V2_DIR / "predictions_models")
    preds_dir.mkdir(parents=True, exist_ok=True)

    gt_df = pl.read_parquet(DATA_V2_DIR / "ground_truth.parquet")
    sids, dirs, eids, eval_slots, eval_gidxs = _build_eval_universe(gt_df, store)
    dirs_f32 = dirs.astype(np.float32)
    telemetry: dict[str, Any] = {}
    # cal_fit: all tuning decisions; cal_conf: conformal null scores only
    cal_fit_mask, cal_conf_mask = cal_fold_row_masks(gt_df)
    telemetry["cal_fit_rows"] = int(cal_fit_mask.sum())
    telemetry["cal_conf_rows"] = int(cal_conf_mask.sum())

    # ------------------------------------------------------------------
    # Baseline B0: Modality-Stratified Signed Empirical Hit Prior
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    b0_table = _compute_b0_signed_prior(store)
    eval_mods = store.modality_idx.detach().cpu().numpy()[eval_slots]
    b0_raw = dirs_f32 * b0_table[eval_mods, eval_gidxs]
    b0_df = _attach_cal_conformal_and_save(
        sids, dirs, eids, b0_raw, gt_df, preds_dir / "b0_hit_prior.parquet", cal_fit_mask, cal_conf_mask
    )
    telemetry["b0_fit_infer_sec"] = round(time.perf_counter() - t0, 3)

    # ------------------------------------------------------------------
    # Baseline B1: Exact cuBLAS GEMM Kronecker Bilinear Ridge (Ahlmann-Eltze 2025)
    # ------------------------------------------------------------------
    t1 = time.perf_counter()
    H_gene, C_screen = _extract_compact_subspaces(store)
    ptr_cpu = store.screen_ptr.detach().cpu().numpy()

    sm_ordered = pl.read_parquet(DATA_V2_DIR / "tensor_store" / "screens_ordered.parquet")
    train_fg_df = sm_ordered.with_row_index("slot_idx").filter(
        pl.col("split").is_in(["train", "train_aux_species"]) & pl.col("full_size_available")
    )
    all_train_slots = [int(x) for x in train_fg_df["slot_idx"].to_list()]
    all_train_pmids = [str(x) for x in train_fg_df["pmid"].to_list()]

    full_blocks = _prepare_species_dense_blocks(store, all_train_slots)
    W_z_full = _solve_gemm_kronecker_cg(H_gene, C_screen, full_blocks, "Z", l2_reg=2200.0, max_iter=40)
    W_act_full = _solve_gemm_kronecker_cg(H_gene, C_screen, full_blocks, "A", l2_reg=3000.0, max_iter=30)
    del full_blocks

    U_z_all = (W_z_full @ C_screen.T).T.detach().cpu().numpy()
    U_act_all = (W_act_full @ C_screen.T).T.detach().cpu().numpy()
    H_gene_np = H_gene.detach().cpu().numpy()

    b1_z_eval = np.empty(eval_slots.shape[0], dtype=np.float32)
    b1_act_eval = np.empty(eval_slots.shape[0], dtype=np.float32)
    uniq_eval_slots, inv_slot = np.unique(eval_slots, return_inverse=True)
    for ui, sl in enumerate(uniq_eval_slots):
        mask = inv_slot == ui
        H_sub = H_gene_np[eval_gidxs[mask]]
        b1_z_eval[mask] = H_sub @ U_z_all[sl]
        b1_act_eval[mask] = H_sub @ U_act_all[sl]

    cal_mask = cal_fit_mask  # Ridge beta is selected on cal_fit only
    cal_y = gt_df["is_hit"].to_numpy()[cal_mask]
    best_beta = 0.5
    best_ap = -1.0
    for beta_cand in (0.0, 0.25, 0.5, 1.0, 1.5):
        cand_s = dirs_f32[cal_mask] * b1_z_eval[cal_mask] * (
            1.0 + beta_cand * np.maximum(0.0, b1_act_eval[cal_mask])
        )
        ap = float(average_precision_score(cal_y, cand_s))
        if ap > best_ap:
            best_ap = ap
            best_beta = beta_cand

    b1_raw = dirs_f32 * b1_z_eval * (1.0 + best_beta * np.maximum(0.0, b1_act_eval))
    b1_df = _attach_cal_conformal_and_save(
        sids, dirs, eids, b1_raw, gt_df, preds_dir / "b1_kronecker_ridge.parquet", cal_fit_mask, cal_conf_mask
    )
    telemetry["b1_fit_infer_sec"] = round(time.perf_counter() - t1, 3)
    telemetry["b1_cal_beta"] = best_beta

    # ------------------------------------------------------------------
    # Baseline B2: Multimodal LightGBM LambdaRank with 5-Fold PMID-Disjoint OOF Ridge
    # ------------------------------------------------------------------
    t2 = time.perf_counter()
    uniq_pmids = sorted(set(all_train_pmids))
    pmid_to_fold = {p: (i % 5) for i, p in enumerate(uniq_pmids)}
    U_z_oof = U_z_all.copy()
    U_act_oof = U_act_all.copy()

    for fold_k in range(5):
        tr_slots = [sl for sl, pm in zip(all_train_slots, all_train_pmids) if pmid_to_fold[pm] != fold_k]
        val_slots = [sl for sl, pm in zip(all_train_slots, all_train_pmids) if pmid_to_fold[pm] == fold_k]
        f_blocks = _prepare_species_dense_blocks(store, tr_slots)
        W_z_f = _solve_gemm_kronecker_cg(H_gene, C_screen, f_blocks, "Z", l2_reg=2200.0, max_iter=32)
        W_act_f = _solve_gemm_kronecker_cg(H_gene, C_screen, f_blocks, "A", l2_reg=3000.0, max_iter=24)
        del f_blocks
        val_t = torch.tensor(val_slots, device=store.device, dtype=torch.long)
        U_z_oof[val_slots] = (W_z_f @ C_screen[val_t].T).T.detach().cpu().numpy()
        U_act_oof[val_slots] = (W_act_f @ C_screen[val_t].T).T.detach().cpu().numpy()

    g_raw_f = store.gene_emb_raw
    g_sum_f = store.gene_emb_sum
    s_p_raw_f = store.screen_pheno_raw
    s_p_sum_f = store.screen_pheno_sum
    s_c_sum_f = store.screen_cell_sum
    m_sum_f = store.modality_emb_sum
    pri_np = store.gene_prior_stats.detach().cpu().numpy().astype(np.float32)
    n_tot_genes = int(store.gene_entrez_ids.size)
    ext_dep_sc = (
        store.gene_ext_depmap[:, :3].detach().cpu().numpy().astype(np.float32)
        if getattr(store, "gene_ext_depmap", None) is not None
        else np.zeros((n_tot_genes, 3), dtype=np.float32)
    )
    ext_str_deg = (
        store.gene_ext_string[:, 0:1].detach().cpu().numpy().astype(np.float32)
        if getattr(store, "gene_ext_string", None) is not None
        else np.zeros((n_tot_genes, 1), dtype=np.float32)
    )
    ext_av_np = (
        store.gene_ext_avail.detach().cpu().numpy().astype(np.float32)
        if getattr(store, "gene_ext_avail", None) is not None
        else np.zeros((n_tot_genes, 3), dtype=np.float32)
    )

    def build_pair_features(
        slot_idx: int,
        g_indices: np.ndarray,
        dir_sign: float,
        use_oof: bool,
    ) -> np.ndarray:
        g_t = torch.from_numpy(g_indices).to(store.device, dtype=torch.long)
        with torch.no_grad():
            gr = g_raw_f[g_t]
            gs = g_sum_f[g_t]
            cos_pr = (gr @ s_p_raw_f[slot_idx]).float().cpu().numpy()
            cos_ps = (gs @ s_p_sum_f[slot_idx]).float().cpu().numpy()
            cos_cs = (gs @ s_c_sum_f[slot_idx]).float().cpu().numpy()
            mi = int(store.modality_idx[slot_idx].item())
            cos_ms = (gs @ m_sum_f[mi]).float().cpu().numpy()

        H_sub = H_gene_np[g_indices]
        uz = U_z_oof[slot_idx] if use_oof else U_z_all[slot_idx]
        ua = U_act_oof[slot_idx] if use_oof else U_act_all[slot_idx]
        z_kr = H_sub @ uz
        a_kr = H_sub @ ua

        b0_v = b0_table[mi, g_indices]
        p_sub = pri_np[g_indices]
        dep_sub = ext_dep_sc[g_indices]
        str_sub = ext_str_deg[g_indices]
        av_sub = ext_av_np[g_indices]

        return np.column_stack(
            [
                dir_sign * z_kr,
                a_kr,
                dir_sign * z_kr * np.maximum(0.0, a_kr),
                dir_sign * b0_v,
                np.abs(b0_v),
                cos_pr,
                cos_ps,
                cos_cs,
                cos_ms,
                dir_sign * cos_ps,
                dir_sign * p_sub[:, 8],
                dir_sign * p_sub[:, 12],
                dir_sign * p_sub[:, 14],
                dir_sign * p_sub[:, 15],
                p_sub[:, 11],
                p_sub[:, 13],
                p_sub[:, 17],
                np.full(g_indices.shape[0], float(mi), dtype=np.float32),
                dep_sub[:, 0],
                dep_sub[:, 1],
                dep_sub[:, 2],
                str_sub[:, 0],
                av_sub[:, 0],
                av_sub[:, 1],
                av_sub[:, 2],
            ]
        ).astype(np.float32)

    rng = np.random.default_rng(42)
    X_tr_list: list[np.ndarray] = []
    y_tr_list: list[np.ndarray] = []
    grp_tr: list[int] = []

    obs_g_cpu = store.obs_gene_idx.detach().cpu().numpy()
    obs_fl_cpu = store.obs_flags.detach().cpu().numpy()
    obs_z_cpu = store.obs_z_signed.detach().cpu().numpy().astype(np.float32)

    fg_tasks = store.train_tasks_df.filter(~pl.col("is_pu_screen")).to_dicts()
    for t_rec in fg_tasks:
        sl = int(t_rec["slot_idx"])
        d_int = int(t_rec["direction"])
        s0, s1 = int(ptr_cpu[sl]), int(ptr_cpu[sl + 1])
        g_sl = obs_g_cpu[s0:s1]
        fl_sl = obs_fl_cpu[s0:s1]
        z_sl = obs_z_cpu[s0:s1]
        valid = g_sl < UNMAPPED_GENE_SENTINEL
        gv, flv, zv = g_sl[valid], fl_sl[valid], z_sl[valid]
        _, uniq_idx = np.unique(gv, return_index=True)
        gv, flv, zv = gv[uniq_idx], flv[uniq_idx], zv[uniq_idx]

        hit_bit = FLAG_POS_HIT if d_int == 1 else FLAG_NEG_HIT
        opp_bit = FLAG_NEG_HIT if d_int == 1 else FLAG_POS_HIT
        pos_m = (flv & hit_bit) != 0
        opp_m = (flv & opp_bit) != 0
        neg_m = (~pos_m) & (~opp_m)

        pos_idx = np.nonzero(pos_m)[0]
        if pos_idx.size == 0:
            continue
        if pos_idx.size > 120:
            pos_idx = rng.choice(pos_idx, size=120, replace=False)

        opp_idx = np.nonzero(opp_m)[0]
        if opp_idx.size > 80:
            opp_idx = rng.choice(opp_idx, size=80, replace=False)

        neg_idx = np.nonzero(neg_m)[0]
        n_neg_keep = min(neg_idx.size, 280)
        if n_neg_keep > 0:
            neg_idx = rng.choice(neg_idx, size=n_neg_keep, replace=False)

        sel = np.concatenate([pos_idx, opp_idx, neg_idx])
        if sel.size < 10:
            continue

        X_sub = build_pair_features(sl, gv[sel], float(d_int), use_oof=True)
        rel = np.zeros(sel.size, dtype=np.int32)
        n_p = pos_idx.size
        z_pos = d_int * zv[pos_idx]
        rel[:n_p] = np.where(z_pos >= 2.8, 3, np.where(z_pos >= 1.8, 2, 1))
        X_tr_list.append(X_sub)
        y_tr_list.append(rel)
        grp_tr.append(int(sel.size))

    X_tr = np.vstack(X_tr_list)
    y_tr = np.concatenate(y_tr_list)

    X_val_list: list[np.ndarray] = []
    y_val_list: list[np.ndarray] = []
    grp_val: list[int] = []
    cal_fit_sids = set(int(s) for s in np.unique(sids[cal_fit_mask]).tolist())
    cal_gt = gt_df.filter((pl.col("regime") == "cal_2022") & pl.col("screen_id").is_in(sorted(cal_fit_sids)))
    for (sid_v, d_v), c_grp in cal_gt.group_by(["screen_id", "direction"], maintain_order=True):
        sl_v = store.screen_id_to_slot[int(sid_v)]
        g_v = np.array([store.entrez_to_gidx[int(e)] for e in c_grp["entrez_id"].to_list()], dtype=np.int32)
        hits_v = c_grp["is_hit"].to_numpy()
        tz_v = c_grp["target_z"].to_numpy()
        pos_i = np.nonzero(hits_v == 1)[0]
        neg_i = np.nonzero(hits_v == 0)[0]
        if pos_i.size == 0:
            continue
        if pos_i.size > 500:
            pos_i = rng.choice(pos_i, size=500, replace=False)
        if neg_i.size > 3000:
            neg_i = rng.choice(neg_i, size=3000, replace=False)
        keep = np.concatenate([pos_i, neg_i])
        g_v, hits_v, tz_v = g_v[keep], hits_v[keep], tz_v[keep]

        X_v = build_pair_features(sl_v, g_v, float(d_v), use_oof=False)
        rel_v = np.where(hits_v == 1, np.where(tz_v >= 2.5, 3, 2), 0).astype(np.int32)
        X_val_list.append(X_v)
        y_val_list.append(rel_v)
        grp_val.append(int(g_v.size))

    X_val = np.vstack(X_val_list)
    y_val = np.concatenate(y_val_list)

    dtrain = lgb.Dataset(X_tr, label=y_tr, group=grp_tr)
    dval = lgb.Dataset(X_val, label=y_val, group=grp_val, reference=dtrain)
    booster = lgb.train(
        {
            "objective": "lambdarank",
            "metric": "ndcg",
            "eval_at": [50, 100, 200],
            "learning_rate": 0.03,
            "num_leaves": 31,
            "min_child_samples": 120,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.75,
            "reg_alpha": 2.0,
            "reg_lambda": 10.0,
            "n_jobs": 16,
            "seed": 42,
            "verbose": -1,
        },
        dtrain,
        num_boost_round=200,
        valid_sets=[dval],
        callbacks=[],
    )

    b2_gbdt = np.empty(eval_slots.shape[0], dtype=np.float32)
    for ui, sl in enumerate(uniq_eval_slots):
        mask_sl = inv_slot == ui
        g_all_sl = eval_gidxs[mask_sl]
        uniq_g, inv_g = np.unique(g_all_sl, return_inverse=True)
        X_plus = build_pair_features(int(sl), uniq_g, +1.0, use_oof=False)
        X_minus = build_pair_features(int(sl), uniq_g, -1.0, use_oof=False)
        anti_plus = 0.5 * (booster.predict(X_plus) - booster.predict(X_minus))
        b2_gbdt[mask_sl] = dirs_f32[mask_sl] * anti_plus[inv_g]

    # Calibrate convex combination of standardized GBDT ranker + Kronecker Ridge on cal_fit only
    gbdt_std = float(np.std(b2_gbdt[cal_mask])) or 1.0
    b1_std = float(np.std(b1_raw[cal_mask])) or 1.0
    g_norm = b2_gbdt / gbdt_std
    r_norm = b1_raw / b1_std
    best_w_gbdt = 0.5
    best_b2_ap = -1.0
    for w_cand in (0.25, 0.40, 0.55, 0.70, 0.85, 1.0):
        cand = w_cand * g_norm[cal_mask] + (1.0 - w_cand) * r_norm[cal_mask]
        ap = float(average_precision_score(cal_y, cand))
        if ap > best_b2_ap:
            best_b2_ap = ap
            best_w_gbdt = w_cand
    b2_raw = best_w_gbdt * g_norm + (1.0 - best_w_gbdt) * r_norm

    b2_df = _attach_cal_conformal_and_save(
        sids, dirs, eids, b2_raw, gt_df, preds_dir / "b2_lgbm_multimodal.parquet", cal_fit_mask, cal_conf_mask
    )
    telemetry["b2_fit_infer_sec"] = round(time.perf_counter() - t2, 3)
    telemetry["b2_best_iteration"] = int(booster.current_iteration())
    telemetry["b2_gbdt_blend_weight"] = best_w_gbdt

    summaries: dict[str, Any] = {}
    for name, df_p in (
        ("b0_hit_prior", b0_df),
        ("b1_kronecker_ridge", b1_df),
        ("b2_lgbm_multimodal", b2_df),
    ):
        _, reg_sum = evaluate_predictions(df_p, gt_df)
        summaries[name] = reg_sum.to_dicts()

    telemetry["regime_summaries"] = summaries
    (preds_dir / "baselines_telemetry.json").write_text(
        json.dumps(telemetry, indent=2), encoding="utf-8"
    )
    return telemetry


if __name__ == "__main__":
    res = run_all_baselines()
    print("Completed baselines in:", {k: v for k, v in res.items() if k != "regime_summaries"})
    for model_name, rows in res["regime_summaries"].items():
        print(f"\n=== {model_name} ===")
        for r in rows:
            print(
                f"  {r['regime']:20s} | EF@100={r['ef_at_100']:.2f}x | AUPRC={r['auprc']:.4f} "
                f"| AUROC={r['auroc']:.4f} | Q4@200={r['recall_q4_at_200']:.3f} "
                f"| FBI={r['fbi']:.2f} | CSFC={r['csfc']:.3f} | ATR={r['atr']:.3f}"
            )
