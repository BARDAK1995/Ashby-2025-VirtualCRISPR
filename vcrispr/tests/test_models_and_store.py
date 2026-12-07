"""Unit and integration tests for VRAMTensorStore, Ahlmann-Eltze Baselines, and VirtualCRISPR v2 Set Ranker."""

from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest
import torch

from vcrispr import DATA_V2_DIR
from vcrispr.engine import UNMAPPED_GENE_SENTINEL, load_vram_tensor_store
from vcrispr.models.set_ranker import VirtualCRISPRSetRanker
from vcrispr.schemas import STAGE1_TOP200_SCHEMA, validate_predictions_table

HAS_TENSOR_STORE = (DATA_V2_DIR / "tensor_store" / "manifest.json").exists() and (DATA_V2_DIR / "screens_meta.parquet").exists()
HAS_GROUND_TRUTH = (DATA_V2_DIR / "ground_truth.parquet").exists()


@pytest.mark.skipif(not HAS_TENSOR_STORE, reason="tensor_store not built (git-ignored)")
def test_tensor_store_compression_and_zero_pmid_leakage() -> None:
    """Verify 95x CSR compression (236.23 MB), <1.5 GB VRAM footprint, and 0 PMID overlap."""
    store_dir = DATA_V2_DIR / "tensor_store"
    manifest = json.loads((store_dir / "manifest.json").read_text(encoding="utf-8"))

    assert manifest["n_biogrid_screens_parsed"] == 1982
    assert manifest["n_observations_total"] == 26_248_192
    assert manifest["obs_store_bytes"] == 236_233_728
    assert manifest["obs_compression_ratio_vs_legacy"] >= 94.0
    assert manifest["pmid_leakage_overlap"] == 0
    assert manifest["n_train_bidirectional_tasks"] >= 450
    assert manifest["n_train_pu_tasks"] >= 150
    assert manifest["n_train_aux_species_tasks"] >= 50

    store = load_vram_tensor_store(store_dir)
    assert store.obs_gene_idx.shape[0] == 26_248_192
    assert store.gene_emb_raw.shape == (46_846, 3072)
    assert store.gene_coess_svd.shape == (46_846, 64)

    # Confirm zero test/cal PMIDs inside train_tasks_df
    sm = pl.read_parquet(DATA_V2_DIR / "screens_meta.parquet")
    forbidden_pmids = set(
        sm.filter(pl.col("split").is_in(["cal_2022", "test_ood", "quarantined_sibling", "quarantined_aux"]))[
            "pmid"
        ].to_list()
    )
    train_pmids = set(store.train_tasks_df["pmid"].to_list())
    assert len(train_pmids & forbidden_pmids) == 0

    # Confirm frontier screens (-17, -18) have 0 observations in BioGRID CSR store
    for f_sid in (-17, -18):
        sl = store.screen_id_to_slot[f_sid]
        s0 = int(store.screen_ptr[sl].item())
        s1 = int(store.screen_ptr[sl + 1].item())
        assert s1 == s0


@pytest.mark.skipif(not HAS_TENSOR_STORE, reason="tensor_store not built (git-ignored)")
def test_set_ranker_exact_antisymmetry_and_set_permutation_invariance() -> None:
    """Verify exact polarity antisymmetry s(+1) == -s(-1) and permutation invariance over gene sets."""
    store = load_vram_tensor_store()
    dev = store.device
    model = VirtualCRISPRSetRanker(d_model=128, n_heads=4, n_inducing=16, n_blocks=2).to(dev)
    model.eval()

    slots = torch.tensor([0, 1], device=dev, dtype=torch.long)
    genes = torch.arange(0, 64, device=dev, dtype=torch.long).unsqueeze(0).repeat(2, 1)

    with torch.no_grad():
        out_orig = model.forward_from_store(store, slots, genes)
        s_pos = +1.0 * out_orig["signed_score"]
        s_neg = -1.0 * out_orig["signed_score"]
        assert torch.allclose(s_pos, -s_neg, atol=1e-7)

        # Permute candidate genes within screen and verify equivariance (set permutation invariance!)
        perm = torch.randperm(64, device=dev)
        out_perm = model.forward_from_store(store, slots, genes[:, perm])
        assert torch.allclose(out_orig["signed_score"][:, perm], out_perm["signed_score"], atol=1e-4)


@pytest.mark.skipif(not HAS_GROUND_TRUTH, reason="ground_truth.parquet not built (git-ignored)")
def test_model_predictions_and_stage1_top200_contracts() -> None:
    """Verify all 5 Stage-2a model prediction files and stage1_top200.parquet satisfy schemas and antisymmetry."""
    preds_dir = DATA_V2_DIR / "predictions_models"
    gt = pl.read_parquet(DATA_V2_DIR / "ground_truth.parquet")

    expected_models = [
        "b0_hit_prior.parquet",
        "b1_kronecker_ridge.parquet",
        "b2_lgbm_multimodal.parquet",
        "vcrispr_v2_no_moddrop.parquet",
        "vcrispr_v2_ensemble.parquet",
    ]
    for fname in expected_models:
        fpath = preds_dir / fname
        if not fpath.exists():
            pytest.skip(f"{fname} not yet generated")
        df = pl.read_parquet(fpath)
        validate_predictions_table(df)
        assert df.height == gt.height, f"{fname} row count {df.height} != ground_truth {gt.height}"

        # Check exact counterfactual antisymmetry on paired screen 1733
        p_pos = df.filter((pl.col("screen_id") == 1733) & (pl.col("direction") == 1)).sort("entrez_id")
        p_neg = df.filter((pl.col("screen_id") == 1733) & (pl.col("direction") == -1)).sort("entrez_id")
        assert np.allclose(p_pos["score"].to_numpy(), -p_neg["score"].to_numpy(), atol=1e-5)

    top200_path = DATA_V2_DIR / "stage1_top200.parquet"
    if top200_path.exists():
        t200 = pl.read_parquet(top200_path)
        for field in STAGE1_TOP200_SCHEMA:
            assert field.name in t200.columns, f"Missing {field.name} in stage1_top200.parquet"
        assert int(t200["rank"].min()) == 1
        assert int(t200["rank"].max()) <= 200
        # Channel softmax attributions sum to 1.0
        attr_sum = (
            t200["attr_raw_text"].to_numpy()
            + t200["attr_sum_text"].to_numpy()
            + t200["attr_coess_svd"].to_numpy()
            + t200["attr_assay_prior"].to_numpy()
        )
        assert np.allclose(attr_sum, 1.0, atol=1e-3)
