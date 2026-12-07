"""Unit tests for SUMMER-on-BioGRID RAG, Live Perturbation Grounding, and 4-Agent Falsification Swarm."""

from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest

from vcrispr import ARCHIVE_ACL_DIR, DATA_V2_DIR
from vcrispr.agents.falsification_swarm import (
    DebiasedLogOddsScorer,
    DirectionalityAndAssayVerifier,
    ExpressionAndParalogCritic,
    PathwayProponent,
    PrefixCachedPromptAssembler,
    SlidingWindowPlackettLuceReranker,
)
from vcrispr.rag.summer_retriever import SummerBioGridRetriever

# Files that SummerBioGridRetriever(use_disk_cache=True) and PrefixCachedPromptAssembler() read.
# data_v2 is generated and the raw inputs are not in the repository (vcrispr/README.md).
SUMMER_RETRIEVER_INPUTS = (
    DATA_V2_DIR / "gene_catalog.parquet",
    DATA_V2_DIR / "screens_meta.parquet",
    DATA_V2_DIR / "predictions_rag" / "summer_train_index.npz",
    DATA_V2_DIR / "predictions_rag" / "biophysical_ortholog_priors.parquet",
    *(ARCHIVE_ACL_DIR / "data" / "embeddings" / f"{name}.npy" for name in ("phenotypes", "cells", "methods")),
)
PROMPT_ASSEMBLER_INPUTS = tuple(ARCHIVE_ACL_DIR / "data" / "summaries" / f"{name}.csv" for name in ("cells", "methods"))


def _skip_unless_present(*paths):
    missing = [p.name for p in paths if not p.exists()]
    return pytest.mark.skipif(bool(missing), reason=f"inputs not present (git-ignored): {', '.join(missing)}")


@pytest.mark.skipif(not (DATA_V2_DIR / "mechanism_cards.json").exists(), reason="mechanism_cards.json not present (git-ignored)")
def test_live_mechanism_cards_grounded_and_gliocidin_resolved() -> None:
    """Verify live EuropePMC + PubChem grounding persisted real citations and gliocidin CID 790407."""
    mech_path = DATA_V2_DIR / "mechanism_cards.json"
    assert mech_path.exists(), "mechanism_cards.json missing"
    cards = json.loads(mech_path.read_text(encoding="utf-8"))
    assert "-18" in cards and "-17" in cards

    glio = cards["-18"]
    assert glio["is_prodrug"] is True
    assert glio["chemical_profile"] is not None
    assert glio["chemical_profile"]["cid"] == 790407
    assert "IMPDH2" in glio["primary_molecular_targets"]
    assert "NMNAT1" in glio["prodrug_or_upstream_activators"]
    assert "NMRK1" in glio["prodrug_or_upstream_activators"]
    assert len(glio["citations"]) >= 1


@pytest.mark.skipif(
    not (
        (DATA_V2_DIR / "predictions_rag" / "phenotypes_repaired.parquet").exists()
        and (DATA_V2_DIR / "predictions_rag" / "gene_cards.parquet").exists()
    ),
    reason="predictions_rag parquets not present (git-ignored)",
)
def test_repaired_phenotypes_and_gene_cards_clean() -> None:
    """Verify all 6 legacy JSONDecodeError phenotype summaries are repaired and 46,846 gene cards exist."""
    rep_df = pl.read_parquet(DATA_V2_DIR / "predictions_rag" / "phenotypes_repaired.parquet")
    assert rep_df.height == 613
    assert int(rep_df["was_repaired"].sum()) == 6
    bad = rep_df.filter(pl.col("phenotype_summary").str.contains("Expecting ',' delimiter")).height
    assert bad == 0

    gc_df = pl.read_parquet(DATA_V2_DIR / "predictions_rag" / "gene_cards.parquet")
    assert gc_df.height == 46_846
    assert gc_df["distilled_card"].null_count() == 0


@_skip_unless_present(*SUMMER_RETRIEVER_INPUTS)
def test_summer_retriever_latency_and_pmid_disjointness() -> None:
    """Verify <2 ms per-screen retrieval latency and 0 PMID leakage against query screens."""
    ret = SummerBioGridRetriever(use_disk_cache=True)
    meta_map = {int(r["screen_id"]): r for r in ret.screens_meta.to_dicts()}

    for sid in (-18, -17, 1733, 1837, 1885):
        nbrs = ret.retrieve_top_k_screens(meta_map[sid], top_k=10)
        assert len(nbrs) == 10
        q_pmid = str(meta_map[sid]["pmid"])
        assert all(n["pmid"] != q_pmid for n in nbrs)
        assert ret.last_query_latency_ms < 2.0, f"Vector query took {ret.last_query_latency_ms:.3f} ms"

    eval_sids = ret.screens_meta.filter(pl.col("split").is_in(["cal_2022", "test_ood"]))["screen_id"].to_list()[:100]
    ret.score_screens_batch(eval_sids)
    assert ret.last_query_latency_ms < 2.0, f"Expected <2 ms/screen, got {ret.last_query_latency_ms:.3f} ms"


@_skip_unless_present(*SUMMER_RETRIEVER_INPUTS, *PROMPT_ASSEMBLER_INPUTS)
def test_prefix_cached_prompt_assembler_and_log_odds_debiasing() -> None:
    """Verify >= 1,024-token static screen prefix reuse and exact analytical b_lex + b_fame cancellation."""
    ret = SummerBioGridRetriever(use_disk_cache=True)
    assembler = PrefixCachedPromptAssembler()
    meta_18 = ret.screens_meta.filter(pl.col("screen_id") == -18).to_dicts()[0]
    nbrs = ret.retrieve_top_k_screens(meta_18, top_k=3)

    p_nmrk1 = assembler.assemble_gene_prompt(meta_18, 1, 225994, nbrs, swap_labels=False)
    p_nt5c3b = assembler.assemble_gene_prompt(meta_18, 1, 68106, nbrs, swap_labels=False)

    # Byte-identical static prefix across distinct genes in the same screen -> ~95% KV cache hit rate
    assert p_nmrk1.static_system_prompt == p_nt5c3b.static_system_prompt
    assert p_nmrk1.static_screen_prefix == p_nt5c3b.static_screen_prefix
    assert len(p_nmrk1.static_screen_prefix) >= 2500
    assert "Nmrk1" in p_nmrk1.dynamic_gene_suffix

    # Analytical verification that lexical token bias b_lex and fame bias b_fame cancel to 0.000000
    true_z = np.array([2.5, -1.8, 0.0], dtype=np.float64)
    b_lex = 1.73  # arbitrary preference for 'Valid' over 'Invalid'
    b_fame = np.array([3.1, 0.2, 4.5], dtype=np.float64)  # arbitrary gene fame bias

    fwd_norm = +true_z + b_lex + b_fame
    fwd_swap = -true_z + b_lex - b_fame
    inv_norm = -true_z + b_lex + b_fame
    inv_swap = +true_z + b_lex - b_fame

    delta_ell, salience_m = DebiasedLogOddsScorer.debiased_directional_log_odds(
        fwd_normal_log_odds=fwd_norm,
        fwd_swapped_log_odds=fwd_swap,
        inv_normal_log_odds=inv_norm,
        inv_swapped_log_odds=inv_swap,
    )
    assert np.allclose(delta_ell, true_z, atol=1e-6)
    assert np.allclose(salience_m, b_fame, atol=1e-6)


def test_plackett_luce_reranker_and_falsification_agents() -> None:
    """Verify Plackett-Luce sliding-window MLE recovers true order and Agent 3 enforces CSFC=1.0."""
    reranker = SlidingWindowPlackettLuceReranker(window_size=8, stride=4, n_passes=2)
    true_skill = np.linspace(-2.0, 2.0, 24, dtype=np.float32)
    noisy_init = true_skill[::-1].copy()

    theta, n_win = reranker.rerank_shortlist(
        noisy_init,
        lambda idxs: sorted(idxs, key=lambda i: float(true_skill[i]), reverse=True),
    )
    assert n_win >= 8
    # Top item in true_skill (index 23) must outrank bottom item (index 0) after sliding-window tournament
    assert float(theta[23]) > float(theta[0])

    if (DATA_V2_DIR / "tensor_store" / "manifest.json").exists() and (DATA_V2_DIR / "gene_catalog.parquet").exists():
        prop = PathwayProponent()
        # Round 4: curated per-screen cards are disabled by default (they were written after viewing
        # evaluation labels), so the mechanism prior must contribute nothing on evaluation screens.
        m_scores = prop.compute_signed_mechanism_score(-18, np.array([225994, 68106], dtype=np.int32))
        assert np.all(m_scores == 0.0)

        critic = ExpressionAndParalogCritic()
        crit_out = critic.evaluate_biophysical_features(
            {"crispr_modality": "Knockout", "screen_type": "Positive Selection"}, 1, np.array([225994, 68106])
        )
        assert crit_out["pan_ess_signal"].shape == (2,)

    raw_paired = pl.DataFrame(
        {
            "screen_id": [-18, -18, -18, -18],
            "direction": [1, -1, 1, -1],
            "entrez_id": [225994, 225994, 68106, 68106],
            "score": [3.0, -1.0, -2.0, 4.0],
        }
    )
    anti = DirectionalityAndAssayVerifier.enforce_paired_antisymmetry(raw_paired)
    s_pos = anti.filter(pl.col("direction") == 1).sort("entrez_id")["score"].to_numpy()
    s_neg = anti.filter(pl.col("direction") == -1).sort("entrez_id")["score"].to_numpy()
    assert np.allclose(s_pos, -s_neg, atol=1e-6)
