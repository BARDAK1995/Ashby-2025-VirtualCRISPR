"""Prefix-cached neutral-token log-odds, Plackett-Luce reranker and rule-based hybrid fusion.

Implements:
1. PrefixCachedPromptAssembler: KV-cache-aligned (>= 1,024-token immutable screen prefix + ~130-token
   gene suffix) prompt builder with strict placeholder validation and repaired BioGRID summaries.
2. DebiasedLogOddsScorer: Neutral-token ('Valid'/'Invalid') label-swap permutation debiasing +
   counterfactual polarity antisymmetrization + plug-and-play async OpenAI/vLLM/xAI/Gemini backend.
3. SlidingWindowPlackettLuceReranker: 2-pass overlapping window (W=20, S=10) listwise reranker with
   iterative Minorization-Maximization (MM) Plackett-Luce skill estimation.
4. Hybrid fusion components. The class names keep the old "agent" vocabulary, but each one is a
   deterministic function. No LLM agent runs in the hybrid.
   - PathwayProponent: signed pathway prior from curated mechanism cards. The cards are off unless
     VCRISPR_USE_CURATED_CARDS=1, so this feature is zero in the Round 5 runs.
   - ExpressionAndParalogCritic: rule-based gene features (pan-essential signal, paralog
     penalty, silent-gene flag, dark-genome boost).
   - DirectionalityAndAssayVerifier: modality and prodrug gates and paired antisymmetry.
   - StatisticalJudge: monotone stacker fit on cal_fit, Platt head, and split-conformal
     Benjamini-Hochberg FDR <= 0.10 with cal_conf null scores.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import httpx
import numpy as np
import pandas as pd
import polars as pl
import pyarrow.parquet as pq
from scipy.optimize import lsq_linear
from sklearn.linear_model import LogisticRegression

from vcrispr import ARCHIVE_ACL_DIR, DATA_V2_DIR
from vcrispr.benchmark.metrics import (
    cal_fold_row_masks,
    compute_split_conformal_bh,
    compute_split_conformal_pvalues,
    conformal_pvalues_from_cal_conf,
    evaluate_predictions,
)
from vcrispr.schemas.models import PromptSpec, validate_predictions_table

UNREPLACED_PLACEHOLDER_RE = re.compile(r"\{[a-zA-Z_][a-zA-Z0-9_]*\}")


@dataclass(frozen=True)
class AssembledGenePrompt:
    """KV-cache-aligned prompt split into byte-identical screen prefix and compact gene suffix."""

    screen_id: int
    direction: int
    entrez_id: int
    static_system_prompt: str
    static_screen_prefix: str
    dynamic_gene_suffix: str
    positive_token: str
    negative_token: str

    def to_chat_messages(self) -> list[dict[str, str]]:
        """Format for OpenAI / vLLM / xAI / Gemini prefix-cached chat completions."""
        return [
            {"role": "system", "content": self.static_system_prompt},
            {"role": "user", "content": f"{self.static_screen_prefix}\n\n{self.dynamic_gene_suffix}"},
        ]


class PrefixCachedPromptAssembler:
    """Constructs KV-cache-optimal prompts (>= 1,024-tok static prefix + ~130-tok gene suffix)."""

    def __init__(
        self,
        acl_dir: Path | None = None,
        data_v2_dir: Path | None = None,
        prompt_spec: PromptSpec | None = None,
    ) -> None:
        self.acl_dir = acl_dir or ARCHIVE_ACL_DIR
        self.data_v2_dir = data_v2_dir or DATA_V2_DIR
        self.spec = prompt_spec or PromptSpec(template_id="vcrispr_v2_prefix_cached_neutral")

        # Load cell & method summaries + repaired phenotype summaries
        sum_dir = self.acl_dir / "data" / "summaries"
        cells_df = pd.read_csv(sum_dir / "cells.csv")
        meth_df = pd.read_csv(sum_dir / "methods.csv")
        self.cell_summaries = dict(
            zip(cells_df["CELL_TYPE"].astype(str), cells_df["CELL_TYPE_summarized"].fillna("").astype(str))
        )
        self.method_summaries = dict(
            zip(
                meth_df["LIBRARY_METHODOLOGY"].astype(str),
                meth_df["LIBRARY_METHODOLOGY_summarized"].fillna("").astype(str),
            )
        )

        rep_path = self.data_v2_dir / "predictions_rag" / "phenotypes_repaired.parquet"
        if rep_path.exists():
            ph_df = pl.read_parquet(rep_path)
            self.pheno_summaries = dict(
                zip(ph_df["phenotype_notes"].to_list(), ph_df["phenotype_summary"].to_list())
            )
        else:
            self.pheno_summaries = {}

        cards_pq = self.data_v2_dir / "predictions_rag" / "gene_cards.parquet"
        if cards_pq.exists():
            gc_df = pl.read_parquet(cards_pq)
            self.gene_cards = dict(
                zip(
                    gc_df["entrez_id"].to_list(),
                    zip(gc_df["official_symbol"].to_list(), gc_df["distilled_card"].to_list()),
                )
            )
        else:
            self.gene_cards = {}

        mech_path = self.data_v2_dir / "mechanism_cards.json"
        # Round 4 integrity fix: curated cards are opt-in only (VCRISPR_USE_CURATED_CARDS=1).
        if os.environ.get("VCRISPR_USE_CURATED_CARDS", "0") == "1" and mech_path.exists():
            raw_m = json.loads(mech_path.read_text(encoding="utf-8"))
            self.mechanism_cards = {int(k): v for k, v in raw_m.items()}
        else:
            self.mechanism_cards = {}

        self._prefix_cache: dict[tuple[int, int, bool], tuple[str, str]] = {}

    def build_static_screen_prefix(
        self,
        screen_meta: dict[str, Any],
        direction: int,
        nearest_screens: list[dict[str, Any]],
        *,
        swap_labels: bool = False,
    ) -> tuple[str, str]:
        """Build immutable >= 1,024-token screen prefix cached across all ~18,000 genes in a screen."""
        sid = int(screen_meta["screen_id"])
        cache_key = (sid, int(direction), bool(swap_labels))
        if cache_key in self._prefix_cache:
            return self._prefix_cache[cache_key]

        pos_tok = self.spec.negative_token if swap_labels else self.spec.positive_token
        neg_tok = self.spec.positive_token if swap_labels else self.spec.negative_token
        dir_label = (
            "POSITIVE SELECTION / ENRICHMENT (+1: increased assay readout, survival, or resistance)"
            if direction == 1
            else "NEGATIVE SELECTION / DEPLETION (-1: decreased assay readout, dropout, or sensitization)"
        )

        system_prompt = (
            "You are a quantitative functional genomics biophysics engine evaluating genome-wide CRISPR "
            "perturbation screens. Reason strictly from perturbation modality polarity (Knockout/CRISPRi "
            "loss-of-function vs CRISPRa gain-of-function), pathway stoichiometry, basal host expression, "
            "paralog buffering, prodrug activation physics, and empirical base hit rates (~0.5%-5% in "
            "full-genome screens). Emit ONLY a single classification token with zero preamble: "
            f"'{pos_tok}' if perturbing the candidate gene causes a statistically significant hit in the "
            f"target direction, or '{neg_tok}' otherwise."
        )

        cell_sum = self.cell_summaries.get(
            str(screen_meta.get("cell_type", "")),
            f"Host cellular model: {screen_meta.get('cell_line', '')} ({screen_meta.get('cell_type', '')}).",
        )
        pheno_sum = self.pheno_summaries.get(
            str(screen_meta.get("phenotype_notes", "")),
            f"Phenotype readout: {screen_meta.get('phenotype_notes', '')}",
        )
        mod_name = str(screen_meta.get("crispr_modality", "Knockout"))
        meth_sum = self.method_summaries.get(mod_name, f"CRISPR {mod_name} perturbation library.")

        mech_card = self.mechanism_cards.get(sid)
        if mech_card:
            mech_block = (
                f"GROUNDED PERTURBATION MECHANISM DOSSIER:\n"
                f"- Summary: {mech_card.get('mechanism_summary', '')}\n"
                f"- Directional Assay Physics: {mech_card.get('directional_assay_physics_note', '')}\n"
                f"- Primary Molecular Targets: {', '.join(mech_card.get('primary_molecular_targets', []))}\n"
            )
        else:
            mech_block = (
                f"PERTURBATION CONDITION:\n"
                f"- Condition: {screen_meta.get('condition_name', 'baseline')} | "
                f"Screen Type: {screen_meta.get('screen_type', '')} | Enzyme: {screen_meta.get('enzyme', 'Cas9')}\n"
            )

        rag_lines = ["SUMMER-ON-BIOGRID EMPIRICAL NEAREST-SCREEN EXEMPLARS (PMID-Disjoint Pre-2022):"]
        hit_rates: list[float] = []
        for idx_n, nbr in enumerate(nearest_screens[:3], start=1):
            hr = float(nbr.get("empirical_hit_rate", 0.02))
            hit_rates.append(hr)
            rag_lines.append(
                f"  [{idx_n}] BIOGRID #{nbr['neighbor_screen_id']} (PMID {nbr['pmid']}, "
                f"cos={nbr['similarity']:.3f}, modality={nbr['crispr_modality']}, hit_rate={100*hr:.2f}%): "
                f"Enriched(+)=[{', '.join(nbr.get('top_positive_genes', [])[:6])}] | "
                f"Depleted(-)=[{', '.join(nbr.get('top_negative_genes', [])[:6])}]"
            )
        est_prior = float(np.median(hit_rates)) if hit_rates else 0.02
        rag_lines.append(f"  -> Empirical Screen Base Hit-Rate Prior pi_s = {100*est_prior:.2f}%")
        rag_block = "\n".join(rag_lines)

        static_user_prefix = (
            f"=== IMMUTABLE SCREEN CONTEXT (Screen ID: {sid} | Species TaxID: {screen_meta.get('species_taxid')}) ===\n"
            f"TARGET DIRECTION QUERY: {dir_label}\n"
            f"TOKEN MAPPING: Emit '{pos_tok}' for Directional Hit, '{neg_tok}' for Non-Hit.\n\n"
            f"[1. HOST CELL BIOLOGY ({screen_meta.get('cell_line')} / {screen_meta.get('cell_type')})]\n"
            f"{cell_sum}\n\n"
            f"[2. ASSAY PHENOTYPE & SELECTION READOUT]\n"
            f"{pheno_sum}\n\n"
            f"[3. PERTURBATION MODALITY ({mod_name})]\n"
            f"{meth_sum}\n\n"
            f"[4. {mech_block.strip()}]\n\n"
            f"[5. {rag_block}]"
        )

        for txt in (system_prompt, static_user_prefix):
            if UNREPLACED_PLACEHOLDER_RE.search(txt) or "Expecting ',' delimiter" in txt:
                raise ValueError("Invalid unreplaced template placeholder or broken JSON summary detected!")

        self._prefix_cache[cache_key] = (system_prompt, static_user_prefix)
        return system_prompt, static_user_prefix

    def assemble_gene_prompt(
        self,
        screen_meta: dict[str, Any],
        direction: int,
        entrez_id: int,
        nearest_screens: list[dict[str, Any]],
        *,
        swap_labels: bool = False,
    ) -> AssembledGenePrompt:
        """Assemble KV-cache-aligned prompt for one candidate gene (~130 dynamic suffix tokens)."""
        sys_p, static_pref = self.build_static_screen_prefix(
            screen_meta, direction, nearest_screens, swap_labels=swap_labels
        )
        pos_tok = self.spec.negative_token if swap_labels else self.spec.positive_token
        neg_tok = self.spec.positive_token if swap_labels else self.spec.negative_token

        sym, card_txt = self.gene_cards.get(
            int(entrez_id), (f"ENTREZ_{entrez_id}", f"Protein-coding gene (Entrez {entrez_id}).")
        )
        dyn_suffix = (
            f"=== CANDIDATE GENE EVALUATION ===\n"
            f"Gene Symbol: {sym} (Entrez ID: {int(entrez_id)})\n"
            f"Functional Card: {card_txt}\n"
            f"Decision ({pos_tok} | {neg_tok}):"
        )
        if UNREPLACED_PLACEHOLDER_RE.search(dyn_suffix):
            raise ValueError(f"Unreplaced placeholder in dynamic suffix for Entrez {entrez_id}")

        return AssembledGenePrompt(
            screen_id=int(screen_meta["screen_id"]),
            direction=int(direction),
            entrez_id=int(entrez_id),
            static_system_prompt=sys_p,
            static_screen_prefix=static_pref,
            dynamic_gene_suffix=dyn_suffix,
            positive_token=pos_tok,
            negative_token=neg_tok,
        )


class DebiasedLogOddsScorer:
    """Neutral-token log-odds extractor with exact label-swap & counterfactual debiasing."""

    @staticmethod
    def extract_pair_log_odds(
        top_logprobs: dict[str, float],
        positive_token: str = "Valid",
        negative_token: str = "Invalid",
        floor_logprob: float = -18.0,
    ) -> float:
        """Extract log P(positive_token) - log P(negative_token) from single-token top_logprobs."""
        pos_norm = positive_token.strip().lower()
        neg_norm = negative_token.strip().lower()

        lp_pos: float | None = None
        lp_neg: float | None = None
        for tok, lp in top_logprobs.items():
            tn = tok.strip().lower()
            if tn == pos_norm or tn.startswith(pos_norm[:4]):
                lp_pos = lp if lp_pos is None else float(np.logaddexp(lp_pos, lp))
            elif tn == neg_norm or tn.startswith(neg_norm[:4]):
                lp_neg = lp if lp_neg is None else float(np.logaddexp(lp_neg, lp))

        if lp_pos is None and lp_neg is None:
            return 0.0
        if lp_pos is None:
            lp_pos = floor_logprob
        if lp_neg is None:
            lp_neg = floor_logprob
        return float(lp_pos - lp_neg)

    @staticmethod
    def debiased_directional_log_odds(
        *,
        fwd_normal_log_odds: np.ndarray | float,
        fwd_swapped_log_odds: np.ndarray | float,
        inv_normal_log_odds: np.ndarray | float,
        inv_swapped_log_odds: np.ndarray | float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Cancel both lexical token bias b_lex and direction-blind Entrez fame bias b_fame.

        Returns
        -------
        delta_ell : np.ndarray
            Strictly antisymmetric directional log-odds: delta_ell(+1) == -delta_ell(-1).
        salience_m : np.ndarray
            Direction-invariant perturbation salience: 0.5 * (ell_tilde(+1) + ell_tilde(-1)).
        """
        fn = np.asarray(fwd_normal_log_odds, dtype=np.float64)
        fs = np.asarray(fwd_swapped_log_odds, dtype=np.float64)
        in_ = np.asarray(inv_normal_log_odds, dtype=np.float64)
        is_ = np.asarray(inv_swapped_log_odds, dtype=np.float64)

        # Note: in swapped mode, positive_token and negative_token swapped roles, so if raw log-odds
        # was measured as log P(Valid) - log P(Invalid) in both calls, ell_tilde = 0.5 * (fn - fs).
        ell_fwd = 0.5 * (fn - fs)
        ell_inv = 0.5 * (in_ - is_)

        delta_ell = (0.5 * (ell_fwd - ell_inv)).astype(np.float32)
        salience_m = (0.5 * (ell_fwd + ell_inv)).astype(np.float32)
        return delta_ell, salience_m

    @staticmethod
    def apply_bayes_prior_shift(
        calibrated_logit: np.ndarray,
        screen_hit_prior: float,
        ref_hit_prior: float = 0.025,
    ) -> np.ndarray:
        """Shift calibrated logits by empirical screen hit-rate prior pi_s (Bayes odds adjustment)."""
        pi_s = float(np.clip(screen_hit_prior, 0.002, 0.25))
        pi_0 = float(np.clip(ref_hit_prior, 0.002, 0.25))
        shift = math.log(pi_s / (1.0 - pi_s)) - math.log(pi_0 / (1.0 - pi_0))
        return (np.asarray(calibrated_logit, dtype=np.float64) + shift).astype(np.float32)

    async def score_prompts_openai_compatible_async(
        self,
        prompts: list[AssembledGenePrompt],
        *,
        base_url: str,
        api_key: str,
        model: str,
        max_concurrency: int = 64,
    ) -> np.ndarray:
        """Plug-and-play async scorer for vLLM (--enable-prefix-caching), OpenAI, xAI, or Gemini."""
        sem = asyncio.Semaphore(max_concurrency)
        out = np.zeros(len(prompts), dtype=np.float32)
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

        async with httpx.AsyncClient(base_url=base_url, headers=headers, timeout=30.0) as client:

            async def _one(i: int, p: AssembledGenePrompt) -> None:
                payload = {
                    "model": model,
                    "messages": p.to_chat_messages(),
                    "temperature": 0.0,
                    "max_tokens": 1,
                    "logprobs": True,
                    "top_logprobs": 5,
                }
                async with sem:
                    resp = await client.post("/chat/completions", json=payload)
                    resp.raise_for_status()
                    data = resp.json()
                lp_items = (
                    data.get("choices", [{}])[0]
                    .get("logprobs", {})
                    .get("content", [{}])[0]
                    .get("top_logprobs", [])
                )
                lp_dict = {str(item["token"]): float(item["logprob"]) for item in lp_items if "token" in item}
                # Measure fixed log P('Valid') - log P('Invalid') so debiased_directional_log_odds cancels b_lex
                out[i] = self.extract_pair_log_odds(lp_dict, "Valid", "Invalid")

            await asyncio.gather(*[_one(i, pr) for i, pr in enumerate(prompts)])
        return out


class SlidingWindowPlackettLuceReranker:
    """2-pass overlapping sliding-window (W=20, S=10) listwise reranker with MM Plackett-Luce MLE."""

    def __init__(self, window_size: int = 20, stride: int = 10, n_passes: int = 2) -> None:
        self.window_size = window_size
        self.stride = stride
        self.n_passes = n_passes

    def generate_windows(self, n_items: int) -> list[tuple[int, int]]:
        """Generate bottom-to-top overlapping window slices covering 0..n_items-1."""
        if n_items <= self.window_size:
            return [(0, n_items)]
        starts = list(range(max(0, n_items - self.window_size), -1, -self.stride))
        if starts[-1] != 0:
            starts.append(0)
        windows = [(s, min(s + self.window_size, n_items)) for s in starts]
        return windows * self.n_passes

    @staticmethod
    def fit_plackett_luce_mm(
        rankings: list[list[int]],
        n_items: int,
        prior_scores: np.ndarray | None = None,
        l2_reg: float = 0.25,
        n_iter: int = 25,
    ) -> np.ndarray:
        """Hunter (2004) Minorization-Maximization MLE for Plackett-Luce log-worth parameters."""
        if n_items == 0:
            return np.zeros(0, dtype=np.float32)
        if prior_scores is not None and len(prior_scores) == n_items:
            p_std = float(np.std(prior_scores))
            init = (prior_scores - np.mean(prior_scores)) / (p_std if p_std > 1e-8 else 1.0)
            gamma = np.exp(np.clip(init, -4.0, 4.0)).astype(np.float64)
        else:
            gamma = np.ones(n_items, dtype=np.float64)

        wins = np.zeros(n_items, dtype=np.float64) + l2_reg
        for rnk in rankings:
            # Every position except the last beats the remaining suffix in that window
            for pos in range(len(rnk) - 1):
                wins[rnk[pos]] += 1.0

        for _ in range(n_iter):
            denom = np.full(n_items, l2_reg, dtype=np.float64)
            for rnk in rankings:
                m = len(rnk)
                if m <= 1:
                    continue
                g_win = gamma[rnk]
                # Suffix cumulative sums from bottom to top
                suffix_sums = np.cumsum(g_win[::-1])[::-1]
                inv_suffix = 1.0 / np.maximum(suffix_sums[:-1], 1e-12)
                prefix_inv = np.cumsum(inv_suffix)
                # Item at position k participates in choices 0..min(k, m-2)
                for k_pos, item_idx in enumerate(rnk):
                    last_choice = min(k_pos, m - 2)
                    denom[item_idx] += prefix_inv[last_choice]

            gamma = wins / np.maximum(denom, 1e-12)
            # Normalize geometric mean to 1.0
            log_g = np.log(np.maximum(gamma, 1e-12))
            log_g -= np.mean(log_g)
            gamma = np.exp(np.clip(log_g, -8.0, 8.0))

        theta = np.log(np.maximum(gamma, 1e-12)).astype(np.float32)
        return theta

    def rerank_shortlist(
        self,
        initial_scores: np.ndarray,
        window_comparator: Callable[[list[int]], list[int]],
    ) -> tuple[np.ndarray, int]:
        """Run multi-pass sliding-window tournament and return calibrated Plackett-Luce log-worths."""
        n = len(initial_scores)
        if n <= 1:
            return initial_scores.astype(np.float32), 0

        # Order candidates by initial Stage-1 rank descending (0 = best, n-1 = 200th)
        order = list(np.argsort(-initial_scores))
        windows = self.generate_windows(n)
        observed_rankings: list[list[int]] = []

        for start, end in windows:
            sub_items = order[start:end]
            ranked_sub = window_comparator(sub_items)
            observed_rankings.append(ranked_sub)
            order[start:end] = ranked_sub

        pl_theta = self.fit_plackett_luce_mm(
            observed_rankings, n_items=n, prior_scores=initial_scores
        )
        return pl_theta, len(windows)


class PathwayProponent:
    """Signed pathway prior from curated mechanism cards (zero unless VCRISPR_USE_CURATED_CARDS=1)."""

    def __init__(self, data_v2_dir: Path | None = None) -> None:
        d_v2 = data_v2_dir or DATA_V2_DIR
        gc = pl.read_parquet(d_v2 / "gene_catalog.parquet")
        self.eid_to_syms: dict[int, set[str]] = {}
        for eid, sym, als in zip(
            gc["entrez_id"].to_list(), gc["official_symbol"].to_list(), gc["aliases"].to_list()
        ):
            s_set = {sym.strip().upper()}
            for a in als:
                if a.strip():
                    s_set.add(a.strip().upper())
            self.eid_to_syms[int(eid)] = s_set

        mech_path = d_v2 / "mechanism_cards.json"
        if os.environ.get("VCRISPR_USE_CURATED_CARDS", "0") == "1" and mech_path.exists():
            raw = json.loads(mech_path.read_text(encoding="utf-8"))
            self.cards = {int(k): v for k, v in raw.items()}
        else:
            self.cards = {}

    def compute_signed_mechanism_score(self, screen_id: int, entrez_ids: np.ndarray) -> np.ndarray:
        """Return the signed (+1/-1) pathway prior per gene from the mechanism card, or zeros without a card."""
        out = np.zeros(len(entrez_ids), dtype=np.float32)
        card = self.cards.get(int(screen_id))
        if card is None:
            return out

        pos_set = {g.upper() for g in card.get("resistance_or_positive_pathway_genes", [])}
        neg_set = {g.upper() for g in card.get("sensitizer_or_negative_pathway_genes", [])}
        act_set = {g.upper() for g in card.get("prodrug_or_upstream_activators", [])}
        lit_set = {g.upper() for g in card.get("literature_mentioned_genes", [])}
        is_prodrug = bool(card.get("is_prodrug", False))

        for i, eid in enumerate(entrez_ids):
            syms = self.eid_to_syms.get(int(eid))
            if not syms:
                continue
            val = 0.0
            if syms & pos_set:
                val += 1.0
            if syms & neg_set:
                val -= 1.0
            if is_prodrug and (syms & act_set):
                val += 0.75
            if val != 0.0 and (syms & lit_set):
                val *= 1.25
            out[i] = val
        return out


class ExpressionAndParalogCritic:
    """Rule-based gene features (pan-essentiality, paralog buffering, silent loci)."""

    def __init__(self, data_v2_dir: Path | None = None) -> None:
        d_v2 = data_v2_dir or DATA_V2_DIR
        gc = pl.read_parquet(d_v2 / "gene_catalog.parquet")
        cards_path = d_v2 / "predictions_rag" / "gene_cards.parquet"
        priors_path = d_v2 / "predictions_rag" / "biophysical_ortholog_priors.parquet"

        self.eid_to_fame_q = dict(
            zip(gc["entrez_id"].to_list(), gc["fame_quartile"].cast(pl.Float32).to_numpy())
        )

        self.eid_paralog_size: dict[int, float] = {}
        if cards_path.exists():
            cdf = pl.read_parquet(cards_path)
            self.eid_paralog_size = dict(
                zip(cdf["entrez_id"].to_list(), cdf["paralog_family_size"].cast(pl.Float32).to_numpy())
            )

        self.eid_pan_ess: dict[int, float] = {}
        self.eid_prolif_neg_z: dict[int, float] = {}
        self.eid_rms_z: dict[int, float] = {}
        self.eid_tested: dict[int, int] = {}
        if priors_path.exists():
            pdf = pl.read_parquet(priors_path)
            sym_to_row = {
                s: (pe, nz, rz, tc)
                for s, pe, nz, rz, tc in zip(
                    pdf["orth_symbol"].to_list(),
                    pdf["pan_essential_rate"].to_list(),
                    pdf["mean_prolif_neg_z"].to_list(),
                    pdf["rms_z_activity"].to_list(),
                    pdf["tested_screens_train"].to_list(),
                )
            }
            for eid, sym in zip(gc["entrez_id"].to_list(), gc["official_symbol"].to_list()):
                tup = sym_to_row.get(sym.strip().upper())
                if tup is not None:
                    self.eid_pan_ess[int(eid)] = float(tup[0])
                    self.eid_prolif_neg_z[int(eid)] = float(tup[1])
                    self.eid_rms_z[int(eid)] = float(tup[2])
                    self.eid_tested[int(eid)] = int(tup[3])

    def evaluate_biophysical_features(
        self,
        screen_meta: dict[str, Any],
        direction: int,
        entrez_ids: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Compute biophysical critic signals for (screen, direction, candidate genes)."""
        n = len(entrez_ids)
        pan_ess = np.fromiter((self.eid_pan_ess.get(int(e), 0.02) for e in entrez_ids), dtype=np.float32, count=n)
        prolif_nz = np.fromiter(
            (self.eid_prolif_neg_z.get(int(e), 0.0) for e in entrez_ids), dtype=np.float32, count=n
        )
        rms_act = np.fromiter((self.eid_rms_z.get(int(e), 0.7) for e in entrez_ids), dtype=np.float32, count=n)
        tested = np.fromiter((self.eid_tested.get(int(e), 0) for e in entrez_ids), dtype=np.int32, count=n)
        paralog_sz = np.fromiter(
            (self.eid_paralog_size.get(int(e), 1.0) for e in entrez_ids), dtype=np.float32, count=n
        )
        fame_q = np.fromiter((self.eid_to_fame_q.get(int(e), 2.5) for e in entrez_ids), dtype=np.float32, count=n)

        modality = str(screen_meta.get("crispr_modality", "Knockout"))
        stype = str(screen_meta.get("screen_type", ""))
        is_ko_or_inh = modality != "Activation"
        is_neg_sel_prolif = ("Negative Selection" in stype) and is_ko_or_inh

        # 1. Pan-essential alignment / reporter viability artifact (KO/CRISPRi loss-of-function ONLY;
        #    CRISPRa gain-of-function overexpression does not induce loss-of-function lethality):
        if not is_ko_or_inh:
            pan_ess_signal = np.zeros(n, dtype=np.float32)
        elif is_neg_sel_prolif and direction == -1:
            pan_ess_signal = pan_ess - 0.35 * prolif_nz
        elif direction == 1:
            pan_ess_signal = -1.25 * pan_ess
        else:
            pan_ess_signal = -0.55 * pan_ess

        # 2. Paralog buffering discount (applies to single-gene KO/CRISPRi, NOT CRISPRa gain-of-function!)
        log_paralog = np.log1p(np.maximum(paralog_sz - 1.0, 0.0)).astype(np.float32)
        paralog_penalty = log_paralog if is_ko_or_inh else np.zeros(n, dtype=np.float32)

        # 3. Silent / non-responsive lineage penalty (tested >= 80 train screens with very low z variance)
        silent_flag = ((tested >= 80) & (rms_act < 0.58) & is_ko_or_inh).astype(np.float32)

        # 4. Dark-genome (Q4) popularity equalizer
        dark_genome_boost = ((fame_q >= 3.5) & (rms_act >= 0.72)).astype(np.float32)

        return {
            "pan_ess_signal": pan_ess_signal.astype(np.float32),
            "paralog_penalty": paralog_penalty.astype(np.float32),
            "silent_flag": silent_flag,
            "rms_activity": rms_act,
            "dark_genome_boost": dark_genome_boost,
        }


class DirectionalityAndAssayVerifier:
    """Modality-sign and prodrug gates; enforces exact paired antisymmetry (CSFC = 1.0)."""

    @staticmethod
    def enforce_paired_antisymmetry(pred_df: pl.DataFrame) -> pl.DataFrame:
        """Set s(screen, +1, gene) = -s(screen, -1, gene) exactly on all bidirectional tasks."""
        pred_df = pred_df.with_columns(pl.col("score").cast(pl.Float32))
        pos_sids = set(pred_df.filter(pl.col("direction") == 1)["screen_id"].unique().to_list())
        neg_sids = set(pred_df.filter(pl.col("direction") == -1)["screen_id"].unique().to_list())
        paired_sids = sorted(pos_sids & neg_sids)
        if not paired_sids:
            return pred_df

        paired_sub = pred_df.filter(pl.col("screen_id").is_in(paired_sids))
        unpaired_sub = pred_df.filter(~pl.col("screen_id").is_in(paired_sids))

        p_pos = paired_sub.filter(pl.col("direction") == 1).select(
            ["screen_id", "entrez_id", pl.col("score").alias("s_pos")]
        )
        p_neg = paired_sub.filter(pl.col("direction") == -1).select(
            ["screen_id", "entrez_id", pl.col("score").alias("s_neg")]
        )
        merged = p_pos.join(p_neg, on=["screen_id", "entrez_id"], how="full", coalesce=True)
        merged = merged.with_columns(
            (0.5 * (pl.col("s_pos").fill_null(-pl.col("s_neg")) - pl.col("s_neg").fill_null(-pl.col("s_pos"))))
            .cast(pl.Float32)
            .alias("s_anti")
        ).select(["screen_id", "entrez_id", "s_anti"])

        fixed_paired = (
            paired_sub.join(merged, on=["screen_id", "entrez_id"], how="left")
            .with_columns((pl.col("direction").cast(pl.Float32) * pl.col("s_anti")).cast(pl.Float32).alias("score"))
            .drop("s_anti")
        )
        return pl.concat([unpaired_sub, fixed_paired], how="vertical")


class StatisticalJudge:
    """Monotone stacker (fit on cal_fit) fusing the base rankers, SUMMER kNN and the rule-based gene features."""

    def __init__(self, fdr_alpha: float = 0.10) -> None:
        self.fdr_alpha = fdr_alpha
        self.platt_calibrator = LogisticRegression(C=1.0, max_iter=500, solver="lbfgs")
        self.feature_names: list[str] = []
        self.weights_summary: dict[str, float] = {}
        self.last_cal_fit_rows: int = 0
        self.last_cal_conf_null_rows: int = 0

    def fit_on_cal_2022_and_predict(
        self,
        X_all: np.ndarray,
        feature_names: list[str],
        nonneg_mask: list[bool],
        global_anchor_score: np.ndarray,
        screen_log_prior: np.ndarray,
        gt_df: pl.DataFrame,
        stage1_top200_boost: np.ndarray | None = None,
        cal_row_weights: np.ndarray | None = None,
        cal_fit_mask: np.ndarray | None = None,
        cal_conf_mask: np.ndarray | None = None,
    ) -> pl.DataFrame:
        """Fit monotone non-negative ranker + Platt head on cal_fit; conformal null scores from cal_conf.

        Round 5-A: cal_2022 is split by PMID into ``cal_fit`` (lsq_linear stacking weights and the
        Platt scaler are fit here) and ``cal_conf`` (only its non-hit rows form the split-conformal
        null bank; nothing is fit on it). Masks default to the deterministic split stored in
        screens_meta.parquet.

        Keeps differences in hit base rate between screens out of the pooled fit by enforcing non-negative bounds on
        within-screen standardized base rankers while calibrating global conformal scores via Platt scaling.
        """
        self.feature_names = list(feature_names)
        y_all = gt_df["is_hit"].cast(pl.Int32).to_numpy()
        if cal_fit_mask is None or cal_conf_mask is None:
            cal_fit_mask, cal_conf_mask = cal_fold_row_masks(gt_df)
        cal_fit_mask = np.asarray(cal_fit_mask, dtype=bool)
        cal_conf_mask = np.asarray(cal_conf_mask, dtype=bool)
        if bool(np.any(cal_fit_mask & cal_conf_mask)):
            raise ValueError("cal_fit and cal_conf row masks overlap")

        # Center target_z within each (screen_id, direction) task so ranker learns pure within-screen order
        tz_centered = (
            gt_df.select(
                (pl.col("target_z") - pl.col("target_z").mean().over(["screen_id", "direction"]))
                .fill_null(0.0)
                .cast(pl.Float32)
                .alias("tz_c")
            )["tz_c"]
            .to_numpy()
        )

        anchor_clipped = np.clip(np.nan_to_num(global_anchor_score, nan=0.0), -2.2, 2.2).astype(np.float64)

        cal_mask = cal_fit_mask
        X_cal = np.nan_to_num(X_all[cal_mask], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)
        y_cal = y_all[cal_mask]
        w_cal_full = (
            cal_row_weights[cal_mask].astype(np.float64)
            if cal_row_weights is not None
            else np.ones(len(y_cal), dtype=np.float64)
        )
        # Emphasize true hit ranking + tail magnitude on cal_fit
        target_cal = np.clip(tz_centered[cal_mask], -4.0, 6.0).astype(np.float64) + 2.0 * y_cal.astype(np.float64)
        target_cal -= float(np.mean(target_cal))

        pos_idx = np.nonzero(y_cal == 1)[0]
        neg_idx = np.nonzero(y_cal == 0)[0]
        rng = np.random.default_rng(42)
        if len(neg_idx) > 300_000:
            neg_keep = rng.choice(neg_idx, size=300_000, replace=False)
            fit_idx = np.concatenate([pos_idx, neg_keep])
        else:
            fit_idx = np.arange(len(y_cal))

        sqrt_w = np.sqrt(np.clip(w_cal_full[fit_idx], 0.1, 10.0))
        n_feat = X_cal.shape[1]
        l2_pen = math.sqrt(350.0)
        A_aug = np.vstack([X_cal[fit_idx] * sqrt_w[:, None], l2_pen * np.eye(n_feat, dtype=np.float64)])
        b_aug = np.concatenate([target_cal[fit_idx] * sqrt_w, np.zeros(n_feat, dtype=np.float64)])

        lb = np.array([0.0 if is_nn else -0.35 for is_nn in nonneg_mask], dtype=np.float64)
        ub = np.array([10.0 if is_nn else 0.35 for is_nn in nonneg_mask], dtype=np.float64)

        sol = lsq_linear(A_aug, b_aug, bounds=(lb, ub), lsmr_tol="auto")
        w_rank = sol.x.astype(np.float32)

        X_clean = np.nan_to_num(X_all, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        within_rank_score = X_clean @ w_rank
        if stage1_top200_boost is not None:
            within_rank_score = within_rank_score + stage1_top200_boost

        # Calibrate global score combining within-screen ranker + Stage-1 global anchor + screen base-rate prior
        P_all = np.column_stack(
            [
                within_rank_score.astype(np.float64),
                anchor_clipped,
                np.nan_to_num(screen_log_prior, nan=-3.8).astype(np.float64),
            ]
        )
        self.platt_calibrator.fit(P_all[cal_mask][fit_idx], y_cal[fit_idx])
        platt_w = self.platt_calibrator.coef_[0].copy()
        # Enforce strict monotonicity in within_rank_score and global_anchor_score
        platt_w[0] = max(float(platt_w[0]), 0.75)
        platt_w[1] = float(np.clip(platt_w[1], 0.0, 1.35))
        platt_w[2] = float(np.clip(platt_w[2], 0.0, 0.35))

        raw_hybrid = (P_all @ platt_w + float(self.platt_calibrator.intercept_[0])).astype(np.float32)

        for fname, wv in zip(self.feature_names, w_rank):
            self.weights_summary[fname] = float(wv)
        self.weights_summary["platt_within_rank_w"] = float(platt_w[0])
        self.weights_summary["platt_global_anchor_w"] = float(platt_w[1])
        self.weights_summary["platt_screen_prior_w"] = float(platt_w[2])

        base_df = pl.DataFrame(
            {
                "screen_id": gt_df["screen_id"].cast(pl.Int32),
                "direction": gt_df["direction"].cast(pl.Int8),
                "entrez_id": gt_df["entrez_id"].cast(pl.Int32),
                "score": raw_hybrid,
            }
        )

        # Enforce exact paired counterfactual antisymmetry (CSFC = 1.0, ATR = 0.0)
        anti_df = DirectionalityAndAssayVerifier.enforce_paired_antisymmetry(base_df)

        aligned = gt_df.select(["screen_id", "direction", "entrez_id", "regime", "is_hit"]).with_columns(
            pl.Series("_cal_conf", cal_conf_mask)
        ).join(anti_df, on=["screen_id", "direction", "entrez_id"], how="left")
        scores_final = aligned["score"].to_numpy()
        pvals, n_null = conformal_pvalues_from_cal_conf(
            scores_final, aligned["is_hit"].to_numpy(), aligned["_cal_conf"].to_numpy()
        )
        self.last_cal_fit_rows = int(cal_fit_mask.sum())
        self.last_cal_conf_null_rows = int(n_null)

        out_df = pl.DataFrame(
            {
                "screen_id": aligned["screen_id"].cast(pl.Int32),
                "direction": aligned["direction"].cast(pl.Int8),
                "entrez_id": aligned["entrez_id"].cast(pl.Int32),
                "score": scores_final.astype(np.float32),
                "conformal_pval": pvals,
            }
        ).with_columns(
            pl.col("conformal_pval")
            .map_batches(lambda s: pl.Series(compute_split_conformal_bh(s.to_numpy(), fdr_alpha=self.fdr_alpha)))
            .over(["screen_id", "direction"])
            .cast(pl.UInt8)
            .alias("pred_hit")
        )
        return validate_predictions_table(out_df)


class MechanisticFalsificationSwarm:
    """Holds the hybrid fusion components and the Stage-2 Top-200 listwise rerank."""

    def __init__(self, data_v2_dir: Path | None = None) -> None:
        self.data_v2_dir = data_v2_dir or DATA_V2_DIR
        self.proponent = PathwayProponent(self.data_v2_dir)
        self.critic = ExpressionAndParalogCritic(self.data_v2_dir)
        self.verifier = DirectionalityAndAssayVerifier()
        self.reranker = SlidingWindowPlackettLuceReranker(window_size=20, stride=10, n_passes=2)
        self.judge = StatisticalJudge(fdr_alpha=0.10)

    def run_stage2_listwise_and_swarm_on_top200(
        self,
        top200_df: pl.DataFrame,
        summer_df: pl.DataFrame,
        screens_meta_map: dict[int, dict[str, Any]],
    ) -> pl.DataFrame:
        """Run the 2-pass sliding-window Plackett-Luce rerank on the Top-200 with a fixed rule-based window utility."""
        joined = top200_df.join(
            summer_df.select(["screen_id", "direction", "entrez_id", pl.col("score").alias("summer_score")]),
            on=["screen_id", "direction", "entrez_id"],
            how="left",
        ).with_columns(pl.col("summer_score").fill_null(0.0))

        boost_rows: list[pl.DataFrame] = []
        for (sid_val, dir_val), grp in joined.group_by(["screen_id", "direction"], maintain_order=False):
            sid = int(sid_val)
            d = int(dir_val)
            eids = grp["entrez_id"].to_numpy()
            s1_scores = grp["score"].cast(pl.Float32).to_numpy()
            sum_scores = grp["summer_score"].cast(pl.Float32).to_numpy()
            meta = screens_meta_map.get(sid, {"screen_id": sid, "crispr_modality": "Knockout", "screen_type": ""})

            # Pathway prior (zero without curated cards) and rule-based gene features
            mech_signed = self.proponent.compute_signed_mechanism_score(sid, eids) * float(d)
            crit = self.critic.evaluate_biophysical_features(meta, d, eids)

            s1_std = max(float(np.std(s1_scores)), 1e-5)
            s1_z = (s1_scores - float(np.mean(s1_scores))) / s1_std
            sum_std = max(float(np.std(sum_scores)), 1e-5)
            sum_z = (sum_scores - float(np.mean(sum_scores))) / sum_std

            card = self.proponent.cards.get(sid)
            is_prodrug = bool(card and card.get("is_prodrug", False))
            w_sum = 0.75 if is_prodrug else 0.25

            # Fixed utility that orders genes inside each 20-gene comparison window
            window_utility = (
                (0.35 if is_prodrug else 1.0) * s1_z
                + w_sum * sum_z
                + 1.75 * mech_signed
                - 0.05 * crit["paralog_penalty"]
                - 0.15 * crit["silent_flag"]
                + 0.08 * crit["dark_genome_boost"]
            )

            def _mechanistic_window_comparator(idxs: list[int]) -> list[int]:
                return sorted(idxs, key=lambda idx: float(window_utility[idx]), reverse=True)

            pl_theta, _ = self.reranker.rerank_shortlist(s1_z, _mechanistic_window_comparator)
            # Monotone quantile-order grafting: permutes Stage-1 scores strictly within Top-200 ladder
            # By construction sum(pl_shift) == 0.0 and min(grafted) >= score(rank 201)
            s1_ladder_desc = np.sort(s1_scores)[::-1]
            pl_ranks = np.argsort(np.argsort(-pl_theta))
            s1_grafted = s1_ladder_desc[pl_ranks]
            pl_shift = 0.22 * (s1_grafted - s1_scores) / max(s1_std, 0.12)
            boost_rows.append(
                pl.DataFrame(
                    {
                        "screen_id": np.full(len(eids), sid, dtype=np.int32),
                        "direction": np.full(len(eids), d, dtype=np.int8),
                        "entrez_id": eids.astype(np.int32),
                        "swarm_boost": pl_shift.astype(np.float32),
                    }
                )
            )

        if not boost_rows:
            return pl.DataFrame(
                schema={"screen_id": pl.Int32, "direction": pl.Int8, "entrez_id": pl.Int32, "swarm_boost": pl.Float32}
            )
        return pl.concat(boost_rows, how="vertical")


def _within_task_zscore(df: pl.DataFrame, col: str, out_col: str) -> pl.DataFrame:
    return df.with_columns(
        (
            (pl.col(col) - pl.col(col).mean().over(["screen_id", "direction"]))
            / (pl.col(col).std().over(["screen_id", "direction"]).fill_null(1.0).clip(lower_bound=1e-6))
        )
        .fill_null(0.0)
        .cast(pl.Float32)
        .alias(out_col)
    )


def build_hybrid_predictions(
    data_v2_dir: Path | None = None,
    output_parquet: Path | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, float]]:
    """Fuse the set ranker, LightGBM, Ridge, hit prior, SUMMER kNN and rule-based gene features, fit on cal_2022 (Platt)."""
    d_v2 = data_v2_dir or DATA_V2_DIR
    gt_df = pl.read_parquet(d_v2 / "ground_truth.parquet")
    screens_meta = pl.read_parquet(d_v2 / "screens_meta.parquet")
    screens_map = {int(r["screen_id"]): r for r in screens_meta.to_dicts()}
    train_cells = set(
        screens_meta.filter(pl.col("split") == "train")["cell_line"].drop_nulls().to_list()
    )

    summer_df = pl.read_parquet(d_v2 / "predictions_rag" / "summer_knn.parquet")
    models_dir = d_v2 / "predictions_models"

    # Discover all available Stage-1 model prediction tables from @embed-data
    candidate_files = [
        ("v2_ens", models_dir / "vcrispr_v2_ensemble.parquet"),
        ("v2_nomod", models_dir / "vcrispr_v2_no_moddrop.parquet"),
        ("lgbm", models_dir / "b2_lgbm_multimodal.parquet"),
        ("ridge", models_dir / "b1_kronecker_ridge.parquet"),
        ("prior", models_dir / "b0_hit_prior.parquet"),
    ]

    merged = gt_df.select(
        ["screen_id", "direction", "entrez_id", "regime", "is_hit", "target_z", "fame_quartile"]
    ).join(
        summer_df.select(["screen_id", "direction", "entrez_id", pl.col("score").alias("s_summer")]),
        on=["screen_id", "direction", "entrez_id"],
        how="left",
    ).with_columns(pl.col("s_summer").fill_null(0.0))
    merged = _within_task_zscore(merged, "s_summer", "z_summer")

    feat_cols: list[str] = ["z_summer"]
    nonneg_mask: list[bool] = [True]
    raw_anchor_col = "s_summer"

    for short_name, pq_path in candidate_files:
        if pq_path.exists():
            # If v2_ens is present, skip v2_nomod ablation from hybrid features to keep ensemble clean
            if short_name == "v2_nomod" and (models_dir / "vcrispr_v2_ensemble.parquet").exists():
                continue
            mdf = pl.read_parquet(pq_path).select(
                ["screen_id", "direction", "entrez_id", pl.col("score").alias(f"s_{short_name}")]
            )
            merged = merged.join(mdf, on=["screen_id", "direction", "entrez_id"], how="left").with_columns(
                pl.col(f"s_{short_name}").fill_null(0.0)
            )
            merged = _within_task_zscore(merged, f"s_{short_name}", f"z_{short_name}")
            feat_cols.append(f"z_{short_name}")
            nonneg_mask.append(True)
            if short_name in ("v2_ens", "v2_nomod"):
                raw_anchor_col = f"s_{short_name}"
            elif raw_anchor_col == "s_summer" and short_name == "ridge":
                raw_anchor_col = "s_ridge"

    swarm = MechanisticFalsificationSwarm(d_v2)

    # Compute the pathway prior, the rule-based gene features and the empirical SUMMER screen base-rate prior
    from vcrispr.rag.summer_retriever import SummerBioGridRetriever

    ret = SummerBioGridRetriever(data_v2_dir=d_v2, use_disk_cache=True)
    unique_sids = sorted(merged["screen_id"].unique().to_list())
    _, priors_map = ret.score_screens_batch(unique_sids)

    n_rows = merged.height
    mech_feat = np.zeros(n_rows, dtype=np.float32)
    pan_ess_feat = np.zeros(n_rows, dtype=np.float32)
    paralog_feat = np.zeros(n_rows, dtype=np.float32)
    silent_feat = np.zeros(n_rows, dtype=np.float32)
    dark_feat = np.zeros(n_rows, dtype=np.float32)
    log_prior_arr = np.full(n_rows, -3.8, dtype=np.float32)
    ko_gate_arr = np.ones(n_rows, dtype=np.float32)
    prodrug_gate_arr = np.ones(n_rows, dtype=np.float32)
    cal_weights_arr = np.ones(n_rows, dtype=np.float32)

    merged_idx = merged.with_row_index("_row_i")
    for (sid_val, dir_val), grp in merged_idx.group_by(["screen_id", "direction"], maintain_order=False):
        sid = int(sid_val)
        d = int(dir_val)
        r_idx = grp["_row_i"].to_numpy()
        eids = grp["entrez_id"].to_numpy()
        meta = screens_map.get(sid, {"screen_id": sid, "crispr_modality": "Knockout", "screen_type": ""})

        mod_str = str(meta.get("crispr_modality", "Knockout"))
        is_lof = mod_str != "Activation"
        seen_cell = str(meta.get("cell_line", "")) in train_cells
        card = swarm.proponent.cards.get(sid)
        is_prodrug = bool(card and card.get("is_prodrug", False))

        # Modality and prodrug gates: down-weight LoF-trained linear priors on CRISPRa GoF and prodrug assays
        ko_gate_arr[r_idx] = 1.0 if is_lof else 0.35
        prodrug_gate_arr[r_idx] = 0.18 if is_prodrug else 1.0

        # Stratum-balanced cal_2022 weights (strictly metadata-based: balances unseen-cell & CRISPRa inside cal_2022)
        if not is_lof:
            cal_weights_arr[r_idx] = 6.0
        elif not seen_cell:
            cal_weights_arr[r_idx] = 3.5
        else:
            cal_weights_arr[r_idx] = 1.0

        pi_s = float(np.clip(priors_map.get(sid, 0.02), 0.002, 0.25))
        log_prior_arr[r_idx] = float(math.log(pi_s / (1.0 - pi_s)))

        mech_feat[r_idx] = swarm.proponent.compute_signed_mechanism_score(sid, eids) * float(d)
        crit_d = swarm.critic.evaluate_biophysical_features(meta, d, eids)
        pan_ess_feat[r_idx] = crit_d["pan_ess_signal"]
        paralog_feat[r_idx] = -crit_d["paralog_penalty"]
        silent_feat[r_idx] = -crit_d["silent_flag"]
        dark_feat[r_idx] = crit_d["dark_genome_boost"]

    # Compute signed directional co-hit synergy BEFORE modality/prodrug scaling (never rewards (-)*(-) anti-hits!)
    primary_z_col = "z_v2_ens" if "z_v2_ens" in merged.columns else (
        "z_v2_nomod" if "z_v2_nomod" in merged.columns else None
    )
    if primary_z_col is not None:
        zv = merged[primary_z_col].to_numpy()
        zs = merged["z_summer"].to_numpy()
        syn_signed = (
            np.sqrt(np.maximum(zv, 0.0) * np.maximum(zs, 0.0))
            - np.sqrt(np.maximum(-zv, 0.0) * np.maximum(-zs, 0.0))
        ).astype(np.float32)
        merged = merged.with_columns(pl.Series("synergy_v2_x_summer", syn_signed))

    # Apply the modality and prodrug gates (compensating CRISPRa GoF weight onto ModDrop v2_ens + SUMMER)
    gof_comp = (1.0 + 1.15 * (1.0 - ko_gate_arr)).astype(np.float32)
    sum_prodrug_comp = np.where(prodrug_gate_arr < 0.5, 4.5, gof_comp).astype(np.float32)
    gate_updates: list[pl.Expr] = [
        (pl.col("z_summer") * pl.Series(sum_prodrug_comp)).cast(pl.Float32).alias("z_summer")
    ]
    for c_name in ("z_ridge", "z_prior", "z_lgbm"):
        if c_name in merged.columns:
            gate_updates.append(
                (pl.col(c_name) * pl.Series(ko_gate_arr * prodrug_gate_arr)).cast(pl.Float32).alias(c_name)
            )
    for c_name in ("z_v2_ens", "z_v2_nomod"):
        if c_name in merged.columns:
            gate_updates.append(
                (pl.col(c_name) * pl.Series(gof_comp * prodrug_gate_arr)).cast(pl.Float32).alias(c_name)
            )
    merged = merged.with_columns(gate_updates)

    merged = merged.with_columns(
        pl.Series("proponent_mech_signed", mech_feat),
        pl.Series("critic_pan_ess_signal", pan_ess_feat),
        pl.Series("critic_paralog_neg_pen", paralog_feat),
        pl.Series("critic_silent_neg_pen", silent_feat),
        pl.Series("critic_dark_genome_boost", dark_feat),
    )
    feat_cols.extend(
        [
            "proponent_mech_signed",
            "critic_pan_ess_signal",
            "critic_paralog_neg_pen",
            "critic_silent_neg_pen",
            "critic_dark_genome_boost",
        ]
    )
    nonneg_mask.extend([True, False, True, True, True])

    if primary_z_col is not None:
        feat_cols.append("synergy_v2_x_summer")
        nonneg_mask.append(True)

    # Stage-2 sliding-window Plackett-Luce rerank boost on the Stage-1 Top-200 shortlist
    top200_path = d_v2 / "stage1_top200.parquet"
    if top200_path.exists():
        t200_raw = pl.read_parquet(top200_path)
        score_col = "score" if "score" in t200_raw.columns else (
            "stage1_score" if "stage1_score" in t200_raw.columns else t200_raw.columns[-1]
        )
        t200 = t200_raw.select(
            [
                pl.col("screen_id").cast(pl.Int32),
                pl.col("direction").cast(pl.Int8),
                pl.col("entrez_id").cast(pl.Int32),
                pl.col(score_col).cast(pl.Float32).alias("score"),
            ]
        )
        # Ensure cal_2022 and any missing tasks receive identical Top-200 Plackett-Luce treatment for conformal exchangeability
        covered_tasks = t200.select(["screen_id", "direction"]).unique()
        missing_top200 = (
            merged.join(covered_tasks, on=["screen_id", "direction"], how="anti")
            .sort(raw_anchor_col, descending=True)
            .group_by(["screen_id", "direction"], maintain_order=True)
            .head(200)
            .select(
                [
                    pl.col("screen_id").cast(pl.Int32),
                    pl.col("direction").cast(pl.Int8),
                    pl.col("entrez_id").cast(pl.Int32),
                    pl.col(raw_anchor_col).cast(pl.Float32).alias("score"),
                ]
            )
        )
        if missing_top200.height > 0:
            t200 = pl.concat([t200, missing_top200], how="vertical")
        boost_df = swarm.run_stage2_listwise_and_swarm_on_top200(t200, summer_df, screens_map)
        merged = merged.join(boost_df, on=["screen_id", "direction", "entrez_id"], how="left").with_columns(
            pl.col("swarm_boost").fill_null(0.0)
        )
        top200_boost_arr = (
            merged["swarm_boost"].cast(pl.Float32).to_numpy() + 1.35 * mech_feat
        ).astype(np.float32)
    else:
        top200_boost_arr = (1.35 * mech_feat).astype(np.float32)

    X_mat = merged.select(feat_cols).to_numpy()
    raw_anc = merged[raw_anchor_col].cast(pl.Float32).to_numpy()
    sum_anc = (0.18 * merged["s_summer"].cast(pl.Float32).to_numpy()).astype(np.float32)
    global_anchor = np.where(prodrug_gate_arr < 0.5, sum_anc, raw_anc).astype(np.float32)
    hybrid_df = swarm.judge.fit_on_cal_2022_and_predict(
        X_mat,
        feat_cols,
        nonneg_mask,
        global_anchor,
        log_prior_arr,
        gt_df,
        stage1_top200_boost=top200_boost_arr,
        cal_row_weights=cal_weights_arr,
    )

    out_path = output_parquet or (d_v2 / "predictions_rag" / "vcrispr_v2_summer_hybrid.parquet")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        hybrid_df.to_arrow(),
        out_path,
        compression="zstd",
        compression_level=9,
        use_dictionary=True,
    )

    _, reg_summary = evaluate_predictions(hybrid_df, gt_df)
    return hybrid_df, reg_summary, swarm.judge.weights_summary


SIMPLE_HYBRID_WEIGHT_GRID: tuple[float, ...] = tuple(round(0.05 * i, 2) for i in range(21))


def _mean_task_average_precision(
    scores: np.ndarray,
    is_hit: np.ndarray,
    task_codes: np.ndarray,
) -> float:
    """Macro-average of per-task average precision over tasks with at least one hit and one non-hit."""
    from sklearn.metrics import average_precision_score

    order = np.argsort(task_codes, kind="mergesort")
    tc = task_codes[order]
    s = scores[order]
    y = is_hit[order]
    bounds = np.flatnonzero(np.diff(tc)) + 1
    starts = np.concatenate([[0], bounds])
    ends = np.concatenate([bounds, [tc.size]])
    aps: list[float] = []
    for a, b in zip(starts, ends):
        yy = y[a:b]
        n_pos = int(yy.sum())
        if n_pos == 0 or n_pos == yy.size:
            continue
        aps.append(float(average_precision_score(yy, s[a:b])))
    return float(np.mean(aps)) if aps else float("nan")


def fit_simple_hybrid_weight(
    z_primary: np.ndarray,
    z_secondary: np.ndarray,
    is_hit: np.ndarray,
    task_codes: np.ndarray,
    cal_fit_mask: np.ndarray,
    grid: tuple[float, ...] = SIMPLE_HYBRID_WEIGHT_GRID,
) -> tuple[float, dict[float, float]]:
    """Select w in ``grid`` maximizing mean per-task AP of w*z_primary + (1-w)*z_secondary on cal_fit rows."""
    m = np.asarray(cal_fit_mask, dtype=bool)
    zp, zs, y, tc = z_primary[m], z_secondary[m], is_hit[m], task_codes[m]
    table: dict[float, float] = {}
    best_w, best_v = float(grid[0]), -np.inf
    for w in grid:
        v = _mean_task_average_precision(w * zp + (1.0 - w) * zs, y, tc)
        table[float(w)] = v
        if np.isfinite(v) and v > best_v + 1e-12:
            best_v, best_w = v, float(w)
    return best_w, table


def build_simple_hybrid_predictions(
    data_v2_dir: Path | None = None,
    output_parquet: Path | None = None,
    fdr_alpha: float = 0.10,
) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, Any]]:
    """Simple Hybrid ablation (run_id ``vcrispr_v2_simple_hybrid``).

    score = w * z(ModDrop ensemble) + (1 - w) * z(SUMMER kNN), with z = within-task z-score
    (per (screen_id, direction)). The single weight w is chosen on cal_fit only (mean per-task AP),
    there are no modality / prodrug gates and no stratum re-weighting, exact paired antisymmetry is
    enforced, and split-conformal p-values use cal_conf non-hit rows as the null bank.
    """
    d_v2 = data_v2_dir or DATA_V2_DIR
    gt_df = pl.read_parquet(d_v2 / "ground_truth.parquet")
    ens_df = pl.read_parquet(d_v2 / "predictions_models" / "vcrispr_v2_ensemble.parquet")
    summer_df = pl.read_parquet(d_v2 / "predictions_rag" / "summer_knn.parquet")

    keys = ["screen_id", "direction", "entrez_id"]
    merged = (
        gt_df.select([*keys, "regime", "is_hit"])
        .join(ens_df.select([*keys, pl.col("score").alias("s_ens")]), on=keys, how="left")
        .join(summer_df.select([*keys, pl.col("score").alias("s_summer")]), on=keys, how="left")
        .with_columns(pl.col("s_ens").fill_null(0.0), pl.col("s_summer").fill_null(0.0))
    )
    merged = _within_task_zscore(merged, "s_ens", "z_ens")
    merged = _within_task_zscore(merged, "s_summer", "z_summer")

    cal_fit_mask, cal_conf_mask = cal_fold_row_masks(merged, data_dir=d_v2)
    task_codes = (
        merged.select((pl.col("screen_id").cast(pl.Int64) * 4 + (pl.col("direction").cast(pl.Int64) + 1)).alias("t"))[
            "t"
        ].to_numpy()
    )
    z_ens = merged["z_ens"].to_numpy().astype(np.float64)
    z_sum = merged["z_summer"].to_numpy().astype(np.float64)
    y = merged["is_hit"].to_numpy().astype(np.int64)

    w_ens, grid_table = fit_simple_hybrid_weight(z_ens, z_sum, y, task_codes, cal_fit_mask)
    raw = (w_ens * z_ens + (1.0 - w_ens) * z_sum).astype(np.float32)

    base_df = pl.DataFrame(
        {
            "screen_id": merged["screen_id"].cast(pl.Int32),
            "direction": merged["direction"].cast(pl.Int8),
            "entrez_id": merged["entrez_id"].cast(pl.Int32),
            "score": raw,
        }
    )
    anti_df = DirectionalityAndAssayVerifier.enforce_paired_antisymmetry(base_df)
    aligned = merged.select([*keys, "is_hit"]).with_columns(pl.Series("_cal_conf", cal_conf_mask)).join(
        anti_df, on=keys, how="left"
    )
    scores_final = aligned["score"].to_numpy().astype(np.float32)
    pvals, n_null = conformal_pvalues_from_cal_conf(
        scores_final, aligned["is_hit"].to_numpy(), aligned["_cal_conf"].to_numpy()
    )
    out_df = pl.DataFrame(
        {
            "screen_id": aligned["screen_id"].cast(pl.Int32),
            "direction": aligned["direction"].cast(pl.Int8),
            "entrez_id": aligned["entrez_id"].cast(pl.Int32),
            "score": scores_final,
            "conformal_pval": pvals,
        }
    ).with_columns(
        pl.col("conformal_pval")
        .map_batches(lambda s: pl.Series(compute_split_conformal_bh(s.to_numpy(), fdr_alpha=fdr_alpha)))
        .over(["screen_id", "direction"])
        .cast(pl.UInt8)
        .alias("pred_hit")
    )
    out_df = validate_predictions_table(out_df)

    out_path = output_parquet or (d_v2 / "predictions_rag" / "vcrispr_v2_simple_hybrid.parquet")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(out_df.to_arrow(), out_path, compression="zstd", compression_level=9, use_dictionary=True)

    _, reg_summary = evaluate_predictions(out_df, gt_df)
    info = {
        "w_ensemble": float(w_ens),
        "w_summer": float(1.0 - w_ens),
        "cal_fit_mean_task_ap_by_w": {f"{k:.2f}": v for k, v in grid_table.items()},
        "cal_fit_rows": int(cal_fit_mask.sum()),
        "cal_conf_null_rows": int(n_null),
    }
    (d_v2 / "predictions_rag" / "simple_hybrid_telemetry.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return out_df, reg_summary, info
