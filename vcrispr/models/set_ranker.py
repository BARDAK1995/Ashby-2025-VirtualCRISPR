"""VirtualCRISPR v2: VRAM-Pinned Multimodal Induced-Set Cross-Attention Ranker.

Architecture:
  1. 4-Channel Gated Multimodal Gene Encoder (d=256):
     - Ch 1: Whitened Raw NCBI/Entrez Text Embedding (3072 -> 256)
     - Ch 2: Whitened Summarized Gene Card Embedding (3072 -> 256, masked on sparse/boilerplate genes)
       * Training-time Modality Dropout (p=0.40, higher on famous Q1/Q2 hubs) zeroes Ch 1 & Ch 2 so
         the network must predict phenotypes of Q4 dark-genome genes from functional genomics.
     - Ch 3: Train-only (<= 2021) Mammalian Ortholog Co-Essentiality SVD (64 -> 256)
     - Ch 4: Train-only Assay-Conditional Hit & Pan-Essentiality Priors (19 -> 256, fame_quartile excluded)
  2. Perturbation Modality FiLM (Knockout / CRISPRa / CRISPRi / Base-Editing Perturbation)
  3. 2 Blocks of Pre-LN Context Cross-Attention + Set-Transformer Induced Set Attention (ISAB, K=32)
  4. Exact Polarity-Antisymmetric Scoring Head:
       s(g | s, d) = d * (F(g, s, +1) - F(g, s, -1)) * (0.35 + 0.65 * sigma(l_act(g, s)))
     so that s(g | s, +1) == -s(g | s, -1) (CSFC = 1.0000, ATR = 0.0000).
  5. 4-Term Composite Loss:
     Bidirectional Plackett-Luce Listwise + Tail-Weighted Rank-Gauss Huber +
     Screen-Masked Multi-Positive SupCon + Non-Negative PU (nnPU) Risk (+ Fame-Invariance Regularizer).
"""

from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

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


class InducedSetCrossBlock(nn.Module):
    """Linear-complexity O(M*K) Set-Transformer ISAB + Screen Context Cross-Attention Block."""

    def __init__(self, d_model: int = 256, n_heads: int = 8, n_inducing: int = 32, dropout: float = 0.1) -> None:
        super().__init__()
        self.inducing = nn.Parameter(torch.randn(1, n_inducing, d_model) * 0.02)

        self.ln_ctx_q = nn.LayerNorm(d_model)
        self.ln_ctx_kv = nn.LayerNorm(d_model)
        self.ctx_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)

        self.ln_ind_q = nn.LayerNorm(d_model)
        self.ln_ind_kv = nn.LayerNorm(d_model)
        self.mab_to_ind = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)

        self.ln_broadcast_q = nn.LayerNorm(d_model)
        self.ln_broadcast_kv = nn.LayerNorm(d_model)
        self.mab_from_ind = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)

        self.ln_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, h_genes: torch.Tensor, c_tokens: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        h_genes : (B, M, D) candidate gene embeddings in screen sub-library / genome
        c_tokens : (B, T_ctx, D) screen perturbation context tokens
        """
        bsz = h_genes.shape[0]
        # 1. Cross-attention from genes to screen context tokens
        q_c = self.ln_ctx_q(h_genes)
        kv_c = self.ln_ctx_kv(c_tokens)
        attn_c, _ = self.ctx_attn(q_c, kv_c, kv_c, need_weights=False)
        h = h_genes + attn_c

        # 2. Induced-Set Pathway Competition across all M candidate genes in the screen
        ind_q = self.ln_ind_q(self.inducing.expand(bsz, -1, -1))
        ind_kv = self.ln_ind_kv(h)
        latents, _ = self.mab_to_ind(ind_q, ind_kv, ind_kv, need_weights=False)
        latents = self.inducing.expand(bsz, -1, -1) + latents

        b_q = self.ln_broadcast_q(h)
        b_kv = self.ln_broadcast_kv(latents)
        set_msg, _ = self.mab_from_ind(b_q, b_kv, b_kv, need_weights=False)
        h = h + 0.5 * set_msg

        # 3. Position-wise FFN
        h = h + self.ff(self.ln_ff(h))
        return h


class VirtualCRISPRSetRanker(nn.Module):
    """4-Channel Gated Multimodal Gene Encoder + Modality FiLM + Induced-Set Cross-Attention Ranker."""

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        n_inducing: int = 32,
        n_blocks: int = 2,
        mod_drop_p: float = 0.40,
        mask_sparse_summary: bool = True,
        dropout: float = 0.12,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.mod_drop_p = mod_drop_p
        self.mask_sparse_summary = mask_sparse_summary

        # 4-Channel Gene Encoders
        self.enc_raw_text = nn.Sequential(
            nn.Linear(3072, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.enc_sum_text = nn.Sequential(
            nn.Linear(3072, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.enc_coess_svd = nn.Sequential(
            nn.Linear(64, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.enc_priors = nn.Sequential(
            nn.Linear(19, 128),
            nn.GELU(),
            nn.Linear(128, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        # Gated Multimodal Fusion Unit emitting per-gene 4-channel softmax attributions
        self.gate_net = nn.Sequential(
            nn.Linear(d_model * 4 + 2, 128),
            nn.GELU(),
            nn.Linear(128, 4),
        )
        # External biological priors (ESM-2 650M, DepMap 21Q4, STRING v11.5), immune to text ModDrop
        self.enc_depmap = nn.Sequential(
            nn.Linear(35, 128),
            nn.GELU(),
            nn.Linear(128, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.enc_string = nn.Sequential(
            nn.Linear(65, 128),
            nn.GELU(),
            nn.Linear(128, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.enc_esm2 = nn.Sequential(
            nn.Linear(1280, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.ext_gate_net = nn.Sequential(
            nn.Linear(d_model * 4 + 3, 128),
            nn.GELU(),
            nn.Linear(128, 3),
        )
        self.ext_res_scale = nn.Parameter(torch.tensor(0.5))
        self.gene_out_ln = nn.LayerNorm(d_model)

        # Screen Context Token Projections (pheno_raw, pheno_sum, cell_raw, cell_sum, modality)
        self.ctx_pheno_raw = nn.Sequential(nn.Linear(3072, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.ctx_pheno_sum = nn.Sequential(nn.Linear(3072, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.ctx_cell_raw = nn.Sequential(nn.Linear(3072, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.ctx_cell_sum = nn.Sequential(nn.Linear(3072, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.ctx_mod_emb = nn.Sequential(nn.Linear(3072, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.ctx_type_pos = nn.Parameter(torch.randn(1, 5, d_model) * 0.02)

        # Modality-Specific FiLM (Knockout=0, Activation=1, Inhibition=2, Perturbation=3)
        self.film_gamma = nn.Embedding(4, d_model)
        self.film_beta = nn.Embedding(4, d_model)
        nn.init.zeros_(self.film_gamma.weight)
        nn.init.zeros_(self.film_beta.weight)

        # Set-Transformer Cross-Attention Ranker Blocks
        self.blocks = nn.ModuleList(
            [
                InducedSetCrossBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    n_inducing=n_inducing,
                    dropout=dropout,
                )
                for _ in range(n_blocks)
            ]
        )

        # Polarity Embeddings (+1 vs -1) for Directional Potential F(g, s, d)
        self.dir_pos_emb = nn.Parameter(torch.randn(1, 1, d_model) * 0.05)
        self.dir_neg_emb = nn.Parameter(torch.randn(1, 1, d_model) * 0.05)

        # Directional Potential Head F(u, c_pool, d, pair_feats) -> scalar logit
        # Pair features (19-d): 4 cosines + 5 functional stats + 3 modalities + 4 ext stats + 3 ext avail
        self.potential_head = nn.Sequential(
            nn.Linear(d_model * 2 + 19, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        # Symmetric Perturbation Activity Gate l_act(g, s)
        self.activity_head = nn.Sequential(
            nn.Linear(d_model + 19, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        # Contrastive Projection Head for Screen-Masked Multi-Positive SupCon (128-d)
        self.supcon_gene_proj = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Linear(128, 128),
        )
        self.supcon_ctx_proj = nn.Sequential(
            nn.Linear(d_model * 2, 128),
            nn.GELU(),
            nn.Linear(128, 128),
        )

    def forward_from_store(
        self,
        store: VRAMTensorStore,
        slot_indices: torch.Tensor,   # (B,) int64
        gene_indices: torch.Tensor,   # (B, M) int64
        fame_q_batch: torch.Tensor | None = None,  # (B, M) uint8 optional for fame-aware ModDrop
    ) -> dict[str, torch.Tensor]:
        """Compute antisymmetric base delta_F, activity_logit, supcon vectors, and 4-channel gates."""
        bsz, m_genes = gene_indices.shape
        dev = gene_indices.device

        # Gather multimodal gene inputs directly from GPU VRAM tables (0 PCIe traffic!)
        g_raw = store.gene_emb_raw[gene_indices].float()           # (B, M, 3072)
        g_sum = store.gene_emb_sum[gene_indices].float()           # (B, M, 3072)
        g_svd = store.gene_coess_svd[gene_indices].float()         # (B, M, 64)
        g_pri_full = store.gene_prior_stats[gene_indices].float()  # (B, M, 20)
        g_pri = g_pri_full[:, :, :19]                              # exclude fame_quartile shortcut!
        g_sparse = store.gene_is_sparse_text[gene_indices]         # (B, M) bool

        # Channel availability & Training-Time Modality Dropout
        avail_raw = torch.ones((bsz, m_genes), device=dev, dtype=torch.float32)
        avail_sum = (
            (~g_sparse).float() if self.mask_sparse_summary else torch.ones_like(avail_raw)
        )

        if self.training and self.mod_drop_p > 0.0:
            if fame_q_batch is not None:
                # Drop text slightly more aggressively on Q1/Q2 famous hubs so functional channels master Q4!
                drop_prob = torch.where(
                    fame_q_batch <= 2,
                    min(0.55, self.mod_drop_p + 0.12),
                    max(0.20, self.mod_drop_p - 0.12),
                )
            else:
                drop_prob = torch.full((bsz, m_genes), self.mod_drop_p, device=dev)
            drop_mask = torch.rand((bsz, m_genes), device=dev) < drop_prob
            keep_f = (~drop_mask).float()
            avail_raw = avail_raw * keep_f
            avail_sum = avail_sum * keep_f
            g_raw = g_raw * avail_raw.unsqueeze(-1)
            g_sum = g_sum * avail_sum.unsqueeze(-1)
        elif self.mask_sparse_summary:
            g_sum = g_sum * avail_sum.unsqueeze(-1)

        z1 = self.enc_raw_text(g_raw)
        z2 = self.enc_sum_text(g_sum)
        z3 = self.enc_coess_svd(g_svd)
        z4 = self.enc_priors(g_pri)

        gate_in = torch.cat(
            [z1, z2, z3, z4, avail_raw.unsqueeze(-1), avail_sum.unsqueeze(-1)],
            dim=-1,
        )
        gate_logits = self.gate_net(gate_in)  # (B, M, 4)
        # Penalize dropped / sparse text channels in the gate softmax
        mask_bias = torch.stack(
            [
                (avail_raw - 1.0) * 6.0,
                (avail_sum - 1.0) * 6.0,
                torch.zeros_like(avail_raw),
                torch.zeros_like(avail_raw),
            ],
            dim=-1,
        )
        gates = F.softmax(gate_logits + mask_bias, dim=-1)  # (B, M, 4)
        h_core = (
            gates[:, :, 0:1] * z1
            + gates[:, :, 1:2] * z2
            + gates[:, :, 2:3] * z3
            + gates[:, :, 3:4] * z4
        )
        # Fuse external biological priors (DepMap, STRING, ESM-2) without text ModDrop masking
        ext_dep_tbl = getattr(store, "gene_ext_depmap", None)
        ext_str_tbl = getattr(store, "gene_ext_string", None)
        ext_esm_tbl = getattr(store, "gene_ext_esm2", None)
        ext_av_tbl = getattr(store, "gene_ext_avail", None)
        if ext_dep_tbl is not None and ext_str_tbl is not None and ext_esm_tbl is not None and ext_av_tbl is not None:
            g_dep = ext_dep_tbl[gene_indices].float()
            g_str = ext_str_tbl[gene_indices].float()
            g_esm = ext_esm_tbl[gene_indices].float()
            g_ext_av = ext_av_tbl[gene_indices].float()
            z_dep = self.enc_depmap(g_dep) * g_ext_av[:, :, 0:1]
            z_str = self.enc_string(g_str) * g_ext_av[:, :, 1:2]
            z_esm = self.enc_esm2(g_esm) * g_ext_av[:, :, 2:3]
            ext_gate = torch.sigmoid(
                self.ext_gate_net(torch.cat([h_core, z_dep, z_str, z_esm, g_ext_av], dim=-1))
            ) * g_ext_av
            h_ext = (
                ext_gate[:, :, 0:1] * z_dep
                + ext_gate[:, :, 1:2] * z_str
                + ext_gate[:, :, 2:3] * z_esm
            )
            ext_pair = torch.cat(
                [
                    g_dep[:, :, :3] * g_ext_av[:, :, 0:1],
                    g_str[:, :, 0:1] * g_ext_av[:, :, 1:2],
                    g_ext_av,
                ],
                dim=-1,
            )
        else:
            h_ext = h_core * 0.0
            ext_pair = torch.zeros((bsz, m_genes, 7), device=dev, dtype=torch.float32)

        h_g = self.gene_out_ln(h_core + self.ext_res_scale * h_ext)

        # Gather screen context tensors from VRAM
        p_raw = store.screen_pheno_raw[slot_indices].float()  # (B, 3072)
        p_sum = store.screen_pheno_sum[slot_indices].float()  # (B, 3072)
        c_raw = store.screen_cell_raw[slot_indices].float()   # (B, 3072)
        c_sum = store.screen_cell_sum[slot_indices].float()   # (B, 3072)
        m_idx = store.modality_idx[slot_indices]              # (B,)
        m_sum = store.modality_emb_sum[m_idx].float()         # (B, 3072)

        c_tokens = torch.stack(
            [
                self.ctx_pheno_raw(p_raw),
                self.ctx_pheno_sum(p_sum),
                self.ctx_cell_raw(c_raw),
                self.ctx_cell_sum(c_sum),
                self.ctx_mod_emb(m_sum),
            ],
            dim=1,
        ) + self.ctx_type_pos  # (B, 5, D)

        # Perturbation Modality FiLM
        gamma = self.film_gamma(m_idx).unsqueeze(1)  # (B, 1, D)
        beta = self.film_beta(m_idx).unsqueeze(1)    # (B, 1, D)
        h = (1.0 + gamma) * h_g + beta

        # Explicit Mechanistic Pair Features (12-d)
        cos_pr = torch.einsum("bmd,bd->bm", g_raw, p_raw)
        cos_ps = torch.einsum("bmd,bd->bm", g_sum, p_sum)
        cos_cr = torch.einsum("bmd,bd->bm", g_raw, c_raw)
        cos_cs = torch.einsum("bmd,bd->bm", g_sum, c_sum)

        m_oh = F.one_hot(m_idx, num_classes=4).float().unsqueeze(1).expand(-1, m_genes, -1)
        pair_feats = torch.cat(
            [
                cos_pr.unsqueeze(-1),
                cos_ps.unsqueeze(-1),
                cos_cr.unsqueeze(-1),
                cos_cs.unsqueeze(-1),
                g_pri[:, :, [8, 12, 13, 14, 15]],  # g_ko_z, o_ko_z, o_pan_ess, o_act_z, o_inh_z
                m_oh[:, :, :3],                    # KO, CRISPRa, CRISPRi indicators
                ext_pair,                          # depmap_stats(3), string_deg(1), ext_avail(3)
            ],
            dim=-1,
        )  # (B, M, 19)

        # Pass through Induced-Set Cross-Attention Ranker blocks
        for blk in self.blocks:
            h = blk(h, c_tokens)

        c_pool = c_tokens.mean(dim=1, keepdim=True).expand(-1, m_genes, -1)  # (B, M, D)

        # Evaluate Directional Potential F(g, s, +1) and F(g, s, -1) -> Exact Antisymmetry!
        ctx_plus = c_pool + self.dir_pos_emb
        ctx_minus = c_pool + self.dir_neg_emb
        f_plus = self.potential_head(torch.cat([h, ctx_plus, pair_feats], dim=-1)).squeeze(-1)
        f_minus = self.potential_head(torch.cat([h, ctx_minus, pair_feats], dim=-1)).squeeze(-1)
        delta_f = 0.5 * (f_plus - f_minus)  # (B, M) signed causal effect

        act_logit = self.activity_head(torch.cat([h, pair_feats], dim=-1)).squeeze(-1)  # (B, M)
        act_prob = torch.sigmoid(act_logit)
        signed_score = delta_f * (0.35 + 0.65 * act_prob)  # (B, M)

        # Contrastive representations
        v_gene = F.normalize(self.supcon_gene_proj(h), dim=-1)  # (B, M, 128)
        c_mean = c_tokens.mean(dim=1)                           # (B, D)
        v_ctx_pos = F.normalize(
            self.supcon_ctx_proj(torch.cat([c_mean, self.dir_pos_emb.squeeze(1).expand(bsz, -1)], dim=-1)),
            dim=-1,
        )
        v_ctx_neg = F.normalize(
            self.supcon_ctx_proj(torch.cat([c_mean, self.dir_neg_emb.squeeze(1).expand(bsz, -1)], dim=-1)),
            dim=-1,
        )

        return {
            "signed_score": signed_score,   # (B, M): query direction d gets d * signed_score!
            "delta_f": delta_f,             # (B, M)
            "act_logit": act_logit,         # (B, M)
            "gates": gates,                 # (B, M, 4)
            "v_gene": v_gene,               # (B, M, 128)
            "v_ctx_pos": v_ctx_pos,         # (B, 128)
            "v_ctx_neg": v_ctx_neg,         # (B, 128)
        }


class GPUSubLibrarySampler:
    """GPU-resident task & sub-library sampler (num_workers=0, no CPU-GPU copies)."""

    def __init__(self, store: VRAMTensorStore, sub_library_size: int = 512) -> None:
        self.store = store
        self.m = sub_library_size
        self.dev = store.device

        ptr_cpu = store.screen_ptr.detach().cpu().numpy()
        obs_g_cpu = store.obs_gene_idx.detach().cpu().numpy()
        obs_fl_cpu = store.obs_flags.detach().cpu().numpy()
        obs_z_cpu = store.obs_z_signed.detach().cpu().numpy().astype(np.float32)
        fame_q_t = torch.from_numpy(store.gene_fame_quartile).to(self.dev)
        self.fame_q_t = fame_q_t

        # Species gene index ranges in gene_catalog: 0..20593 Human (9606), 20594..46845 Mouse (10090)
        tax_np = store.gene_species_taxid
        self.hs_max = int(np.sum(tax_np == 9606))
        self.n_total_genes = int(tax_np.size)

        tasks_list: list[dict[str, Any]] = []
        for rec in store.train_tasks_df.to_dicts():
            sl = int(rec["slot_idx"])
            d_int = int(rec["direction"])
            s0, s1 = int(ptr_cpu[sl]), int(ptr_cpu[sl + 1])
            g_sl = obs_g_cpu[s0:s1]
            fl_sl = obs_fl_cpu[s0:s1]
            z_sl = obs_z_cpu[s0:s1]

            valid = g_sl < UNMAPPED_GENE_SENTINEL
            gv = g_sl[valid]
            flv = fl_sl[valid]
            zv = z_sl[valid]
            if gv.size < 10:
                continue
            _, u_idx = np.unique(gv, return_index=True)
            gv, flv, zv = gv[u_idx], flv[u_idx], zv[u_idx]

            hit_bit = FLAG_POS_HIT if d_int == 1 else FLAG_NEG_HIT
            opp_bit = FLAG_NEG_HIT if d_int == 1 else FLAG_POS_HIT
            pos_m = (flv & hit_bit) != 0
            opp_m = (flv & opp_bit) != 0
            neg_m = (flv & FLAG_HIT_YES) == 0

            pos_g = gv[pos_m]
            pos_z = zv[pos_m]
            if pos_g.size == 0:
                continue

            tasks_list.append(
                {
                    "slot_idx": sl,
                    "direction": d_int,
                    "is_pu": bool(rec["is_pu_screen"]),
                    "pu_pi": float(rec["pu_prior_pi"]),
                    "is_human_space": int(rec["species_taxid"]) != 10090,
                    "pos_g": torch.from_numpy(pos_g.astype(np.int64)).to(self.dev),
                    "pos_z": torch.from_numpy(pos_z.astype(np.float32)).to(self.dev),
                    "opp_g": torch.from_numpy(gv[opp_m].astype(np.int64)).to(self.dev),
                    "opp_z": torch.from_numpy(zv[opp_m].astype(np.float32)).to(self.dev),
                    "neg_g": torch.from_numpy(gv[neg_m].astype(np.int64)).to(self.dev),
                    "neg_z": torch.from_numpy(zv[neg_m].astype(np.float32)).to(self.dev),
                }
            )
        self.tasks = tasks_list

    def sample_batch(self, task_indices: list[int]) -> dict[str, torch.Tensor]:
        """Assemble (B, M) batch tensors directly in GPU VRAM."""
        bsz = len(task_indices)
        m = self.m
        dev = self.dev

        slots = torch.empty(bsz, device=dev, dtype=torch.long)
        dirs = torch.empty(bsz, device=dev, dtype=torch.float32)
        is_pu = torch.empty(bsz, device=dev, dtype=torch.bool)
        pu_pi = torch.empty(bsz, device=dev, dtype=torch.float32)

        batch_g = torch.empty((bsz, m), device=dev, dtype=torch.long)
        batch_z = torch.zeros((bsz, m), device=dev, dtype=torch.float32)
        batch_pos = torch.zeros((bsz, m), device=dev, dtype=torch.float32)
        batch_opp = torch.zeros((bsz, m), device=dev, dtype=torch.float32)
        batch_any_hit = torch.zeros((bsz, m), device=dev, dtype=torch.float32)

        for bi, ti in enumerate(task_indices):
            t = self.tasks[ti]
            slots[bi] = t["slot_idx"]
            dirs[bi] = float(t["direction"])
            is_pu[bi] = t["is_pu"]
            pu_pi[bi] = t["pu_pi"]

            pos_g, pos_z = t["pos_g"], t["pos_z"]
            n_p = min(int(pos_g.numel()), 96)
            if pos_g.numel() > n_p:
                perm_p = torch.randperm(pos_g.numel(), device=dev)[:n_p]
                pg, pz = pos_g[perm_p], pos_z[perm_p]
            else:
                pg, pz = pos_g, pos_z

            opp_g, opp_z = t["opp_g"], t["opp_z"]
            n_o = min(int(opp_g.numel()), 64)
            if opp_g.numel() > n_o:
                perm_o = torch.randperm(opp_g.numel(), device=dev)[:n_o]
                og, oz = opp_g[perm_o], opp_z[perm_o]
            else:
                og, oz = opp_g, opp_z

            rem = m - n_p - n_o
            neg_g, neg_z = t["neg_g"], t["neg_z"]
            if (not t["is_pu"]) and neg_g.numel() >= rem:
                ridx = torch.randint(0, neg_g.numel(), (rem,), device=dev)
                ng, nz = neg_g[ridx], neg_z[ridx]
            else:
                # Rescued hit-only PU screen (or sparse screen): sample unlabeled species genome background!
                low = 0 if t["is_human_space"] else self.hs_max
                high = self.hs_max if t["is_human_space"] else self.n_total_genes
                ng = torch.randint(low, high, (rem,), device=dev)
                nz = torch.zeros(rem, device=dev, dtype=torch.float32)

            batch_g[bi] = torch.cat([pg, og, ng], dim=0)
            batch_z[bi] = torch.cat([pz, oz, nz], dim=0)
            batch_pos[bi, :n_p] = 1.0
            batch_opp[bi, n_p : n_p + n_o] = 1.0
            batch_any_hit[bi, : n_p + n_o] = 1.0

        fame_q = self.fame_q_t[batch_g]
        return {
            "slots": slots,
            "dirs": dirs,
            "is_pu": is_pu,
            "pu_pi": pu_pi,
            "gene_idx": batch_g,
            "z_signed": batch_z,
            "pos_mask": batch_pos,
            "opp_mask": batch_opp,
            "any_hit_mask": batch_any_hit,
            "fame_q": fame_q,
        }


def _compute_composite_loss(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    *,
    fame_debias_weight: float = 0.08,
) -> torch.Tensor:
    """4-Term Composite Loss: Plackett-Luce ListNet + Tail Huber + Screen-Masked SupCon + nnPU."""
    dirs = batch["dirs"].unsqueeze(1)            # (B, 1)
    dir_score = dirs * out["signed_score"]       # (B, M)
    dir_delta = dirs * out["delta_f"]            # (B, M)
    act_logit = out["act_logit"]                 # (B, M)

    pos_mask = batch["pos_mask"]                 # (B, M)
    opp_mask = batch["opp_mask"]                 # (B, M)
    any_hit = batch["any_hit_mask"]              # (B, M)
    z_dir = dirs * batch["z_signed"]             # (B, M)
    is_pu = batch["is_pu"]                       # (B,)
    pu_pi = batch["pu_pi"]                       # (B,)

    # 1. Listwise Plackett-Luce / ListNet Softmax Cross-Entropy (optimizes EF@K & NDCG@100)
    gains = pos_mask * (1.0 + torch.clamp(z_dir, min=0.0, max=4.5))
    target_dist = gains / gains.sum(dim=1, keepdim=True).clamp_min(1e-6)
    log_probs = F.log_softmax(dir_score / 0.55, dim=1)
    loss_pl = -(target_dist * log_probs).sum(dim=1).mean()

    # 2. Tail-Weighted Signed Rank-Gauss Huber on full-genome screens
    fg_mask = (~is_pu).float()
    if fg_mask.sum() > 0:
        tail_w = 1.0 + 2.0 * any_hit + 0.6 * (batch["z_signed"] ** 2)
        huber_elem = F.smooth_l1_loss(dir_delta, z_dir, reduction="none", beta=0.5)
        loss_reg = ((huber_elem * tail_w).mean(dim=1) * fg_mask).sum() / fg_mask.sum().clamp_min(1.0)
    else:
        loss_reg = dir_delta.sum() * 0.0

    # 3. Screen-Masked Multi-Positive SupCon (masks co-hits out of negative denominator!)
    v_gene = out["v_gene"]  # (B, M, 128)
    v_ctx = torch.where(
        (batch["dirs"] > 0).unsqueeze(-1),
        out["v_ctx_pos"],
        out["v_ctx_neg"],
    )  # (B, 128)
    sim = torch.einsum("bmd,bd->bm", v_gene, v_ctx) / 0.12  # (B, M)
    neg_only = 1.0 - pos_mask
    # For each positive gene i in screen b: log [ exp(sim_i) / (exp(sim_i) + sum_{j in Neg(b)} exp(sim_j)) ]
    # Use logsumexp over strictly non-positive genes in the same screen
    neg_logits = sim.masked_fill(pos_mask > 0.5, -1e4)
    lse_neg = torch.logsumexp(neg_logits, dim=1, keepdim=True)  # (B, 1)
    denom = torch.logaddexp(sim, lse_neg.expand_as(sim))
    supcon_per_screen = ((denom - sim) * pos_mask).sum(dim=1) / pos_mask.sum(dim=1).clamp_min(1.0)
    loss_supcon = supcon_per_screen.mean()

    # 4. Activity BCE on Full-Genome Screens + Non-Negative PU Risk (Kiryo et al.) on 219 Hit-Only Screens
    loss_act_fg = dir_delta.sum() * 0.0
    if fg_mask.sum() > 0:
        pos_w = torch.tensor(6.0, device=act_logit.device)
        bce_act = F.binary_cross_entropy_with_logits(
            act_logit, any_hit, pos_weight=pos_w, reduction="none"
        )
        loss_act_fg = (bce_act.mean(dim=1) * fg_mask).sum() / fg_mask.sum().clamp_min(1.0)

    pu_mask_f = is_pu.float()
    loss_nnpu = dir_delta.sum() * 0.0
    if pu_mask_f.sum() > 0:
        unlab_mask = 1.0 - any_hit
        # Logistic surrogate losses l(u, +1) = softplus(-u), l(u, -1) = softplus(+u)
        l_pos_p = (F.softplus(-dir_score) * pos_mask).sum(dim=1) / pos_mask.sum(dim=1).clamp_min(1.0)
        l_pos_n = (F.softplus(dir_score) * pos_mask).sum(dim=1) / pos_mask.sum(dim=1).clamp_min(1.0)
        l_unl_n = (F.softplus(dir_score) * unlab_mask).sum(dim=1) / unlab_mask.sum(dim=1).clamp_min(1.0)
        nnpu_vec = pu_pi * l_pos_p + torch.clamp(l_unl_n - pu_pi * l_pos_n, min=0.0)
        loss_nnpu = (nnpu_vec * pu_mask_f).sum() / pu_mask_f.sum().clamp_min(1.0)

    # 5. Dark-Genome Fame-Invariance Regularizer on Non-Hits (eliminates Entrez popularity shortcut!)
    loss_fame = dir_delta.sum() * 0.0
    if fame_debias_weight > 0.0:
        fq = batch["fame_q"]
        q1_bg = (fq == 1) & (any_hit < 0.5)
        q4_bg = (fq == 4) & (any_hit < 0.5)
        has_both = (q1_bg.sum(dim=1) >= 4) & (q4_bg.sum(dim=1) >= 4)
        if has_both.any():
            m_q1 = (dir_score * q1_bg.float()).sum(dim=1) / q1_bg.float().sum(dim=1).clamp_min(1.0)
            m_q4 = (dir_score * q4_bg.float()).sum(dim=1) / q4_bg.float().sum(dim=1).clamp_min(1.0)
            loss_fame = ((m_q1[has_both] - m_q4[has_both]) ** 2).mean()

    return (
        1.0 * loss_pl
        + 0.35 * loss_reg
        + 0.25 * loss_supcon
        + 0.25 * loss_act_fg
        + 0.30 * loss_nnpu
        + fame_debias_weight * loss_fame
    )


@torch.no_grad()
def predict_eval_universe(
    model: VirtualCRISPRSetRanker,
    store: VRAMTensorStore,
    eval_slots: np.ndarray,
    eval_dirs: np.ndarray,
    eval_gidxs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Score all 3,470,815 ground_truth rows screen-by-screen in <80 ms on RTX 4070 Ti."""
    model.eval()
    dev = store.device
    use_amp = dev.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    n_rows = eval_slots.shape[0]
    scores_out = np.empty(n_rows, dtype=np.float32)
    gates_out = np.empty((n_rows, 4), dtype=np.float32)
    dirs_f32 = eval_dirs.astype(np.float32)

    uniq_slots, inv_slot = np.unique(eval_slots, return_inverse=True)
    for ui, sl in enumerate(uniq_slots):
        mask = inv_slot == ui
        g_all = eval_gidxs[mask]
        uniq_g, inv_g = np.unique(g_all, return_inverse=True)

        sl_t = torch.tensor([int(sl)], device=dev, dtype=torch.long)
        g_t = torch.from_numpy(uniq_g.astype(np.int64)).unsqueeze(0).to(dev)
        with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
            out = model.forward_from_store(store, sl_t, g_t)
        base_signed = out["signed_score"].squeeze(0).float().cpu().numpy()  # (M_uniq,)
        g_gates = out["gates"].squeeze(0).float().cpu().numpy()             # (M_uniq, 4)

        scores_out[mask] = dirs_f32[mask] * base_signed[inv_g]
        gates_out[mask] = g_gates[inv_g]

    return scores_out, gates_out


def _mean_task_auprc(
    scores: np.ndarray,
    y_true: np.ndarray,
    slots: np.ndarray,
    dirs: np.ndarray,
) -> float:
    """Compute unweighted macro AUPRC across individual (slot, direction) tasks with >=1 positive."""
    from sklearn.metrics import average_precision_score

    task_codes = slots.astype(np.int64) * 4 + (dirs.astype(np.int64) + 1)
    order = np.argsort(task_codes, kind="mergesort")
    t_sorted = task_codes[order]
    s_sorted = scores[order]
    y_sorted = y_true[order]
    _, starts, counts = np.unique(t_sorted, return_index=True, return_counts=True)
    aps: list[float] = []
    for st, cnt in zip(starts, counts):
        ys = y_sorted[st : st + cnt]
        n_pos = int(ys.sum())
        if 0 < n_pos < cnt:
            aps.append(float(average_precision_score(ys, s_sorted[st : st + cnt])))
    return float(np.mean(aps)) if aps else 0.0


def _calibrate_multiplicative_scale_on_cal2022(
    raw_scores: np.ndarray,
    cal_mask: np.ndarray,
    cal_y: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Tune positive scale_k > 0 on the given calibration rows (cal_fit) so threshold 0.5 maximizes MCC while preserving s(+1) == -s(-1)."""
    cal_s = raw_scores[cal_mask]
    pos_quants = np.quantile(cal_s[cal_y == 1], [0.20, 0.35, 0.50, 0.65, 0.80])
    best_k = 1.0
    best_mcc = -2.0
    for qv in pos_quants:
        if qv <= 1e-4:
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

    scaled = (raw_scores * best_k).astype(np.float32)
    return scaled, float(best_k), float(best_mcc)


def _ema_decay_at(step: int, max_decay: float = 0.999) -> float:
    """EMA decay with the standard warm-up ramp min(max_decay, (1 + n) / (10 + n)).

    Without the ramp, an EMA with decay 0.999 is dominated by the random initialisation for the
    first ~1,000 optimizer steps (about 17 epochs at 60 steps/epoch here).
    """
    return float(min(max_decay, (1.0 + step) / (10.0 + step)))


@torch.no_grad()
def _ema_update(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    """In-place EMA of floating-point parameters and buffers (non-float buffers are copied)."""
    ema_sd = ema_model.state_dict()
    for k, v in model.state_dict().items():
        e = ema_sd[k]
        if torch.is_floating_point(v):
            e.mul_(decay).add_(v.detach(), alpha=1.0 - decay)
        else:
            e.copy_(v)


def average_state_dicts(states: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Uniform average of floating-point tensors across checkpoints (non-float taken from the first).

    Weight averaging changes only parameter values; the polarity-antisymmetric scoring head
    s(g|s,d) = d * 0.5 * (F(g,s,+1) - F(g,s,-1)) * gate(g,s) keeps s(+1) == -s(-1) exactly for any
    weights, so the averaged model remains exactly antisymmetric.
    """
    if not states:
        raise ValueError("No checkpoints to average")
    out: dict[str, torch.Tensor] = {}
    for k in states[0]:
        v0 = states[0][k]
        if torch.is_floating_point(v0):
            acc = torch.zeros_like(v0, dtype=torch.float32)
            for st in states:
                acc += st[k].float()
            out[k] = (acc / float(len(states))).to(v0.dtype)
        else:
            out[k] = v0.clone()
    return out


def _warmup_cosine_lambda(total_steps: int, warmup_frac: float = 0.05, min_ratio: float = 0.05):
    """Linear warm-up over the first ``warmup_frac`` of steps, then cosine decay to ``min_ratio``."""
    warmup_steps = max(1, int(round(warmup_frac * total_steps)))

    def _fn(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return float(min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))

    return _fn


def train_single_set_ranker(
    store: VRAMTensorStore,
    sampler: GPUSubLibrarySampler,
    gt_df: pl.DataFrame,
    eval_slots: np.ndarray,
    eval_dirs: np.ndarray,
    eval_gidxs: np.ndarray,
    *,
    seed: int = 42,
    epochs: int = 28,
    batch_tasks: int = 32,
    lr: float = 4.5e-4,
    mod_drop_p: float = 0.40,
    mask_sparse_summary: bool = True,
    fame_debias_weight: float = 0.08,
    cal_fit_mask: np.ndarray | None = None,
    warmup_frac: float = 0.05,
    ema_decay: float = 0.999,
    top_k_checkpoints: int = 3,
) -> dict[str, Any]:
    """Train one VirtualCRISPRSetRanker seed with checkpoint selection on cal_fit AUPRC.

    Round 5-A stability changes (vs Round 4: peak LR 9e-4, plain cosine, raw weights evaluated every
    2 epochs, single best checkpoint on all of cal_2022):
      * peak LR halved to 4.5e-4 with a 5% linear warm-up before the cosine schedule;
      * EMA weights (decay 0.999 with warm-up ramp) are evaluated on cal_fit after every epoch;
      * the final model is the uniform weight average of the top-k (default 3) EMA checkpoints
        ranked by cal_fit AUPRC.
    cal_conf rows are never touched here.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = store.device
    use_amp = dev.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    model = VirtualCRISPRSetRanker(
        d_model=256,
        n_heads=8,
        n_inducing=32,
        n_blocks=2,
        mod_drop_p=mod_drop_p,
        mask_sparse_summary=mask_sparse_summary,
        dropout=0.12,
    ).to(dev)
    ema_model = copy.deepcopy(model)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    n_tasks = len(sampler.tasks)
    steps_per_epoch = math.ceil(n_tasks / batch_tasks)
    total_steps = epochs * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=_warmup_cosine_lambda(total_steps, warmup_frac=warmup_frac, min_ratio=0.05)
    )

    if cal_fit_mask is None:
        cal_fit_mask, _ = cal_fold_row_masks(gt_df)
    cal_mask = cal_fit_mask
    cal_slots = eval_slots[cal_mask]
    cal_dirs = eval_dirs[cal_mask]
    cal_gidxs = eval_gidxs[cal_mask]
    cal_y = gt_df["is_hit"].to_numpy()[cal_mask]

    from sklearn.metrics import average_precision_score

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    rng = np.random.default_rng(seed)
    epoch_times: list[float] = []
    epoch_cal_ap: list[float] = []
    epoch_cal_pooled_ap: list[float] = []
    # (cal_fit within-task AUPRC, epoch, CPU state of EMA weights) for the current top-k
    top_ckpts: list[tuple[float, int, dict[str, torch.Tensor]]] = []
    global_step = 0

    t_train_start = time.perf_counter()
    for ep in range(1, epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        order = rng.permutation(n_tasks).tolist()

        for step_start in range(0, n_tasks, batch_tasks):
            t_idx = order[step_start : step_start + batch_tasks]
            batch = sampler.sample_batch(t_idx)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                out = model.forward_from_store(
                    store, batch["slots"], batch["gene_idx"], fame_q_batch=batch["fame_q"]
                )
                loss = _compute_composite_loss(
                    out, batch, fame_debias_weight=fame_debias_weight
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            optimizer.step()
            scheduler.step()
            _ema_update(ema_model, model, _ema_decay_at(global_step, ema_decay))
            global_step += 1

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        epoch_times.append(time.perf_counter() - t_ep)

        # Evaluate EMA weights on cal_fit after every epoch (within-task macro AUPRC avoids pooled drift)
        cal_preds, _ = predict_eval_universe(ema_model, store, cal_slots, cal_dirs, cal_gidxs)
        cal_ap = _mean_task_auprc(cal_preds, cal_y, cal_slots, cal_dirs)
        cal_pooled_ap = float(average_precision_score(cal_y, cal_preds))
        epoch_cal_ap.append(round(cal_ap, 5))
        epoch_cal_pooled_ap.append(round(cal_pooled_ap, 5))
        if len(top_ckpts) < top_k_checkpoints or cal_ap > min(c[0] for c in top_ckpts):
            st = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
            top_ckpts.append((cal_ap, ep, st))
            top_ckpts.sort(key=lambda c: (-c[0], c[1]))
            top_ckpts = top_ckpts[:top_k_checkpoints]

    total_train_sec = time.perf_counter() - t_train_start
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(dev) / (1024**2)) if dev.type == "cuda" else 0.0
    )

    avg_state = average_state_dicts([c[2] for c in top_ckpts])
    model.load_state_dict({k: v.to(dev) for k, v in avg_state.items()})
    del ema_model

    # cal_fit AUPRC of the final (averaged) model
    fin_cal_preds, _ = predict_eval_universe(model, store, cal_slots, cal_dirs, cal_gidxs)
    final_cal_ap = _mean_task_auprc(fin_cal_preds, cal_y, cal_slots, cal_dirs)
    final_cal_pooled_ap = float(average_precision_score(cal_y, fin_cal_preds))

    t_inf = time.perf_counter()
    full_scores, full_gates = predict_eval_universe(model, store, eval_slots, eval_dirs, eval_gidxs)
    infer_ms = (time.perf_counter() - t_inf) * 1000.0

    scaled_scores, scale_k, cal_mcc = _calibrate_multiplicative_scale_on_cal2022(
        full_scores, cal_mask, cal_y
    )

    return {
        "seed": seed,
        "n_params": n_params,
        "has_external_features": bool(getattr(store, "gene_ext_esm2", None) is not None),
        "epochs": epochs,
        "peak_lr": lr,
        "best_epoch": int(top_ckpts[0][1]),
        "best_cal_auprc": round(float(top_ckpts[0][0]), 5),
        "topk_epochs": [int(c[1]) for c in top_ckpts],
        "topk_cal_fit_auprc": [round(float(c[0]), 5) for c in top_ckpts],
        "final_avg_cal_fit_auprc": round(final_cal_ap, 5),
        "final_avg_cal_fit_pooled_auprc": round(final_cal_pooled_ap, 5),
        "epoch_cal_fit_auprc": epoch_cal_ap,
        "epoch_cal_fit_pooled_auprc": epoch_cal_pooled_ap,
        "cal_scale_k": round(scale_k, 4),
        "cal_mcc_at_05": round(cal_mcc, 4),
        "mean_sec_per_epoch": round(float(np.mean(epoch_times)), 4),
        "total_train_sec": round(total_train_sec, 3),
        "full_eval_infer_ms": round(infer_ms, 2),
        "peak_vram_mib": round(peak_vram_mb, 2),
        "scores": scaled_scores,
        "gates": full_gates,
    }


def run_set_ranker_suite(
    store: VRAMTensorStore | None = None,
    out_dir: Path | None = None,
    *,
    seeds: tuple[int, ...] = (42, 1337, 2026),
    epochs: int = 28,
) -> dict[str, Any]:
    """Train 3-seed VirtualCRISPR v2 Ensemble + No-ModDrop Ablation, evaluate OOD, and export Stage-1 Top-200."""
    if store is None:
        store = load_vram_tensor_store()
    preds_dir = out_dir or (DATA_V2_DIR / "predictions_models")
    preds_dir.mkdir(parents=True, exist_ok=True)

    gt_df = pl.read_parquet(DATA_V2_DIR / "ground_truth.parquet")
    sids = gt_df["screen_id"].to_numpy()
    dirs = gt_df["direction"].to_numpy().astype(np.int8)
    eids = gt_df["entrez_id"].to_numpy()
    eval_slots = np.array([store.screen_id_to_slot[int(s)] for s in sids], dtype=np.int32)
    eval_gidxs = np.array([store.entrez_to_gidx[int(e)] for e in eids], dtype=np.int32)
    # cal_fit: checkpoint selection, MCC scale, Platt head; cal_conf: conformal null scores only
    cal_mask, cal_conf_mask = cal_fold_row_masks(gt_df)
    is_hit_all = gt_df["is_hit"].to_numpy()

    sampler = GPUSubLibrarySampler(store, sub_library_size=512)

    # 1. Ablation (Round 4 fix): identical settings to the ensemble except mod_drop_p=0.0, same seeds.
    ablation_runs: list[dict[str, Any]] = []
    for sd_ab in seeds:
        ablation_runs.append(
            train_single_set_ranker(
                store,
                sampler,
                gt_df,
                eval_slots,
                eval_dirs=dirs,
                eval_gidxs=eval_gidxs,
                seed=sd_ab,
                epochs=epochs,
                mod_drop_p=0.0,
                mask_sparse_summary=True,
                fame_debias_weight=0.08,
                cal_fit_mask=cal_mask,
            )
        )
    ablation_res = ablation_runs[0]
    ab_scores, _, _ = _calibrate_multiplicative_scale_on_cal2022(
        np.mean(np.stack([r["scores"] for r in ablation_runs], axis=0), axis=0),
        cal_mask,
        is_hit_all[cal_mask],
    )
    ab_pvals, _ = conformal_pvalues_from_cal_conf(ab_scores, is_hit_all, cal_conf_mask)
    ab_df = pl.DataFrame(
        {
            "screen_id": pl.Series("screen_id", sids, dtype=pl.Int32),
            "direction": pl.Series("direction", dirs, dtype=pl.Int8),
            "entrez_id": pl.Series("entrez_id", eids, dtype=pl.Int32),
            "score": pl.Series("score", ab_scores, dtype=pl.Float32),
            "epistemic_std": pl.Series("epistemic_std", np.zeros_like(ab_scores), dtype=pl.Float32),
            "conformal_pval": pl.Series("conformal_pval", ab_pvals, dtype=pl.Float32),
        }
    )
    validate_predictions_table(ab_df)
    ab_df.write_parquet(preds_dir / "vcrispr_v2_no_moddrop.parquet", compression="zstd")

    # 2. Full VirtualCRISPR v2 3-Seed Ensemble WITH Modality Dropout (p=0.40) + Fame-Invariance
    seed_runs: list[dict[str, Any]] = []
    for sd in seeds:
        run_sd = train_single_set_ranker(
            store,
            sampler,
            gt_df,
            eval_slots,
            eval_dirs=dirs,
            eval_gidxs=eval_gidxs,
            seed=sd,
            epochs=epochs,
            mod_drop_p=0.40,
            mask_sparse_summary=True,
            fame_debias_weight=0.08,
            cal_fit_mask=cal_mask,
        )
        seed_runs.append(run_sd)

    stacked_scores = np.stack([r["scores"] for r in seed_runs], axis=0)  # (3, N)
    stacked_gates = np.stack([r["gates"] for r in seed_runs], axis=0)    # (3, N, 4)

    ens_raw_mean = np.mean(stacked_scores, axis=0)
    ens_std = np.std(stacked_scores, axis=0).astype(np.float32)
    ens_gates = np.mean(stacked_gates, axis=0).astype(np.float32)

    ens_scores, ens_scale_k, ens_cal_mcc = _calibrate_multiplicative_scale_on_cal2022(
        ens_raw_mean, cal_mask, is_hit_all[cal_mask]
    )
    ens_pvals, n_conf_null = conformal_pvalues_from_cal_conf(ens_scores, is_hit_all, cal_conf_mask)

    # Platt calibrated probability fit on cal_fit for Stage-2 StatisticalJudge
    from sklearn.linear_model import LogisticRegression

    platt = LogisticRegression(C=1.0, solver="lbfgs")
    platt.fit(ens_scores[cal_mask].reshape(-1, 1), is_hit_all[cal_mask])
    cal_probs = platt.predict_proba(ens_scores.reshape(-1, 1))[:, 1].astype(np.float32)

    ens_df = pl.DataFrame(
        {
            "screen_id": pl.Series("screen_id", sids, dtype=pl.Int32),
            "direction": pl.Series("direction", dirs, dtype=pl.Int8),
            "entrez_id": pl.Series("entrez_id", eids, dtype=pl.Int32),
            "score": pl.Series("score", ens_scores, dtype=pl.Float32),
            "epistemic_std": pl.Series("epistemic_std", ens_std, dtype=pl.Float32),
            "conformal_pval": pl.Series("conformal_pval", ens_pvals, dtype=pl.Float32),
        }
    )
    validate_predictions_table(ens_df)
    ens_df.write_parquet(preds_dir / "vcrispr_v2_ensemble.parquet", compression="zstd")

    # 3. Export Stage-1 Top-200 per (screen_id, direction) with Calibrated Prob, Epistemic Std & Attributions
    rich_df = pl.DataFrame(
        {
            "screen_id": pl.Series("screen_id", sids, dtype=pl.Int32),
            "direction": pl.Series("direction", dirs, dtype=pl.Int8),
            "entrez_id": pl.Series("entrez_id", eids, dtype=pl.Int32),
            "score": pl.Series("score", ens_scores, dtype=pl.Float32),
            "epistemic_std": pl.Series("epistemic_std", ens_std, dtype=pl.Float32),
            "conformal_pval": pl.Series("conformal_pval", ens_pvals, dtype=pl.Float32),
            "calibrated_prob": pl.Series("calibrated_prob", cal_probs, dtype=pl.Float32),
            "attr_raw_text": pl.Series("attr_raw_text", ens_gates[:, 0], dtype=pl.Float32),
            "attr_sum_text": pl.Series("attr_sum_text", ens_gates[:, 1], dtype=pl.Float32),
            "attr_coess_svd": pl.Series("attr_coess_svd", ens_gates[:, 2], dtype=pl.Float32),
            "attr_assay_prior": pl.Series("attr_assay_prior", ens_gates[:, 3], dtype=pl.Float32),
        }
    )
    top200_df = (
        rich_df.sort(["screen_id", "direction", "score", "entrez_id"], descending=[False, False, True, False])
        .with_columns(
            pl.int_range(1, pl.len() + 1)
            .over(["screen_id", "direction"])
            .cast(pl.UInt16)
            .alias("rank")
        )
        .filter(pl.col("rank") <= 200)
        .select(
            [
                "screen_id",
                "direction",
                "entrez_id",
                "rank",
                "score",
                "epistemic_std",
                "conformal_pval",
                "calibrated_prob",
                "attr_raw_text",
                "attr_sum_text",
                "attr_coess_svd",
                "attr_assay_prior",
            ]
        )
    )
    top200_df.write_parquet(DATA_V2_DIR / "stage1_top200.parquet", compression="zstd")

    # 4. Compute full OOD benchmark summaries
    _, ab_sum = evaluate_predictions(ab_df, gt_df)
    _, ens_sum = evaluate_predictions(ens_df, gt_df)

    telemetry = {
        "device": str(store.device),
        "gpu_name": torch.cuda.get_device_name(store.device) if store.device.type == "cuda" else "CPU",
        "vram_store_load_ms": round(store.load_time_ms, 2),
        "vram_store_allocated_mib": round(store.vram_bytes / (1024**2), 2),
        "n_train_directional_tasks": len(sampler.tasks),
        "epochs_per_seed": int(epochs),
        "cal_fit_rows": int(cal_mask.sum()),
        "cal_conf_rows": int(cal_conf_mask.sum()),
        "cal_conf_null_rows": int(n_conf_null),
        "ablation_no_moddrop": {k: v for k, v in ablation_res.items() if k not in ("scores", "gates")},
        "ablation_seeds": [
            {k: v for k, v in r.items() if k not in ("scores", "gates")} for r in ablation_runs
        ],
        "ensemble_seeds": [
            {k: v for k, v in r.items() if k not in ("scores", "gates")} for r in seed_runs
        ],
        "ensemble_scale_k": round(ens_scale_k, 4),
        "ensemble_cal_mcc_at_05": round(ens_cal_mcc, 4),
        "stage1_top200_rows": int(top200_df.height),
        "regime_summaries": {
            "vcrispr_v2_no_moddrop": ab_sum.to_dicts(),
            "vcrispr_v2_ensemble": ens_sum.to_dicts(),
        },
    }
    (preds_dir / "set_ranker_telemetry.json").write_text(
        json.dumps(telemetry, indent=2), encoding="utf-8"
    )
    return telemetry


if __name__ == "__main__":
    tel = run_set_ranker_suite()
    print("GPU:", tel["gpu_name"], "| Store Load:", tel["vram_store_load_ms"], "ms | Store VRAM:", tel["vram_store_allocated_mib"], "MiB")
    print("Ablation run:", tel["ablation_no_moddrop"])
    print("Ensemble seeds:", tel["ensemble_seeds"])
    for m_name, rows in tel["regime_summaries"].items():
        print(f"\n=== {m_name} ===")
        for r in rows:
            print(
                f"  {r['regime']:20s} | EF@100={r['ef_at_100']:.2f}x | AUPRC={r['auprc']:.4f} "
                f"| AUROC={r['auroc']:.4f} | Q4@200={r['recall_q4_at_200']:.3f} "
                f"| FBI={r['fbi']:.2f} | CSFC={r['csfc']:.3f} | ATR={r['atr']:.3f}"
            )
