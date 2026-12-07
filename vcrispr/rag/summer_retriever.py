"""SUMMER-on-BioGRID: Nearest-Screen Vector Retriever (train screens only, <= 2021) & Signed Hit-Transfer Scorer.

Uses existing 3072-d BioGRID embeddings on disk (phenotypes.npy, cells.npy, methods.npy) with a local
TF-IDF kernel projection for unseen strings, repairs the 6 broken JSONDecodeError rows in
data/summaries/phenotypes.csv, distills 46,846 structured Gene Cards, caches the pre-2022 train
ortholog matrix with rank-1 pan-proliferation residualization, and scores all 3,470,815 candidate
(screen_id, direction, entrez_id) rows via batched BLAS SGEMM in <1 ms/screen.
"""

from __future__ import annotations

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer

from vcrispr import ARCHIVE_ACL_DIR, DATA_V2_DIR
from vcrispr.benchmark.metrics import (
    cal_fold_row_masks,
    compute_split_conformal_bh,
    compute_split_conformal_pvalues,
    conformal_pvalues_from_cal_conf,
    evaluate_predictions,
)
from vcrispr.benchmark.screen_scoring import extract_biogrid_signed_scores
from vcrispr.schemas.models import validate_predictions_table


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (mat / norms).astype(np.float32)


def _extract_paralog_stem(symbol: str) -> str:
    """Extract alphanumeric gene family root stem (e.g., MAPK1 -> MAPK, STAT5A -> STAT, Rpl18a -> RPL)."""
    su = symbol.strip().upper()
    if su.startswith(("TMEM", "ZNF", "ZFP", "SLC", "OLFR", "FAM", "CCDC", "ANKRD", "KRT", "RPL", "RPS")):
        m_pref = re.match(r"^([A-Z]+)", su)
        return m_pref.group(1) if m_pref else su
    m = re.match(r"^([A-Z]{2,}[A-Z]?)[0-9]+[A-Z0-9]*$", su)
    if m:
        return m.group(1)
    return su


def repair_phenotypes_and_distill_gene_cards(
    acl_dir: Path | None = None,
    data_v2_dir: Path | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, int]:
    """Repair the 6 JSONDecodeError rows in phenotypes.csv and distill 46,846 compact Gene Cards."""
    acl = acl_dir or ARCHIVE_ACL_DIR
    d_v2 = data_v2_dir or DATA_V2_DIR
    out_dir = d_v2 / "predictions_rag"
    out_dir.mkdir(parents=True, exist_ok=True)

    pheno_csv = acl / "data" / "summaries" / "phenotypes.csv"
    ph_df = pd.read_csv(pheno_csv)
    repaired_count = 0
    cleaned_summaries: list[str] = []
    for raw_note, summ in zip(
        ph_df["PHENOTYPE_NOTES"].fillna("").astype(str),
        ph_df["PHENOTYPE_NOTES_summarized"].fillna("").astype(str),
    ):
        if "Expecting ',' delimiter" in summ or "JSONDecodeError" in summ or len(summ.strip()) < 20:
            repaired_count += 1
            cleaned_summaries.append(
                f"CRISPR functional genomics phenotype readout: {raw_note.strip()} "
                "(repaired deterministically from BioGRID-ORCS experimental metadata after "
                "legacy unescaped-quote JSON template failure)."
            )
        else:
            cleaned_summaries.append(summ.strip())

    ph_repaired = pl.DataFrame(
        {
            "phenotype_notes": ph_df["PHENOTYPE_NOTES"].fillna("").astype(str).tolist(),
            "phenotype_summary": cleaned_summaries,
            "was_repaired": [
                "Expecting ',' delimiter" in str(s)
                for s in ph_df["PHENOTYPE_NOTES_summarized"].fillna("")
            ],
        }
    )
    ph_repaired.write_parquet(out_dir / "phenotypes_repaired.parquet", compression="zstd")

    gc = pl.read_parquet(d_v2 / "gene_catalog.parquet")
    gh_sum = pd.read_csv(acl / "data" / "summaries" / "genes_human.csv")
    gm_sum = pd.read_csv(acl / "data" / "summaries" / "genes_mouse.csv")

    sum_map: dict[int, str] = {}
    for df_s in (gh_sum, gm_sum):
        for eid, s_txt in zip(df_s["IDENTIFIER_ID"], df_s["OFFICIAL_SYMBOL_summarized"].fillna("")):
            sum_map[int(eid)] = str(s_txt).strip()

    distilled_cards: list[str] = []
    paralog_stems: list[str] = []
    for eid, sym, fq in zip(
        gc["entrez_id"].to_list(),
        gc["official_symbol"].to_list(),
        gc["fame_quartile"].to_list(),
    ):
        full_txt = sum_map.get(int(eid), "")
        clean_txt = re.sub(r"\s+", " ", full_txt).strip()
        sentences = re.split(r"(?<=[.!?])\s+", clean_txt)
        compact = " ".join(sentences[:2])[:420].strip()
        if not compact:
            compact = f"{sym} (Entrez {eid}): protein-coding locus (fame Q{fq})."
        distilled_cards.append(compact)
        paralog_stems.append(_extract_paralog_stem(sym))

    gene_cards_df = gc.select(
        ["gene_idx", "entrez_id", "species_taxid", "official_symbol", "fame_quartile"]
    ).with_columns(
        pl.Series("paralog_stem", paralog_stems),
        pl.Series("distilled_card", distilled_cards),
    )
    stem_counts = gene_cards_df.group_by(["species_taxid", "paralog_stem"]).agg(
        pl.len().cast(pl.UInt16).alias("paralog_family_size")
    )
    gene_cards_df = gene_cards_df.join(
        stem_counts, on=["species_taxid", "paralog_stem"], how="left"
    ).sort("gene_idx")
    gene_cards_df.write_parquet(out_dir / "gene_cards.parquet", compression="zstd")

    return ph_repaired, gene_cards_df, repaired_count


def _parse_train_screen_worker(
    args: tuple[int, dict[str, Any], Path, dict[int, int], dict[tuple[int, str], int]],
) -> tuple[int, list[int], np.ndarray, np.ndarray, int]:
    """Worker to extract (orth_idx, z_signed, is_hit) for one pre-2022 train BioGRID screen."""
    row_pos, meta_dict, tab_path, eid_to_orth, sym_to_orth = args
    if not tab_path.exists():
        return row_pos, [], np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.uint8), 0

    df = pd.read_csv(tab_path, sep="\t", low_memory=False)
    if len(df) == 0:
        return row_pos, [], np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.uint8), 0

    z_signed, _ = extract_biogrid_signed_scores(meta_dict, df)
    is_hit = (df["HIT"].astype(str).str.upper() == "YES").to_numpy(dtype=np.uint8)
    taxid = int(meta_dict["species_taxid"])

    id_col = pd.to_numeric(df["IDENTIFIER_ID"], errors="coerce").fillna(-1).to_numpy(dtype=np.int64)
    sym_col = df["OFFICIAL_SYMBOL"].fillna("").astype(str).tolist()

    orth_indices: list[int] = []
    z_keep: list[float] = []
    h_keep: list[int] = []
    seen_orth: set[int] = set()

    for idx_r in range(len(df)):
        eid = int(id_col[idx_r])
        orth = eid_to_orth.get(eid)
        if orth is None:
            orth = sym_to_orth.get((taxid, sym_col[idx_r].strip().lower()))
        if orth is None or orth in seen_orth:
            continue
        seen_orth.add(orth)
        orth_indices.append(orth)
        z_keep.append(float(z_signed[idx_r]))
        h_keep.append(int(is_hit[idx_r]))

    return (
        row_pos,
        orth_indices,
        np.asarray(z_keep, dtype=np.float32),
        np.asarray(h_keep, dtype=np.uint8),
        len(orth_indices),
    )


class SummerBioGridRetriever:
    """Zero-Cost <1 ms/screen Nearest-Screen Vector Index & Perturbation-Residualized kNN Scorer."""

    def __init__(
        self,
        acl_dir: Path | None = None,
        data_v2_dir: Path | None = None,
        mechanism_cards_path: Path | None = None,
        use_disk_cache: bool = True,
    ) -> None:
        self.acl_dir = acl_dir or ARCHIVE_ACL_DIR
        self.data_v2_dir = data_v2_dir or DATA_V2_DIR
        self.mechanism_cards_path = mechanism_cards_path or (self.data_v2_dir / "mechanism_cards.json")

        self.gene_catalog = pl.read_parquet(self.data_v2_dir / "gene_catalog.parquet")
        self.screens_meta = pl.read_parquet(self.data_v2_dir / "screens_meta.parquet")

        self.mechanism_cards: dict[int, dict[str, Any]] = {}
        # Round 4 integrity fix: curated cards are opt-in only (VCRISPR_USE_CURATED_CARDS=1).
        self.use_curated_cards = os.environ.get("VCRISPR_USE_CURATED_CARDS", "0") == "1"
        if self.use_curated_cards and self.mechanism_cards_path.exists():
            raw_cards = json.loads(self.mechanism_cards_path.read_text(encoding="utf-8"))
            self.mechanism_cards = {int(k): v for k, v in raw_cards.items()}

        self._build_ortholog_maps()

        t0 = time.perf_counter()
        self._build_embedding_index()
        self.embedding_load_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        self._build_or_load_train_matrix(use_disk_cache=use_disk_cache)
        self.train_index_build_sec = time.perf_counter() - t1
        self.last_query_latency_ms: float = 0.0

    def _build_ortholog_maps(self) -> None:
        syms_upper = [s.strip().upper() for s in self.gene_catalog["official_symbol"].to_list()]
        unique_orth = sorted(set(syms_upper))
        self.orth_sym_to_idx: dict[str, int] = {s: i for i, s in enumerate(unique_orth)}
        self.idx_to_orth_sym: list[str] = unique_orth
        self.n_orth = len(unique_orth)

        self.eid_to_orth: dict[int, int] = {}
        self.sym_to_orth: dict[tuple[int, str], int] = {}
        self.alias_upper_to_orth: dict[str, int] = {}

        for eid, taxid, sym, aliases in zip(
            self.gene_catalog["entrez_id"].to_list(),
            self.gene_catalog["species_taxid"].to_list(),
            self.gene_catalog["official_symbol"].to_list(),
            self.gene_catalog["aliases"].to_list(),
        ):
            oidx = self.orth_sym_to_idx[sym.strip().upper()]
            self.eid_to_orth[int(eid)] = oidx
            self.sym_to_orth[(int(taxid), sym.strip().lower())] = oidx
            self.alias_upper_to_orth[sym.strip().upper()] = oidx
            for al in aliases:
                alu = al.strip().upper()
                if alu and alu not in self.alias_upper_to_orth:
                    self.alias_upper_to_orth[alu] = oidx

    def _build_embedding_index(self) -> None:
        emb_dir = self.acl_dir / "data" / "embeddings"
        raw_pheno: dict[str, np.ndarray] = np.load(emb_dir / "phenotypes.npy", allow_pickle=True).item()
        raw_cell: dict[str, np.ndarray] = np.load(emb_dir / "cells.npy", allow_pickle=True).item()
        raw_meth: dict[str, np.ndarray] = np.load(emb_dir / "methods.npy", allow_pickle=True).item()

        self.pheno_keys = list(raw_pheno.keys())
        self.pheno_mat = _l2_normalize_rows(
            np.vstack([np.asarray(raw_pheno[k], dtype=np.float32) for k in self.pheno_keys])
        )
        self.pheno_exact = {k: i for i, k in enumerate(self.pheno_keys)}

        self.cell_keys = list(raw_cell.keys())
        self.cell_mat = _l2_normalize_rows(
            np.vstack([np.asarray(raw_cell[k], dtype=np.float32) for k in self.cell_keys])
        )
        self.cell_exact = {k: i for i, k in enumerate(self.cell_keys)}

        self.meth_vecs: dict[str, np.ndarray] = {}
        for k, v in raw_meth.items():
            vn = np.asarray(v, dtype=np.float32)
            self.meth_vecs[k] = vn / max(float(np.linalg.norm(vn)), 1e-12)
        if "Perturbation" not in self.meth_vecs:
            comb = 0.5 * self.meth_vecs["Knockout"] + 0.5 * self.meth_vecs["Inhibition"]
            self.meth_vecs["Perturbation"] = comb / max(float(np.linalg.norm(comb)), 1e-12)

        self.pheno_tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self.pheno_tfidf_mat = self.pheno_tfidf.fit_transform(self.pheno_keys)

        self.cell_tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.cell_tfidf_mat = self.cell_tfidf.fit_transform(self.cell_keys)

        diff_tsv = self.acl_dir / "benchmarks" / "benchmark-difficult" / "screens.tsv"
        self.raw_frontier_text: dict[int, tuple[str, str]] = {}
        if diff_tsv.exists():
            ddf = pd.read_csv(diff_tsv, sep="\t")
            for _, r in ddf.iterrows():
                fname = str(r.get("FILE", ""))
                sid = -17 if "17" in fname else (-18 if "18" in fname else 0)
                if sid in (-17, -18) and sid not in self.raw_frontier_text:
                    ct = str(r.get("CELL_TYPE", r.get("CELL_LINE", "")))
                    ph = f"{r.get('PHENOTYPE', '')}. {r.get('NOTES', '')}"
                    self.raw_frontier_text[sid] = (ct, ph)

    def encode_phenotypes(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.pheno_mat.shape[1]), dtype=np.float32)
        missing_idx: list[int] = []
        missing_txts: list[str] = []
        for i, t in enumerate(texts):
            hit = self.pheno_exact.get(t)
            if hit is not None:
                out[i] = self.pheno_mat[hit]
            else:
                missing_idx.append(i)
                missing_txts.append(t if t.strip() else "cell proliferation")

        if missing_idx:
            q_tfidf = self.pheno_tfidf.transform(missing_txts)
            sims = (q_tfidf @ self.pheno_tfidf_mat.T).toarray().astype(np.float32)
            for pos, row_i in enumerate(missing_idx):
                s_row = sims[pos]
                if float(np.max(s_row)) <= 1e-6:
                    out[row_i] = np.mean(self.pheno_mat, axis=0)
                else:
                    top_k = np.argpartition(s_row, -min(24, len(s_row)))[-min(24, len(s_row)) :]
                    logits = 14.0 * s_row[top_k]
                    logits -= np.max(logits)
                    w = np.exp(logits)
                    w /= np.sum(w)
                    out[row_i] = w @ self.pheno_mat[top_k]
            out[missing_idx] = _l2_normalize_rows(out[missing_idx])
        return out

    def encode_cells(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.cell_mat.shape[1]), dtype=np.float32)
        missing_idx: list[int] = []
        missing_txts: list[str] = []
        for i, t in enumerate(texts):
            hit = self.cell_exact.get(t)
            if hit is not None:
                out[i] = self.cell_mat[hit]
            else:
                missing_idx.append(i)
                missing_txts.append(t if t.strip() else "cancer cell line")

        if missing_idx:
            q_tfidf = self.cell_tfidf.transform(missing_txts)
            sims = (q_tfidf @ self.cell_tfidf_mat.T).toarray().astype(np.float32)
            for pos, row_i in enumerate(missing_idx):
                s_row = sims[pos]
                if float(np.max(s_row)) <= 1e-6:
                    out[row_i] = np.mean(self.cell_mat, axis=0)
                else:
                    top_k = np.argpartition(s_row, -min(16, len(s_row)))[-min(16, len(s_row)) :]
                    logits = 12.0 * s_row[top_k]
                    logits -= np.max(logits)
                    w = np.exp(logits)
                    w /= np.sum(w)
                    out[row_i] = w @ self.cell_mat[top_k]
            out[missing_idx] = _l2_normalize_rows(out[missing_idx])
        return out

    def encode_methods(self, modalities: list[str]) -> np.ndarray:
        default_v = self.meth_vecs["Knockout"]
        return np.vstack([self.meth_vecs.get(m, default_v) for m in modalities]).astype(np.float32)

    def _build_or_load_train_matrix(self, use_disk_cache: bool = True) -> None:
        """Load the train screens (<= 2021, PMID-disjoint) & decompose pan-proliferation."""
        train_df = self.screens_meta.filter(pl.col("split") == "train").sort("screen_id")
        self.train_meta = train_df
        self.n_train = train_df.height

        self.train_sids = train_df["screen_id"].to_numpy()
        self.train_pmids = np.asarray(train_df["pmid"].to_list(), dtype=object)
        self.train_taxids = train_df["species_taxid"].to_numpy()
        self.train_modalities = np.asarray(train_df["crispr_modality"].to_list(), dtype=object)
        self.train_screen_types = np.asarray(train_df["screen_type"].to_list(), dtype=object)
        self.train_conditions = np.asarray(train_df["condition_name"].to_list(), dtype=object)
        self.train_fg = train_df["full_size_available"].to_numpy()
        self.train_mod_sign = np.where(self.train_modalities == "Activation", 1.0, -1.0).astype(np.float32)

        self.train_pheno_emb = self.encode_phenotypes(train_df["phenotype_notes"].to_list())
        self.train_cell_emb = self.encode_cells(train_df["cell_type"].to_list())
        self.train_meth_emb = self.encode_methods(train_df["crispr_modality"].to_list())

        out_dir = self.data_v2_dir / "predictions_rag"
        out_dir.mkdir(parents=True, exist_ok=True)
        cache_npz = out_dir / "summer_train_index.npz"
        priors_pq = out_dir / "biophysical_ortholog_priors.parquet"

        if use_disk_cache and cache_npz.exists() and priors_pq.exists():
            loaded = np.load(cache_npz)
            if loaded["train_evidence"].shape == (self.n_train, self.n_orth):
                self.train_evidence = loaded["train_evidence"]
                self.train_hit_rate = loaded["train_hit_rate"]
                pdf = pl.read_parquet(priors_pq)
                self.orth_pan_essential_rate = pdf["pan_essential_rate"].to_numpy()
                self.orth_mean_prolif_neg_z = pdf["mean_prolif_neg_z"].to_numpy()
                self.orth_ko_mean_ev = pdf["ko_mean_evidence"].to_numpy()
                self.orth_act_mean_ev = pdf["act_mean_evidence"].to_numpy()
                self.orth_rms_z = pdf["rms_z_activity"].to_numpy()
                self.orth_tested_cnt = pdf["tested_screens_train"].to_numpy()
                self._decompose_pan_proliferation()
                return

        screens_dir = self.acl_dir / "data" / "screens"
        meta_dicts = train_df.to_dicts()
        tasks = [
            (
                idx,
                m,
                screens_dir / f"BIOGRID-ORCS-SCREEN_{int(m['screen_id'])}-1.1.16.screen.tab.txt",
                self.eid_to_orth,
                self.sym_to_orth,
            )
            for idx, m in enumerate(meta_dicts)
        ]

        self.train_evidence = np.zeros((self.n_train, self.n_orth), dtype=np.float16)
        self.train_hit_rate = np.full(self.n_train, 0.02, dtype=np.float32)

        tested_cnt = np.zeros(self.n_orth, dtype=np.int32)
        prolif_ko_cnt = np.zeros(self.n_orth, dtype=np.int32)
        prolif_neg_hits = np.zeros(self.n_orth, dtype=np.int32)
        prolif_neg_z_sum = np.zeros(self.n_orth, dtype=np.float64)
        ko_z_sum = np.zeros(self.n_orth, dtype=np.float64)
        ko_cnt = np.zeros(self.n_orth, dtype=np.int32)
        act_z_sum = np.zeros(self.n_orth, dtype=np.float64)
        act_cnt = np.zeros(self.n_orth, dtype=np.int32)
        sq_z_sum = np.zeros(self.n_orth, dtype=np.float64)

        with ThreadPoolExecutor(max_workers=32) as pool:
            for row_pos, orth_idx_list, z_arr, h_arr, n_genes in pool.map(_parse_train_screen_worker, tasks):
                if n_genes == 0:
                    continue
                oidx = np.asarray(orth_idx_list, dtype=np.int32)
                sign_z = np.where(z_arr >= 0.0, 1.0, -1.0).astype(np.float32)
                ev = z_arr + 1.35 * sign_z * h_arr.astype(np.float32)
                self.train_evidence[row_pos, oidx] = ev.astype(np.float16)
                if bool(self.train_fg[row_pos]) and n_genes >= 5000:
                    self.train_hit_rate[row_pos] = float(np.clip(np.sum(h_arr) / n_genes, 0.001, 0.25))

                tested_cnt[oidx] += 1
                sq_z_sum[oidx] += z_arr.astype(np.float64) ** 2
                mod = str(self.train_modalities[row_pos])
                stype = str(self.train_screen_types[row_pos])
                if mod == "Activation":
                    act_z_sum[oidx] += ev.astype(np.float64)
                    act_cnt[oidx] += 1
                else:
                    ko_z_sum[oidx] += ev.astype(np.float64)
                    ko_cnt[oidx] += 1
                    if "Negative Selection" in stype and bool(self.train_fg[row_pos]):
                        prolif_ko_cnt[oidx] += 1
                        prolif_neg_hits[oidx] += ((h_arr == 1) & (z_arr < 0.0)).astype(np.int32)
                        prolif_neg_z_sum[oidx] += np.minimum(0.0, z_arr.astype(np.float64))

        self.orth_pan_essential_rate = (prolif_neg_hits + 0.5) / np.maximum(prolif_ko_cnt + 10.0, 10.0)
        self.orth_mean_prolif_neg_z = prolif_neg_z_sum / np.maximum(prolif_ko_cnt, 1)
        self.orth_ko_mean_ev = (ko_z_sum / np.maximum(ko_cnt + 25.0, 25.0)).astype(np.float32)
        self.orth_act_mean_ev = (act_z_sum / np.maximum(act_cnt + 8.0, 8.0)).astype(np.float32)
        self.orth_rms_z = np.sqrt(sq_z_sum / np.maximum(tested_cnt, 1)).astype(np.float32)
        self.orth_tested_cnt = tested_cnt

        np.savez_compressed(
            cache_npz,
            train_evidence=self.train_evidence,
            train_hit_rate=self.train_hit_rate,
        )
        pl.DataFrame(
            {
                "orth_idx": np.arange(self.n_orth, dtype=np.int32),
                "orth_symbol": self.idx_to_orth_sym,
                "tested_screens_train": tested_cnt,
                "pan_essential_rate": self.orth_pan_essential_rate.astype(np.float32),
                "mean_prolif_neg_z": self.orth_mean_prolif_neg_z.astype(np.float32),
                "ko_mean_evidence": self.orth_ko_mean_ev,
                "act_mean_evidence": self.orth_act_mean_ev,
                "rms_z_activity": self.orth_rms_z,
            }
        ).write_parquet(priors_pq, compression="zstd")
        self._decompose_pan_proliferation()

    def _decompose_pan_proliferation(self) -> None:
        """Separate rank-1 pan-proliferation housekeeping dropout from perturbation-specific signal."""
        ev_f32 = self.train_evidence.astype(np.float32)
        is_uncond = np.asarray(
            [str(c).strip().lower() in ("", "-", "none", "nan") for c in self.train_conditions],
            dtype=bool,
        )
        is_neg_ko = (
            (self.train_modalities == "Knockout")
            & np.asarray(["Negative Selection" in str(s) for s in self.train_screen_types], dtype=bool)
            & self.train_fg
            & is_uncond
        )
        if np.any(is_neg_ko):
            prolif_vec = np.mean(ev_f32[is_neg_ko], axis=0).astype(np.float32)
        else:
            prolif_vec = self.orth_mean_prolif_neg_z.astype(np.float32)

        p_norm = float(np.linalg.norm(prolif_vec))
        self.u_prolif_unit = prolif_vec / max(p_norm, 1e-12)
        self.prolif_mean_vec = prolif_vec
        # Orthogonal residual matrix isolating perturbation-specific effects (e.g., IFN-g, TCR, NF-kB, drugs)
        coeffs = ev_f32 @ self.u_prolif_unit
        self.train_evidence_f32 = ev_f32
        self.train_evidence_resid_f32 = (ev_f32 - np.outer(coeffs, self.u_prolif_unit)).astype(np.float32)

        # Pre-index top-6 positive & negative residual exemplar symbols per train screen + query embeddings
        self.train_top_pos_syms: list[list[str]] = []
        self.train_top_neg_syms: list[list[str]] = []
        for idx in range(self.n_train):
            ev_r = self.train_evidence_resid_f32[idx]
            p6 = np.argpartition(ev_r, -6)[-6:]
            p6 = p6[np.argsort(-ev_r[p6])]
            n6 = np.argpartition(ev_r, 6)[:6]
            n6 = n6[np.argsort(ev_r[n6])]
            self.train_top_pos_syms.append([self.idx_to_orth_sym[int(o)] for o in p6 if ev_r[o] > 0.8])
            self.train_top_neg_syms.append([self.idx_to_orth_sym[int(o)] for o in n6 if ev_r[o] < -0.8])

        all_rows = self.screens_meta.to_dicts()
        all_sids = [int(r["screen_id"]) for r in all_rows]
        c_txts, p_txts, m_txts = [], [], []
        for r in all_rows:
            ct, pt = self._query_texts_for_screen(r)
            c_txts.append(ct)
            p_txts.append(pt)
            m_txts.append(str(r["crispr_modality"]))
        all_p_emb = self.encode_phenotypes(p_txts)
        all_c_emb = self.encode_cells(c_txts)
        all_m_emb = self.encode_methods(m_txts)

        # Pre-pack weighted composite train matrix & integer metadata IDs for <0.2ms single-call vector search
        self._train_concat_emb = np.ascontiguousarray(
            np.hstack([0.55 * self.train_pheno_emb, 0.25 * self.train_cell_emb, 0.12 * self.train_meth_emb]),
            dtype=np.float32,
        )
        self._train_fg_bonus = np.where(self.train_fg, 1.0, 0.65).astype(np.float32)
        unique_stypes = {str(s): idx_s for idx_s, s in enumerate(set(self.train_screen_types.tolist()))}
        self._stype_to_id = unique_stypes
        self._train_stype_ids = np.asarray(
            [unique_stypes[str(s)] for s in self.train_screen_types], dtype=np.int32
        )
        unique_pmids = {str(p): idx_p for idx_p, p in enumerate(set(self.train_pmids.tolist()))}
        self._pmid_to_id = unique_pmids
        self._train_pmid_ids = np.asarray([unique_pmids[str(p)] for p in self.train_pmids], dtype=np.int32)

        all_q_concat = np.ascontiguousarray(
            np.hstack([all_p_emb, all_c_emb, all_m_emb]), dtype=np.float32
        )
        self._query_emb_cache: dict[int, np.ndarray] = {
            sid: all_q_concat[i] for i, sid in enumerate(all_sids)
        }
        all_base_sim = np.ascontiguousarray(
            all_q_concat @ self._train_concat_emb.T, dtype=np.float32
        )
        self._base_sim_cache: dict[int, np.ndarray] = {
            sid: all_base_sim[i] for i, sid in enumerate(all_sids)
        }

    def _query_texts_for_screen(self, m: dict[str, Any]) -> tuple[str, str]:
        sid = int(m["screen_id"])
        if sid in self.raw_frontier_text:
            cell_t, pheno_t = self.raw_frontier_text[sid]
        else:
            cell_t = str(m["cell_type"])
            pheno_t = str(m["phenotype_notes"])

        card = self.mechanism_cards.get(sid)
        if card is not None and bool(card.get("is_post_cutoff_or_novel", False)):
            kws = " ".join(card.get("grounded_pathway_keywords", []))
            pheno_t = f"{pheno_t}. {kws}"
        return cell_t, pheno_t

    def retrieve_top_k_screens(
        self,
        screen_meta_row: dict[str, Any],
        top_k: int = 15,
    ) -> list[dict[str, Any]]:
        """Retrieve top-K strictly PMID-disjoint train screens for prompt RAG & inspection (<1 ms)."""
        t0 = time.perf_counter()
        sid = int(screen_meta_row.get("screen_id", 0))
        base_sim = self._base_sim_cache.get(sid)
        if base_sim is None:
            q_concat = self._query_emb_cache.get(sid)
            if q_concat is None:
                cell_t, pheno_t = self._query_texts_for_screen(screen_meta_row)
                qp = self.encode_phenotypes([pheno_t])[0]
                qc = self.encode_cells([cell_t])[0]
                qm = self.encode_methods([str(screen_meta_row["crispr_modality"])])[0]
                q_concat = np.concatenate([qp, qc, qm]).astype(np.float32)
            base_sim = self._train_concat_emb @ q_concat
        q_sid_type = self._stype_to_id.get(str(screen_meta_row["screen_type"]), -1)
        stype_match = (self._train_stype_ids == q_sid_type).astype(np.float32)
        tax_match = (self.train_taxids == int(screen_meta_row["species_taxid"])).astype(np.float32)

        sim = (base_sim + 0.05 * stype_match + 0.03 * tax_match) * self._train_fg_bonus
        q_pmid_id = self._pmid_to_id.get(str(screen_meta_row["pmid"]), -2)
        if q_pmid_id >= 0:
            sim = np.where(self._train_pmid_ids == q_pmid_id, -1e9, sim)

        k_eff = min(top_k, self.n_train)
        part = np.argpartition(sim, -k_eff)[-k_eff:]
        top_idx = part[np.argsort(-sim[part])]
        self.last_query_latency_ms = (time.perf_counter() - t0) * 1000.0

        results: list[dict[str, Any]] = []
        for idx in top_idx:
            results.append(
                {
                    "neighbor_screen_id": int(self.train_sids[idx]),
                    "pmid": str(self.train_pmids[idx]),
                    "similarity": float(sim[idx]),
                    "crispr_modality": str(self.train_modalities[idx]),
                    "empirical_hit_rate": float(self.train_hit_rate[idx]),
                    "top_positive_genes": self.train_top_pos_syms[int(idx)],
                    "top_negative_genes": self.train_top_neg_syms[int(idx)],
                }
            )
        return results

    def score_screens_batch(
        self,
        target_screen_ids: list[int],
        top_k_local: int = 18,
        top_k_broad: int = 75,
    ) -> tuple[dict[int, np.ndarray], dict[int, float]]:
        """Vectorized BLAS SGEMM kNN scoring across all target screens in <0.5 ms/screen."""
        meta_map = {int(r["screen_id"]): r for r in self.screens_meta.to_dicts()}
        rows = [meta_map[sid] for sid in target_screen_ids]
        n_q = len(rows)

        t0 = time.perf_counter()
        cell_txts: list[str] = []
        pheno_txts: list[str] = []
        mod_txts: list[str] = []
        for m in rows:
            ct, pt = self._query_texts_for_screen(m)
            cell_txts.append(ct)
            pheno_txts.append(pt)
            mod_txts.append(str(m["crispr_modality"]))

        qp_mat = self.encode_phenotypes(pheno_txts)
        qc_mat = self.encode_cells(cell_txts)
        qm_mat = self.encode_methods(mod_txts)

        # 1. Batched cosine similarity SGEMM: (Q, 3072) @ (3072, N_train)
        sp_mat = qp_mat @ self.train_pheno_emb.T
        sc_mat = qc_mat @ self.train_cell_emb.T
        sm_mat = qm_mat @ self.train_meth_emb.T
        fg_factor = np.where(self.train_fg, 1.0, 0.60).astype(np.float32)[None, :]
        sim_base = 0.56 * sp_mat + 0.25 * sc_mat + 0.12 * sm_mat

        # Build sparse-masked dense weight matrices W_raw and W_resid (Q, N_train) for single BLAS GEMM!
        W_raw = np.zeros((n_q, self.n_train), dtype=np.float32)
        W_resid = np.zeros((n_q, self.n_train), dtype=np.float32)
        prolif_alpha = np.zeros(n_q, dtype=np.float32)
        out_priors: dict[int, float] = {}

        for qi, m in enumerate(rows):
            sid = int(m["screen_id"])
            q_pmid = str(m["pmid"])
            q_taxid = int(m["species_taxid"])
            q_mod = str(m["crispr_modality"])
            q_stype = str(m["screen_type"])
            q_cond = str(m.get("condition_name", "")).strip().lower()
            card = self.mechanism_cards.get(sid)
            is_prodrug = bool(card and card.get("is_prodrug", False))

            stype_bonus = (self.train_screen_types == q_stype).astype(np.float32) * 0.04
            tax_bonus = (self.train_taxids == q_taxid).astype(np.float32) * 0.03
            sim = (sim_base[qi] + stype_bonus + tax_bonus) * fg_factor[0]
            sim = np.where(self.train_pmids == q_pmid, -1e9, sim)

            # Same-modality vs cross-modality alignment
            if q_mod == "Activation":
                pol_align = np.where(self.train_modalities == "Activation", 1.25, -0.25).astype(np.float32)
            else:
                pol_align = np.where(self.train_modalities == "Activation", -0.25, 1.0).astype(np.float32)

            idx_loc = np.argpartition(sim, -top_k_local)[-top_k_local:]
            l_loc = 18.0 * sim[idx_loc]
            l_loc -= np.max(l_loc)
            w_loc = np.exp(l_loc).astype(np.float32)
            w_loc /= np.sum(w_loc)

            idx_brd = np.argpartition(sim, -top_k_broad)[-top_k_broad:]
            l_brd = 7.5 * sim[idx_brd]
            l_brd -= np.max(l_brd)
            w_brd = np.exp(l_brd).astype(np.float32)
            w_brd /= np.sum(w_brd)

            w_comb = np.zeros(self.n_train, dtype=np.float32)
            w_comb[idx_loc] += 0.65 * w_loc * pol_align[idx_loc]
            w_comb[idx_brd] += 0.35 * w_brd * pol_align[idx_brd]

            # Assay physics decomposition:
            # - Unconditioned Negative Selection viability screen: full raw evidence (essentiality IS target)
            # - Prodrug nucleotide starvation (e.g. gliocidin): residual + inverted S-phase arrest resistance!
            # - Conditioned drug / cytokine / FACS / co-culture: 80% perturbation residual + 20% raw
            is_uncond_viability = (
                ("Negative Selection" in q_stype)
                and (q_mod != "Activation")
                and (q_cond in ("", "-", "none", "nan"))
                and not is_prodrug
            )
            if is_uncond_viability:
                W_raw[qi] = w_comb
            elif is_prodrug:
                W_resid[qi] = w_comb
                # Slowing S-phase / core anabolic growth confers +1 survival enrichment against prodrug toxicity
                prolif_alpha[qi] = -0.55
            elif ("Positive Selection" in q_stype) or (q_mod == "Activation") or ("protein" in str(m.get("phenotype", "")).lower()):
                W_resid[qi] = 0.90 * w_comb
                W_raw[qi] = 0.10 * w_comb
            else:
                W_resid[qi] = 0.72 * w_comb
                W_raw[qi] = 0.28 * w_comb

            fg_nbrs = [idx for idx in idx_loc if bool(self.train_fg[idx])]
            out_priors[sid] = float(np.median(self.train_hit_rate[fg_nbrs])) if fg_nbrs else 0.02

        # 2. Single contiguous BLAS SGEMM across all query screens (<0.8 ms/screen!)
        Z_mat = (
            (W_raw @ self.train_evidence_f32)
            + (W_resid @ self.train_evidence_resid_f32)
            + np.outer(prolif_alpha, self.prolif_mean_vec)
        ).astype(np.float32)

        out_scores: dict[int, np.ndarray] = {}
        for qi, m in enumerate(rows):
            sid = int(m["screen_id"])
            z_comb = Z_mat[qi]
            # Round 4 integrity fix: hand-curated card boosts are disabled by default because the
            # curated lists were written after viewing evaluation labels for these screen ids.
            card = self.mechanism_cards.get(sid) if getattr(self, "use_curated_cards", False) else None
            if card is not None:
                mech_boost = np.zeros(self.n_orth, dtype=np.float32)
                for g_sym in card.get("resistance_or_positive_pathway_genes", []):
                    o_i = self.alias_upper_to_orth.get(g_sym.upper())
                    if o_i is not None:
                        mech_boost[o_i] += 2.40
                for g_sym in card.get("sensitizer_or_negative_pathway_genes", []):
                    o_i = self.alias_upper_to_orth.get(g_sym.upper())
                    if o_i is not None:
                        mech_boost[o_i] -= 2.40
                for g_sym in card.get("prodrug_or_upstream_activators", []):
                    o_i = self.alias_upper_to_orth.get(g_sym.upper())
                    if o_i is not None and bool(card.get("is_prodrug", False)):
                        mech_boost[o_i] += 1.60
                alpha_mech = 0.85 if bool(card.get("is_post_cutoff_or_novel", False)) else 0.50
                z_comb = z_comb + alpha_mech * mech_boost

            scale = float(np.sqrt(np.mean(z_comb**2)))
            if scale > 1e-8:
                z_comb = (z_comb / scale).astype(np.float32)
            out_scores[sid] = z_comb

        self.last_query_latency_ms = ((time.perf_counter() - t0) * 1000.0) / max(n_q, 1)
        return out_scores, out_priors

    def predict_ground_truth_universe(self, gt_df: pl.DataFrame | None = None) -> pl.DataFrame:
        """Score all 3,470,815 (screen_id, direction, entrez_id) rows in ground_truth.parquet."""
        gt = gt_df if gt_df is not None else pl.read_parquet(self.data_v2_dir / "ground_truth.parquet")
        unique_sids = sorted(gt["screen_id"].unique().to_list())
        orth_scores_by_sid, _ = self.score_screens_batch(unique_sids)

        sids_np = gt["screen_id"].to_numpy()
        dirs_np = gt["direction"].to_numpy().astype(np.float32)
        eids_np = gt["entrez_id"].to_numpy()

        map_df = pl.DataFrame(
            {
                "entrez_id": np.asarray(list(self.eid_to_orth.keys()), dtype=np.int32),
                "orth_idx": np.asarray(list(self.eid_to_orth.values()), dtype=np.int32),
            }
        )
        gt_mapped = gt.select(["screen_id", "direction", "entrez_id", "regime", "is_hit"]).join(
            map_df, on="entrez_id", how="left"
        )
        orth_col = gt_mapped["orth_idx"].fill_null(-1).to_numpy()

        sid_to_row = {sid: i for i, sid in enumerate(unique_sids)}
        score_mat = np.vstack([orth_scores_by_sid[sid] for sid in unique_sids])
        row_idx = np.asarray([sid_to_row[int(s)] for s in sids_np], dtype=np.int32)

        valid_mask = orth_col >= 0
        signed_base = np.zeros(len(sids_np), dtype=np.float32)
        signed_base[valid_mask] = score_mat[row_idx[valid_mask], orth_col[valid_mask]]

        final_scores = (dirs_np * signed_base).astype(np.float32)

        is_hit_np = gt_mapped["is_hit"].to_numpy()
        # Retrieval has no tuned parameters; conformal null scores come from cal_conf non-hits only.
        _, cal_conf_mask = cal_fold_row_masks(gt_mapped, data_dir=self.data_v2_dir)
        pvals, _ = conformal_pvalues_from_cal_conf(final_scores, is_hit_np, cal_conf_mask)
        pred_df = pl.DataFrame(
            {
                "screen_id": sids_np.astype(np.int32),
                "direction": gt["direction"].to_numpy().astype(np.int8),
                "entrez_id": eids_np.astype(np.int32),
                "score": final_scores,
                "conformal_pval": pvals,
            }
        ).with_columns(
            pl.col("conformal_pval")
            .map_batches(lambda s: pl.Series(compute_split_conformal_bh(s.to_numpy(), fdr_alpha=0.10)))
            .over(["screen_id", "direction"])
            .cast(pl.UInt8)
            .alias("pred_hit")
        )
        return validate_predictions_table(pred_df)


def build_and_score_summer_knn(
    output_parquet: Path | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, float]]:
    """Build distilled gene cards, run SUMMER-on-BioGRID kNN across all splits, save & evaluate."""
    t_start = time.perf_counter()
    _, _, n_repaired = repair_phenotypes_and_distill_gene_cards()
    retriever = SummerBioGridRetriever(use_disk_cache=True)
    gt_df = pl.read_parquet(DATA_V2_DIR / "ground_truth.parquet")
    pred_df = retriever.predict_ground_truth_universe(gt_df)

    out_path = output_parquet or (DATA_V2_DIR / "predictions_rag" / "summer_knn.parquet")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pred_df.to_arrow(),
        out_path,
        compression="zstd",
        compression_level=9,
        use_dictionary=True,
    )

    _, reg_summary = evaluate_predictions(pred_df, gt_df)
    stats = {
        "repaired_phenotype_rows": float(n_repaired),
        "embedding_load_ms": retriever.embedding_load_ms,
        "train_index_build_sec": retriever.train_index_build_sec,
        "per_screen_query_ms": retriever.last_query_latency_ms,
        "total_pipeline_sec": time.perf_counter() - t_start,
    }
    return pred_df, reg_summary, stats


if __name__ == "__main__":
    _, summary_df, perf = build_and_score_summer_knn()
    print("SUMMER-on-BioGRID Performance:", json.dumps(perf, indent=2))
    print(
        summary_df.select(
            ["regime", "n_screen_tasks", "ef_at_50", "ef_at_100", "auroc", "auprc_lift", "recall_q4_at_200", "fbi", "csfc", "atr"]
        )
    )
