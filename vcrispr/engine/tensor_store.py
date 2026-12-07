"""32-Thread BioGRID Pre-Tensorizer, Train-only Co-Essentiality SVD & VRAM Tensor Store.

Replaces the 2025 Python-dict ScreenDataset (22.44 GB and 143.4 s startup, as measured in 2025
with the 2025 loader; see the figure 3 caption of the report)
with a 236.23 MB binary CSR observation store + float16 whitened multimodal lookup tables
pinned directly in RTX 4070 Ti VRAM (<0.15s load, 0 B/epoch host-to-device copy).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from scipy import sparse
from scipy.sparse.linalg import svds
from sklearn.feature_extraction.text import TfidfVectorizer
import torch

from vcrispr import ARCHIVE_ACL_DIR, DATA_V2_DIR
from vcrispr.benchmark.screen_scoring import (
    determine_screen_directions,
    extract_biogrid_signed_scores,
)

# Observation bitflags (uint8)
FLAG_HIT_YES: int = 1 << 0       # Raw BioGRID HIT == "YES"
FLAG_POS_HIT: int = 1 << 1       # Significant positive-tail (+1) hit
FLAG_NEG_HIT: int = 1 << 2       # Significant negative-tail (-1) hit
FLAG_BIDIR_OR: int = 1 << 3      # Bidirectional / "OR" screen
FLAG_PU_HIT_ONLY: int = 1 << 4   # FULL_SIZE_AVAILABLE == False (219 PU screens)
FLAG_MAPPED_GENE: int = 1 << 5   # Mapped to canonical H+M gene_catalog (0..46845)
FLAG_AUX_SPECIES: int = 1 << 6   # Ortholog-mapped auxiliary species (e.g. C. sabaeus Vero-E6)

UNMAPPED_GENE_SENTINEL: int = 65535

MODALITY_ORDER: tuple[str, ...] = ("Knockout", "Activation", "Inhibition", "Perturbation")
MODALITY_TO_IDX: dict[str, int] = {m: i for i, m in enumerate(MODALITY_ORDER)}


def _all_but_the_top_whiten(
    mat: np.ndarray,
    fit_mask: np.ndarray | None = None,
    n_remove_pcs: int = 3,
) -> np.ndarray:
    """Remove mean and top anisotropic principal components (Mu & Viswanath 2018), then L2-normalize."""
    x = np.asarray(mat, dtype=np.float32)
    ref = x[fit_mask] if (fit_mask is not None and np.any(fit_mask)) else x
    mu = np.mean(ref, axis=0, keepdims=True)
    xc = x - mu
    ref_c = ref - mu

    if n_remove_pcs > 0 and ref_c.shape[0] > n_remove_pcs + 2:
        # Compute top principal directions via thin Gram/covariance SVD on subsample if huge
        if ref_c.shape[0] > 12000:
            rng = np.random.default_rng(42)
            sub_idx = rng.choice(ref_c.shape[0], size=12000, replace=False)
            sample = ref_c[sub_idx]
        else:
            sample = ref_c
        # SVD: sample = U S Vt -> top right singular vectors Vt[:n_remove_pcs]
        _, _, vt = np.linalg.svd(sample, full_matrices=False)
        top_dirs = vt[:n_remove_pcs]  # (k, d)
        proj = (xc @ top_dirs.T) @ top_dirs
        xc = xc - proj

    norms = np.linalg.norm(xc, axis=1, keepdims=True)
    xc = xc / np.maximum(norms, 1e-8)
    return xc.astype(np.float16)


def _synthesize_missing_text_embeddings(
    known_texts: list[str],
    known_vecs: np.ndarray,
    query_texts: list[str],
    top_k: int = 8,
    temp: float = 0.12,
) -> np.ndarray:
    """Zero-API-cost n-gram TF-IDF kernel synthesizer over existing text-embedding-3-large dictionary."""
    if not query_texts:
        return np.zeros((0, known_vecs.shape[1]), dtype=np.float32)

    vec_word = TfidfVectorizer(
        ngram_range=(1, 2),
        lowercase=True,
        sublinear_tf=True,
        min_df=1,
    )
    vec_char = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        lowercase=True,
        sublinear_tf=True,
        min_df=1,
    )
    all_texts = known_texts + query_texts
    xw = vec_word.fit_transform(all_texts)
    xc = vec_char.fit_transform(all_texts)
    n_known = len(known_texts)

    sim = 0.65 * (xw[n_known:] @ xw[:n_known].T).toarray() + 0.35 * (
        xc[n_known:] @ xc[:n_known].T
    ).toarray()

    out = np.zeros((len(query_texts), known_vecs.shape[1]), dtype=np.float32)
    global_mean = np.mean(known_vecs, axis=0)
    global_mean /= max(float(np.linalg.norm(global_mean)), 1e-8)

    for i in range(len(query_texts)):
        row_sim = sim[i]
        max_s = float(np.max(row_sim)) if row_sim.size > 0 else 0.0
        if max_s <= 1e-6:
            out[i] = global_mean
            continue
        k_eff = min(top_k, row_sim.size)
        top_idx = np.argpartition(row_sim, -k_eff)[-k_eff:]
        s_sub = row_sim[top_idx]
        keep = s_sub > 0.02
        if not np.any(keep):
            keep = np.ones_like(s_sub, dtype=bool)
        top_idx = top_idx[keep]
        s_sub = s_sub[keep]
        weights = np.exp((s_sub - np.max(s_sub)) / temp)
        weights /= np.sum(weights)
        comb = weights @ known_vecs[top_idx]
        nrm = float(np.linalg.norm(comb))
        out[i] = comb / max(nrm, 1e-8)
    return out


def _sanitize_screen_query_text(row: dict[str, Any]) -> str:
    """Construct screen phenotype description strictly without post-cutoff ground-truth mechanism spoilers."""
    sid = int(row["screen_id"])
    if sid == -18:
        # Strip hindsight mechanism note ('targeting IMPDH2/de novo guanine biosynthesis') for ungrounded Stage-1 honesty
        return "gliocidin sensitivity vs resistance in mouse glioblastoma cells. Condition: gliocidin."
    if sid == -17:
        return "resistance vs sensitivity to in vivo PD-1 blockade immunotherapy in mouse lung carcinoma."
    pnotes = str(row.get("phenotype_notes") or "").strip()
    if pnotes:
        return pnotes
    return f"{row.get('phenotype', '')}. {row.get('notes', '')}".strip()


def _parse_one_biogrid_screen(
    args: tuple[
        int,
        dict[str, Any],
        Path,
        dict[int, int],
        dict[str, int],
        dict[str, int],
        dict[str, int],
    ]
) -> dict[str, Any]:
    """Worker function parsing one BioGRID screen TSV into compact typed numpy arrays."""
    (
        slot_idx,
        meta,
        tsv_path,
        entrez_to_gidx,
        hs_sym_to_gidx,
        mm_sym_to_gidx,
        hs_alias_to_gidx,
    ) = args

    sid = int(meta["screen_id"])
    taxid = int(meta["species_taxid"])
    has_or = bool(meta["has_or_criteria"])
    full_avail = bool(meta["full_size_available"])
    is_aux = taxid not in (9606, 10090)

    df = pd.read_csv(tsv_path, sep="\t", low_memory=False)
    n = len(df)
    if n == 0:
        return {
            "slot_idx": slot_idx,
            "screen_id": sid,
            "n_rows": 0,
            "gene_idx": np.zeros(0, dtype=np.uint16),
            "z_signed": np.zeros(0, dtype=np.float16),
            "conf_weight": np.zeros(0, dtype=np.float16),
            "flags": np.zeros(0, dtype=np.uint8),
            "has_true_sign": False,
            "directions": [1],
        }

    z_signed_f32, has_true_sign = extract_biogrid_signed_scores(meta, df)
    raw_hit = (df["HIT"].astype(str).str.upper() == "YES").to_numpy(dtype=bool)
    dirs = determine_screen_directions(meta, z_signed_f32, raw_hit, has_true_sign)

    # Map IDENTIFIER_ID / OFFICIAL_SYMBOL to canonical gene_idx (0..46845) or 65535 sentinel
    id_vals = pd.to_numeric(df["IDENTIFIER_ID"], errors="coerce").fillna(-1).to_numpy(dtype=np.int64)
    syms = df["OFFICIAL_SYMBOL"].fillna("").astype(str).str.strip().str.upper().tolist()

    gidx = np.full(n, UNMAPPED_GENE_SENTINEL, dtype=np.uint16)
    if not is_aux:
        sym_map = hs_sym_to_gidx if taxid == 9606 else mm_sym_to_gidx
        for i in range(n):
            eid = int(id_vals[i])
            mapped = entrez_to_gidx.get(eid)
            if mapped is None:
                mapped = sym_map.get(syms[i])
            if mapped is not None:
                gidx[i] = mapped
    else:
        # Cross-species ortholog projection (e.g., C. sabaeus Vero-E6 -> Human protein-coding orthologs)
        for i in range(n):
            s_up = syms[i]
            if not s_up or s_up.startswith("LOC"):
                continue
            mapped = hs_sym_to_gidx.get(s_up)
            if mapped is None:
                mapped = hs_alias_to_gidx.get(s_up)
            if mapped is not None:
                gidx[i] = mapped

    # Build directional hit flags consistent with VirtualCRISPR-Bench v2
    if has_true_sign:
        pos_hit = raw_hit & (z_signed_f32 > 0.0)
        neg_hit = raw_hit & (z_signed_f32 < 0.0)
    else:
        pos_hit = raw_hit if (1 in dirs and -1 not in dirs) else np.zeros(n, dtype=bool)
        neg_hit = raw_hit if (-1 in dirs and 1 not in dirs) else np.zeros(n, dtype=bool)

    flags = np.zeros(n, dtype=np.uint8)
    flags |= raw_hit.astype(np.uint8) * FLAG_HIT_YES
    flags |= pos_hit.astype(np.uint8) * FLAG_POS_HIT
    flags |= neg_hit.astype(np.uint8) * FLAG_NEG_HIT
    if has_or or len(dirs) == 2:
        flags |= FLAG_BIDIR_OR
    if not full_avail:
        flags |= FLAG_PU_HIT_ONLY
    flags |= (gidx < UNMAPPED_GENE_SENTINEL).astype(np.uint8) * FLAG_MAPPED_GENE
    if is_aux:
        flags |= FLAG_AUX_SPECIES

    conf_w = (
        1.0
        + 2.5 * raw_hit.astype(np.float32)
        + 0.4 * np.minimum(np.abs(z_signed_f32), 4.5)
    ).astype(np.float16)

    return {
        "slot_idx": slot_idx,
        "screen_id": sid,
        "n_rows": n,
        "gene_idx": gidx,
        "z_signed": z_signed_f32.astype(np.float16),
        "conf_weight": conf_w,
        "flags": flags,
        "has_true_sign": bool(has_true_sign),
        "directions": [int(d) for d in dirs],
    }


@dataclass
class VRAMTensorStore:
    """Memory-mapped GPU/CPU-resident CSR observation store and whitened multimodal lookup tables."""

    device: torch.device
    load_time_ms: float
    vram_bytes: int
    obs_store_bytes: int
    entity_table_bytes: int

    # Screen-level metadata & CSR pointers (1,984 total screen slots: 0..1981 BioGRID, 1982..1983 frontier)
    screen_ids: np.ndarray               # int32[S]
    screen_id_to_slot: dict[int, int]
    splits: list[str]
    species_taxids: np.ndarray           # int32[S]
    modality_idx: torch.Tensor           # int64[S] on device
    full_size_available: np.ndarray      # bool[S]
    has_or_criteria: np.ndarray          # bool[S]
    has_true_sign: np.ndarray            # bool[S]
    screen_ptr: torch.Tensor             # int64[S+1] on device (CSR row pointers)

    # CSR observation columns across all 26,248,192 BioGRID rows
    obs_gene_idx: torch.Tensor           # int32/uint16 -> int64/int32 on device
    obs_screen_slot: torch.Tensor        # int16/uint16 on device
    obs_z_signed: torch.Tensor           # float16 on device
    obs_conf_weight: torch.Tensor        # float16 on device
    obs_flags: torch.Tensor              # uint8 on device

    # Multimodal Gene Lookup Tables (46,846 canonical H+M genes)
    gene_entrez_ids: np.ndarray          # int32[46846]
    entrez_to_gidx: dict[int, int]
    gene_species_taxid: np.ndarray       # int32[46846]
    gene_fame_quartile: np.ndarray       # uint8[46846]
    gene_is_sparse_text: torch.Tensor    # bool[46846] on device
    gene_emb_raw: torch.Tensor           # float16[46846, 3072] on device
    gene_emb_sum: torch.Tensor           # float16[46846, 3072] on device
    gene_coess_svd: torch.Tensor         # float16[46846, 64] on device (strictly train <= 2021!)
    gene_prior_stats: torch.Tensor       # float16[46846, 20] on device (strictly train <= 2021!)

    # Screen Context Lookup Tables (S = 1,984 screens)
    screen_pheno_raw: torch.Tensor       # float16[S, 3072] on device
    screen_pheno_sum: torch.Tensor       # float16[S, 3072] on device
    screen_cell_raw: torch.Tensor        # float16[S, 3072] on device
    screen_cell_sum: torch.Tensor        # float16[S, 3072] on device
    modality_emb_raw: torch.Tensor       # float16[4, 3072] on device
    modality_emb_sum: torch.Tensor       # float16[4, 3072] on device

    # Pre-built train-only task table
    train_tasks_df: pl.DataFrame
    manifest: dict[str, Any]

    # Optional external biological gene priors (ESM-2 650M, DepMap 21Q4, STRING v11.5)
    gene_ext_esm2: torch.Tensor | None = None     # float16[46846, 1280] on device
    gene_ext_depmap: torch.Tensor | None = None   # float16[46846, 35] on device
    gene_ext_string: torch.Tensor | None = None   # float16[46846, 65] on device
    gene_ext_avail: torch.Tensor | None = None    # float16[46846, 3] [depmap, string, esm] on device


def _build_external_gene_tables(
    entrez_ids: np.ndarray,
    train_observed_genes: np.ndarray,
    ext_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Align ESM-2, DepMap 21Q4, and STRING v11.5 features with train-only centering/scaling."""
    e_dir = ext_dir or (DATA_V2_DIR.parent / "data_external")
    n_genes = entrez_ids.size
    entrez_to_idx = {int(e): i for i, e in enumerate(entrez_ids)}

    gene_ext_esm2 = np.zeros((n_genes, 1280), dtype=np.float16)
    gene_ext_depmap = np.zeros((n_genes, 35), dtype=np.float16)
    gene_ext_string = np.zeros((n_genes, 65), dtype=np.float16)
    has_depmap = np.zeros(n_genes, dtype=bool)
    has_string = np.zeros(n_genes, dtype=bool)
    has_esm = np.zeros(n_genes, dtype=bool)

    esm_meta_p = e_dir / "esm2_gene.parquet"
    esm_emb_p = e_dir / "esm2_gene_emb.npy"
    if esm_meta_p.exists() and esm_emb_p.exists():
        esm_df = pl.read_parquet(esm_meta_p)
        esm_emb = np.load(esm_emb_p, mmap_mode="r")
        raw_esm = np.zeros((n_genes, 1280), dtype=np.float32)
        for row_idx, eid_v in zip(esm_df["row"].to_list(), esm_df["entrez_id"].to_list()):
            gi = entrez_to_idx.get(int(eid_v))
            if gi is not None and 0 <= int(row_idx) < esm_emb.shape[0]:
                raw_esm[gi] = esm_emb[int(row_idx)]
                has_esm[gi] = True
        raw_esm = np.nan_to_num(raw_esm, nan=0.0, posinf=0.0, neginf=0.0)
        fit_esm = train_observed_genes & has_esm
        if np.any(fit_esm):
            esm_mu = raw_esm[fit_esm].mean(axis=0, keepdims=True)
            raw_esm[has_esm] = raw_esm[has_esm] - esm_mu
        norms = np.linalg.norm(raw_esm, axis=1, keepdims=True)
        present_norm = np.where(has_esm[:, None], np.maximum(norms, 1e-6), 1.0)
        raw_esm = (raw_esm / present_norm) * has_esm[:, None].astype(np.float32)
        gene_ext_esm2 = np.clip(raw_esm, -10.0, 10.0).astype(np.float16)
        del raw_esm

    ext_pq = e_dir / "gene_features_external.parquet"
    if ext_pq.exists():
        gf = pl.read_parquet(ext_pq)
        row_eids = gf["entrez_id"].to_list()
        g_idxs = np.array([entrez_to_idx.get(int(e), -1) for e in row_eids], dtype=np.int64)
        valid = g_idxs >= 0
        v_gi = g_idxs[valid]

        dep_arr = np.zeros((n_genes, 35), dtype=np.float32)
        str_arr = np.zeros((n_genes, 65), dtype=np.float32)

        dep_mean = np.nan_to_num(gf["depmap_mean"].fill_null(0.0).to_numpy()[valid], nan=0.0)
        dep_sd = np.nan_to_num(gf["depmap_sd"].fill_null(0.0).to_numpy()[valid], nan=0.0)
        dep_frac = np.nan_to_num(gf["depmap_frac_lt_m05"].fill_null(0.0).to_numpy()[valid], nan=0.0)
        dep_svd = np.stack(
            [
                np.zeros(32, dtype=np.float32) if x is None else np.asarray(x, dtype=np.float32)
                for x in gf["depmap_svd"].to_list()
            ],
            axis=0,
        )[valid]
        dep_block = np.column_stack([dep_mean, dep_sd, dep_frac, dep_svd]).astype(np.float32)
        dep_arr[v_gi] = np.nan_to_num(dep_block, nan=0.0, posinf=0.0, neginf=0.0)
        has_depmap[v_gi] = gf["has_depmap"].fill_null(False).to_numpy()[valid].astype(bool)

        fit_dep = train_observed_genes & has_depmap
        if np.any(fit_dep):
            sc_mu = dep_arr[fit_dep, :3].mean(axis=0, keepdims=True)
            sc_sd = np.maximum(dep_arr[fit_dep, :3].std(axis=0, keepdims=True), 1e-4)
            dep_arr[has_depmap, :3] = (dep_arr[has_depmap, :3] - sc_mu) / sc_sd
            svd_rms = float(np.sqrt(np.mean(dep_arr[fit_dep, 3:] ** 2)))
            dep_arr[has_depmap, 3:] = dep_arr[has_depmap, 3:] / max(svd_rms, 1e-4)
        dep_arr[~has_depmap] = 0.0
        gene_ext_depmap = np.clip(dep_arr, -10.0, 10.0).astype(np.float16)

        str_deg = np.nan_to_num(gf["string_log_degree"].fill_null(0.0).to_numpy()[valid], nan=0.0)
        str_spec = np.stack(
            [
                np.zeros(64, dtype=np.float32) if x is None else np.asarray(x, dtype=np.float32)
                for x in gf["string_spec"].to_list()
            ],
            axis=0,
        )[valid]
        str_block = np.column_stack([str_deg, str_spec]).astype(np.float32)
        str_arr[v_gi] = np.nan_to_num(str_block, nan=0.0, posinf=0.0, neginf=0.0)
        has_string[v_gi] = gf["has_string"].fill_null(False).to_numpy()[valid].astype(bool)

        fit_str = train_observed_genes & has_string
        if np.any(fit_str):
            deg_mu = float(str_arr[fit_str, 0].mean())
            deg_sd = max(float(str_arr[fit_str, 0].std()), 1e-4)
            str_arr[has_string, 0] = (str_arr[has_string, 0] - deg_mu) / deg_sd
            # Scale normalized adjacency eigenvectors from O(1/sqrt(N)) to O(1) before fp16 cast.
            spec_rms = float(np.sqrt(np.mean(str_arr[fit_str, 1:] ** 2)))
            str_arr[has_string, 1:] = str_arr[has_string, 1:] / max(spec_rms, 1e-6)
        str_arr[~has_string] = 0.0
        gene_ext_string = np.clip(str_arr, -10.0, 10.0).astype(np.float16)

    gene_ext_avail = np.stack(
        [has_depmap, has_string, has_esm],
        axis=1,
    ).astype(np.float16)

    ext_info = {
        "n_genes_depmap": int(has_depmap.sum()),
        "n_genes_string": int(has_string.sum()),
        "n_genes_esm2": int(has_esm.sum()),
        "train_only_standardization": True,
    }
    return gene_ext_esm2, gene_ext_depmap, gene_ext_string, gene_ext_avail, ext_info


def build_tensor_store(
    out_dir: Path | None = None,
    *,
    max_workers: int = 32,
    svd_components: int = 64,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Build the binary CSR observation store, whitened fp16 tables, and train-only Co-Essentiality SVD."""
    store_dir = out_dir or (DATA_V2_DIR / "tensor_store")
    store_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = store_dir / "manifest.json"
    if manifest_path.exists() and (store_dir / "gene_ext_esm2.npy").exists() and not force_rebuild:
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()

    # 1. Load canonical gene_catalog & screens_meta
    gc_df = pl.read_parquet(DATA_V2_DIR / "gene_catalog.parquet").sort("gene_idx")
    sm_df = pl.read_parquet(DATA_V2_DIR / "screens_meta.parquet")
    # Put positive BioGRID screen_ids first sorted ascending, then negative synthetic frontier IDs (-17, -18)
    sm_pos = sm_df.filter(pl.col("screen_id") > 0).sort("screen_id")
    sm_neg = sm_df.filter(pl.col("screen_id") < 0).sort("screen_id", descending=True)
    sm_df = pl.concat([sm_pos, sm_neg], how="vertical")

    n_genes = gc_df.height
    n_screens = sm_df.height
    assert n_genes == 46846, f"Expected 46,846 canonical H+M genes, got {n_genes}"

    entrez_ids = gc_df["entrez_id"].to_numpy()
    g_taxids = gc_df["species_taxid"].to_numpy()
    g_symbols = gc_df["official_symbol"].to_list()
    g_aliases = gc_df["aliases"].to_list()
    entrez_to_gidx = {int(eid): idx for idx, eid in enumerate(entrez_ids)}

    hs_sym_to_gidx: dict[str, int] = {}
    mm_sym_to_gidx: dict[str, int] = {}
    hs_alias_to_gidx: dict[str, int] = {}
    mm_alias_to_gidx: dict[str, int] = {}

    for idx in range(n_genes):
        sym_u = str(g_symbols[idx]).strip().upper()
        tax = int(g_taxids[idx])
        if tax == 9606:
            if sym_u:
                hs_sym_to_gidx[sym_u] = idx
            for al in g_aliases[idx]:
                al_u = str(al).strip().upper()
                if al_u and al_u not in hs_alias_to_gidx:
                    hs_alias_to_gidx[al_u] = idx
        elif tax == 10090:
            if sym_u:
                mm_sym_to_gidx[sym_u] = idx
            for al in g_aliases[idx]:
                al_u = str(al).strip().upper()
                if al_u and al_u not in mm_alias_to_gidx:
                    mm_alias_to_gidx[al_u] = idx

    # Backfill symbol dictionaries with aliases where unambiguous
    for k, v in hs_alias_to_gidx.items():
        hs_sym_to_gidx.setdefault(k, v)
    for k, v in mm_alias_to_gidx.items():
        mm_sym_to_gidx.setdefault(k, v)

    # 2. Parse all 1,982 BioGRID screen TSVs in parallel across 32 threads
    screens_dir = ARCHIVE_ACL_DIR / "data" / "screens"
    sm_records = sm_df.to_dicts()
    work_items = []
    for slot_idx, rec in enumerate(sm_records):
        sid = int(rec["screen_id"])
        if sid > 0:
            tsv_path = screens_dir / f"BIOGRID-ORCS-SCREEN_{sid}-1.1.16.screen.tab.txt"
            work_items.append(
                (
                    slot_idx,
                    rec,
                    tsv_path,
                    entrez_to_gidx,
                    hs_sym_to_gidx,
                    mm_sym_to_gidx,
                    hs_alias_to_gidx,
                )
            )

    t_parse_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        parsed_biogrid = list(pool.map(_parse_one_biogrid_screen, work_items))
    t_parse_sec = time.perf_counter() - t_parse_start

    # Assemble contiguous CSR observation store across all 1,984 screen slots
    slot_results: dict[int, dict[str, Any]] = {res["slot_idx"]: res for res in parsed_biogrid}
    screen_ptr = np.zeros(n_screens + 1, dtype=np.int32)
    has_true_sign_arr = np.zeros(n_screens, dtype=bool)
    inferred_dirs: list[list[int]] = []

    for slot_idx in range(n_screens):
        if slot_idx in slot_results:
            res = slot_results[slot_idx]
            screen_ptr[slot_idx + 1] = screen_ptr[slot_idx] + int(res["n_rows"])
            has_true_sign_arr[slot_idx] = bool(res["has_true_sign"])
            inferred_dirs.append(res["directions"])
        else:
            # Frontier test screens (-17, -18): NEVER stored in BioGRID training CSR store
            screen_ptr[slot_idx + 1] = screen_ptr[slot_idx]
            has_true_sign_arr[slot_idx] = True
            inferred_dirs.append([-1, 1])

    total_obs = int(screen_ptr[-1])
    obs_gene_idx = np.empty(total_obs, dtype=np.uint16)
    obs_screen_slot = np.empty(total_obs, dtype=np.uint16)
    obs_z_signed = np.empty(total_obs, dtype=np.float16)
    obs_conf_weight = np.empty(total_obs, dtype=np.float16)
    obs_flags = np.empty(total_obs, dtype=np.uint8)

    for slot_idx, res in slot_results.items():
        s0 = int(screen_ptr[slot_idx])
        s1 = int(screen_ptr[slot_idx + 1])
        if s1 > s0:
            obs_gene_idx[s0:s1] = res["gene_idx"]
            obs_screen_slot[s0:s1] = slot_idx
            obs_z_signed[s0:s1] = res["z_signed"]
            obs_conf_weight[s0:s1] = res["conf_weight"]
            obs_flags[s0:s1] = res["flags"]

    # 3. Strict Split Verification & Training Task Table Construction
    allowed_train_splits = {"train", "train_aux_species"}
    forbidden_splits = {"cal_2022", "test_ood", "quarantined_sibling", "quarantined_aux"}

    # Empirical hit-rate priors by (crispr_modality, direction) strictly on full-genome 'train' screens
    mod_dir_rates: dict[tuple[str, int], list[float]] = {}
    for slot_idx, rec in enumerate(sm_records):
        if rec["split"] != "train" or not rec["full_size_available"]:
            continue
        s0, s1 = int(screen_ptr[slot_idx]), int(screen_ptr[slot_idx + 1])
        if s1 <= s0:
            continue
        fl = obs_flags[s0:s1]
        valid = (fl & FLAG_MAPPED_GENE) != 0
        n_v = int(np.sum(valid))
        if n_v < 500:
            continue
        mod = str(rec["crispr_modality"])
        for d in inferred_dirs[slot_idx]:
            hit_bit = FLAG_POS_HIT if d == 1 else FLAG_NEG_HIT
            n_h = int(np.sum(valid & ((fl & hit_bit) != 0)))
            if n_h > 0:
                mod_dir_rates.setdefault((mod, int(d)), []).append(n_h / n_v)

    median_prior = {
        k: float(np.clip(np.median(v), 0.002, 0.10)) for k, v in mod_dir_rates.items()
    }

    train_task_rows: list[dict[str, Any]] = []
    train_observed_genes = np.zeros(n_genes, dtype=bool)

    for slot_idx, rec in enumerate(sm_records):
        sp = str(rec["split"])
        if sp not in allowed_train_splits:
            continue
        assert sp not in forbidden_splits, f"Leakage violation on split={sp}"
        s0, s1 = int(screen_ptr[slot_idx]), int(screen_ptr[slot_idx + 1])
        if s1 <= s0:
            continue
        g_slice = obs_gene_idx[s0:s1]
        fl_slice = obs_flags[s0:s1]
        valid_mask = g_slice < UNMAPPED_GENE_SENTINEL
        n_valid = int(np.sum(valid_mask))
        if n_valid < 15:
            continue
        train_observed_genes[g_slice[valid_mask]] = True

        mod = str(rec["crispr_modality"])
        for d in inferred_dirs[slot_idx]:
            hit_bit = FLAG_POS_HIT if d == 1 else FLAG_NEG_HIT
            opp_bit = FLAG_NEG_HIT if d == 1 else FLAG_POS_HIT
            n_pos = int(np.sum(valid_mask & ((fl_slice & hit_bit) != 0)))
            n_opp = int(np.sum(valid_mask & ((fl_slice & opp_bit) != 0)))
            if n_pos == 0:
                continue
            prior_pi = median_prior.get((mod, int(d)), 0.015)
            train_task_rows.append(
                {
                    "slot_idx": int(slot_idx),
                    "screen_id": int(rec["screen_id"]),
                    "pmid": str(rec["pmid"]),
                    "split": sp,
                    "species_taxid": int(rec["species_taxid"]),
                    "crispr_modality": mod,
                    "modality_idx": int(MODALITY_TO_IDX.get(mod, 0)),
                    "direction": int(d),
                    "is_bidirectional": bool(len(inferred_dirs[slot_idx]) == 2 or rec["has_or_criteria"]),
                    "has_true_sign": bool(has_true_sign_arr[slot_idx]),
                    "is_pu_screen": not bool(rec["full_size_available"]),
                    "is_aux_species": sp == "train_aux_species",
                    "n_valid_genes": n_valid,
                    "n_pos_hits": n_pos,
                    "n_opp_hits": n_opp,
                    "pu_prior_pi": float(prior_pi),
                }
            )

    train_tasks_df = pl.DataFrame(train_task_rows)

    # Double-check zero PMID overlap between train_tasks_df and cal_2022 / test_ood
    eval_pmids = set(
        sm_df.filter(pl.col("split").is_in(["cal_2022", "test_ood"]))["pmid"].to_list()
    )
    train_pmids = set(train_tasks_df["pmid"].to_list())
    overlap_pmids = train_pmids & eval_pmids
    assert len(overlap_pmids) == 0, f"CRITICAL PMID LEAKAGE DETECTED: {overlap_pmids}"

    # 4. Train-only Mammalian Ortholog-Aligned Co-Essentiality SVD (64-d) & Empirical Gene Priors (20-d)
    # Build shared mammalian ortholog index (uniting Human 9606 & Mouse 10090 1:1 symbol orthologs)
    sym_to_ortho: dict[str, int] = {}
    gene_to_ortho = np.zeros(n_genes, dtype=np.int32)
    for idx in range(n_genes):
        sym_u = str(g_symbols[idx]).strip().upper()
        key = sym_u if sym_u else f"__GENE_{idx}"
        if key not in sym_to_ortho:
            sym_to_ortho[key] = len(sym_to_ortho)
        gene_to_ortho[idx] = sym_to_ortho[key]
    n_ortho = len(sym_to_ortho)

    # Accumulate strictly on split in {'train', 'train_aux_species'} (YEAR <= 2021, PMID-disjoint!)
    svd_rows: list[np.ndarray] = []
    svd_cols: list[np.ndarray] = []
    svd_vals: list[np.ndarray] = []
    n_svd_screens = 0

    # Per-gene and per-ortholog statistics accumulators
    g_cnt = np.zeros(n_genes, dtype=np.float32)
    g_pos_hits = np.zeros(n_genes, dtype=np.float32)
    g_neg_hits = np.zeros(n_genes, dtype=np.float32)
    g_z_sum = np.zeros(n_genes, dtype=np.float32)
    g_z_sq = np.zeros(n_genes, dtype=np.float32)
    g_ko_cnt = np.zeros(n_genes, dtype=np.float32)
    g_ko_z_sum = np.zeros(n_genes, dtype=np.float32)
    g_ko_dep_strong = np.zeros(n_genes, dtype=np.float32)  # z < -1.645 pan-essentiality indicator

    o_cnt = np.zeros(n_ortho, dtype=np.float32)
    o_pos_hits = np.zeros(n_ortho, dtype=np.float32)
    o_neg_hits = np.zeros(n_ortho, dtype=np.float32)
    o_z_sum = np.zeros(n_ortho, dtype=np.float32)
    o_z_sq = np.zeros(n_ortho, dtype=np.float32)
    o_ko_cnt = np.zeros(n_ortho, dtype=np.float32)
    o_ko_z_sum = np.zeros(n_ortho, dtype=np.float32)
    o_ko_dep_strong = np.zeros(n_ortho, dtype=np.float32)
    o_act_cnt = np.zeros(n_ortho, dtype=np.float32)
    o_act_z_sum = np.zeros(n_ortho, dtype=np.float32)
    o_inh_cnt = np.zeros(n_ortho, dtype=np.float32)
    o_inh_z_sum = np.zeros(n_ortho, dtype=np.float32)

    for slot_idx, rec in enumerate(sm_records):
        sp = str(rec["split"])
        if sp not in allowed_train_splits:
            continue
        s0, s1 = int(screen_ptr[slot_idx]), int(screen_ptr[slot_idx + 1])
        if s1 <= s0:
            continue
        g_sl = obs_gene_idx[s0:s1]
        z_sl = obs_z_signed[s0:s1].astype(np.float32)
        fl_sl = obs_flags[s0:s1]
        valid = g_sl < UNMAPPED_GENE_SENTINEL
        if not np.any(valid):
            continue

        gv = g_sl[valid].astype(np.int32)
        zv = z_sl[valid]
        flv = fl_sl[valid]
        ov = gene_to_ortho[gv]

        is_full = bool(rec["full_size_available"])
        mod = str(rec["crispr_modality"])
        w_sp = 0.65 if sp == "train_aux_species" else 1.0

        # Deduplicate within screen if multiple isoforms/probes mapped to same gene_idx
        _, uniq_pos = np.unique(gv, return_index=True)
        gv = gv[uniq_pos]
        zv = zv[uniq_pos]
        flv = flv[uniq_pos]
        ov = ov[uniq_pos]

        if is_full and gv.size >= 500:
            svd_rows.append(np.full(ov.size, n_svd_screens, dtype=np.int32))
            svd_cols.append(ov)
            svd_vals.append(zv * w_sp)
            n_svd_screens += 1

            if sp == "train":
                g_cnt[gv] += 1.0
                g_pos_hits[gv] += ((flv & FLAG_POS_HIT) != 0).astype(np.float32)
                g_neg_hits[gv] += ((flv & FLAG_NEG_HIT) != 0).astype(np.float32)
                g_z_sum[gv] += zv
                g_z_sq[gv] += zv * zv
                if mod == "Knockout":
                    g_ko_cnt[gv] += 1.0
                    g_ko_z_sum[gv] += zv
                    g_ko_dep_strong[gv] += (zv < -1.645).astype(np.float32)

            o_cnt[ov] += w_sp
            o_pos_hits[ov] += w_sp * ((flv & FLAG_POS_HIT) != 0).astype(np.float32)
            o_neg_hits[ov] += w_sp * ((flv & FLAG_NEG_HIT) != 0).astype(np.float32)
            o_z_sum[ov] += w_sp * zv
            o_z_sq[ov] += w_sp * (zv * zv)
            if mod == "Knockout":
                o_ko_cnt[ov] += w_sp
                o_ko_z_sum[ov] += w_sp * zv
                o_ko_dep_strong[ov] += w_sp * (zv < -1.645).astype(np.float32)
            elif mod == "Activation":
                o_act_cnt[ov] += w_sp
                o_act_z_sum[ov] += w_sp * zv
            elif mod == "Inhibition":
                o_inh_cnt[ov] += w_sp
                o_inh_z_sum[ov] += w_sp * zv

    # Compute 64-d TruncatedSVD over the train-only Mammalian Ortholog Co-Essentiality Matrix
    mat_svd = sparse.csr_matrix(
        (
            np.concatenate(svd_vals),
            (np.concatenate(svd_rows), np.concatenate(svd_cols)),
        ),
        shape=(n_svd_screens, n_ortho),
        dtype=np.float32,
    )
    k_svd = min(svd_components, min(mat_svd.shape) - 2)
    _, s_vals, vt_svd = svds(mat_svd, k=k_svd, random_state=42)
    order_svd = np.argsort(-s_vals)
    s_vals = s_vals[order_svd]
    vt_svd = vt_svd[order_svd]  # (k_svd, n_ortho)
    # Energy-weighted gene embeddings: V * sqrt(S), row-standardized
    ortho_coess = (vt_svd.T * np.sqrt(np.maximum(s_vals, 1e-6))[None, :]).astype(np.float32)
    ortho_norms = np.linalg.norm(ortho_coess, axis=1, keepdims=True)
    has_coess = (o_cnt > 0).astype(np.float32)[:, None]
    ortho_coess = (ortho_coess / np.maximum(ortho_norms, 1e-6)) * has_coess
    if k_svd < svd_components:
        ortho_coess = np.pad(ortho_coess, ((0, 0), (0, svd_components - k_svd)))
    gene_coess_svd = ortho_coess[gene_to_ortho].astype(np.float16)

    # 5. Load & Repair 3072-d Embeddings + Summary Sparsity Indicator ($0.00 API calls)
    emb_dir = ARCHIVE_ACL_DIR / "data" / "embeddings"
    sum_dir = ARCHIVE_ACL_DIR / "data" / "summaries"

    gh_raw = np.load(emb_dir / "genes_human.npy", allow_pickle=True).item()
    gm_raw = np.load(emb_dir / "genes_mouse.npy", allow_pickle=True).item()
    gh_sum = np.load(emb_dir / "summarized_genes_human.npy", allow_pickle=True).item()
    gm_sum = np.load(emb_dir / "summarized_genes_mouse.npy", allow_pickle=True).item()

    # Check GPT-4o gene summaries for corrupt/empty/dark-genome boilerplate ('no specific information')
    sparse_eids: set[int] = set()
    corrupt_eids: set[int] = set()
    for csv_name in ("genes_human.csv", "genes_mouse.csv"):
        gdf = pd.read_csv(sum_dir / csv_name)
        id_col = "IDENTIFIER_ID" if "IDENTIFIER_ID" in gdf.columns else gdf.columns[0]
        sum_col = [c for c in gdf.columns if "summarized" in c][0]
        for eid_v, txt_v in zip(
            pd.to_numeric(gdf[id_col], errors="coerce").fillna(-1),
            gdf[sum_col].fillna("").astype(str),
        ):
            eid_i = int(eid_v)
            if eid_i < 0:
                continue
            tl = txt_v.strip().lower()
            if len(tl) < 20 or "jsondecodeerror" in tl:
                corrupt_eids.add(eid_i)
                sparse_eids.add(eid_i)
            elif (
                "no specific information" in tl
                or "uncharacterized" in tl
                or "limited information" in tl
                or "not well-characterized" in tl
            ):
                sparse_eids.add(eid_i)

    raw_gene_mat = np.empty((n_genes, 3072), dtype=np.float32)
    sum_gene_mat = np.empty((n_genes, 3072), dtype=np.float32)
    is_sparse_text = np.zeros(n_genes, dtype=bool)

    for idx, eid in enumerate(entrez_ids):
        eid_i = int(eid)
        rv = gh_raw.get(eid_i)
        if rv is None:
            rv = gm_raw[eid_i]
        sv = gh_sum.get(eid_i)
        if sv is None:
            sv = gm_sum[eid_i]
        raw_gene_mat[idx] = rv
        # Repair corrupt summarized vector (e.g. BTNL8 = '**') with raw embedding fallback
        sum_gene_mat[idx] = rv if eid_i in corrupt_eids else sv
        is_sparse_text[idx] = eid_i in sparse_eids

    # All-but-the-Top whitening fit STRICTLY on train-observed genes
    gene_emb_raw = _all_but_the_top_whiten(raw_gene_mat, fit_mask=train_observed_genes, n_remove_pcs=3)
    gene_emb_sum = _all_but_the_top_whiten(sum_gene_mat, fit_mask=train_observed_genes, n_remove_pcs=3)
    del raw_gene_mat, sum_gene_mat, gh_raw, gm_raw, gh_sum, gm_sum

    # Assemble 20-d train-only quantitative functional prior features per gene
    prior_alpha = 10.0
    g_pos_rate = (g_pos_hits + 0.015 * prior_alpha) / (g_cnt + prior_alpha)
    g_neg_rate = (g_neg_hits + 0.020 * prior_alpha) / (g_cnt + prior_alpha)
    g_mean_z = g_z_sum / np.maximum(g_cnt, 1.0)
    g_var_z = np.maximum((g_z_sq / np.maximum(g_cnt, 1.0)) - g_mean_z**2, 0.0)
    g_std_z = np.sqrt(g_var_z)
    g_ko_mean_z = g_ko_z_sum / np.maximum(g_ko_cnt, 1.0)
    g_pan_ess = g_ko_dep_strong / np.maximum(g_ko_cnt, 1.0)

    o_g_cnt = o_cnt[gene_to_ortho]
    o_pos_rate = (o_pos_hits[gene_to_ortho] + 0.015 * prior_alpha) / (o_g_cnt + prior_alpha)
    o_neg_rate = (o_neg_hits[gene_to_ortho] + 0.020 * prior_alpha) / (o_g_cnt + prior_alpha)
    o_mean_z = o_z_sum[gene_to_ortho] / np.maximum(o_g_cnt, 1.0)
    o_var_z = np.maximum(
        (o_z_sq[gene_to_ortho] / np.maximum(o_g_cnt, 1.0)) - o_mean_z**2, 0.0
    )
    o_std_z = np.sqrt(o_var_z)
    o_ko_mean_z = o_ko_z_sum[gene_to_ortho] / np.maximum(o_ko_cnt[gene_to_ortho], 1.0)
    o_pan_ess = o_ko_dep_strong[gene_to_ortho] / np.maximum(o_ko_cnt[gene_to_ortho], 1.0)
    o_act_mean_z = o_act_z_sum[gene_to_ortho] / np.maximum(o_act_cnt[gene_to_ortho], 1.0)
    o_inh_mean_z = o_inh_z_sum[gene_to_ortho] / np.maximum(o_inh_cnt[gene_to_ortho], 1.0)

    gene_prior_stats = np.stack(
        [
            np.log1p(g_cnt) / 7.5,
            np.log1p(o_g_cnt) / 7.5,
            np.log(g_pos_rate / (1.0 - np.clip(g_pos_rate, 1e-5, 0.999))) / 4.0,
            np.log(g_neg_rate / (1.0 - np.clip(g_neg_rate, 1e-5, 0.999))) / 4.0,
            np.log(o_pos_rate / (1.0 - np.clip(o_pos_rate, 1e-5, 0.999))) / 4.0,
            np.log(o_neg_rate / (1.0 - np.clip(o_neg_rate, 1e-5, 0.999))) / 4.0,
            g_mean_z,
            g_std_z,
            g_ko_mean_z,
            g_pan_ess,
            o_mean_z,
            o_std_z,
            o_ko_mean_z,
            o_pan_ess,
            o_act_mean_z,
            o_inh_mean_z,
            (o_pos_rate - o_neg_rate) * 10.0,
            is_sparse_text.astype(np.float32),
            (g_taxids == 9606).astype(np.float32),
            (gc_df["fame_quartile"].to_numpy().astype(np.float32) - 2.5) / 1.5,
        ],
        axis=1,
    ).astype(np.float16)

    # 5b. Align ESM-2 650M, DepMap 21Q4, and STRING v11.5 priors with train-only scaling
    gene_ext_esm2, gene_ext_depmap, gene_ext_string, gene_ext_avail, ext_info = (
        _build_external_gene_tables(entrez_ids, train_observed_genes)
    )

    # 6. Build Screen Context Embeddings (Phenotype, Cell, Modality) with Zero-API Synthesis
    c_raw_dict = np.load(emb_dir / "cells.npy", allow_pickle=True).item()
    c_sum_dict = np.load(emb_dir / "summarized_cells.npy", allow_pickle=True).item()
    m_raw_dict = np.load(emb_dir / "methods.npy", allow_pickle=True).item()
    m_sum_dict = np.load(emb_dir / "summarized_methods.npy", allow_pickle=True).item()
    p_raw_dict = np.load(emb_dir / "phenotypes.npy", allow_pickle=True).item()
    p_sum_dict = np.load(emb_dir / "summarized_phenotypes.npy", allow_pickle=True).item()

    # Repair any corrupt phenotype summaries in summarized_phenotypes.npy using raw phenotypes.npy
    p_csv = pd.read_csv(sum_dir / "phenotypes.csv")
    corrupt_pheno_keys: set[str] = set()
    for pk, ps in zip(p_csv["PHENOTYPE_NOTES"].fillna(""), p_csv["PHENOTYPE_NOTES_summarized"].fillna("")):
        ps_l = str(ps).strip().lower()
        if len(ps_l) < 25 or "jsondecodeerror" in ps_l or "error" in ps_l[:30]:
            corrupt_pheno_keys.add(str(pk))

    known_p_keys = list(p_raw_dict.keys())
    known_p_raw = np.stack([np.asarray(p_raw_dict[k], dtype=np.float32) for k in known_p_keys], axis=0)
    known_p_sum = np.stack(
        [
            np.asarray(p_raw_dict[k] if k in corrupt_pheno_keys else p_sum_dict.get(k, p_raw_dict[k]), dtype=np.float32)
            for k in known_p_keys
        ],
        axis=0,
    )

    known_c_keys = list(c_raw_dict.keys())
    known_c_raw = np.stack([np.asarray(c_raw_dict[k], dtype=np.float32) for k in known_c_keys], axis=0)
    known_c_sum = np.stack([np.asarray(c_sum_dict[k], dtype=np.float32) for k in known_c_keys], axis=0)

    screen_pheno_raw_f32 = np.empty((n_screens, 3072), dtype=np.float32)
    screen_pheno_sum_f32 = np.empty((n_screens, 3072), dtype=np.float32)
    screen_cell_raw_f32 = np.empty((n_screens, 3072), dtype=np.float32)
    screen_cell_sum_f32 = np.empty((n_screens, 3072), dtype=np.float32)

    missing_p_slots: list[int] = []
    missing_p_queries: list[str] = []
    missing_c_slots: list[int] = []
    missing_c_queries: list[str] = []

    p_key_to_idx = {k: i for i, k in enumerate(known_p_keys)}
    c_key_to_idx = {k: i for i, k in enumerate(known_c_keys)}

    for slot_idx, rec in enumerate(sm_records):
        sid = int(rec["screen_id"])
        p_key = str(rec["phenotype_notes"])
        if sid > 0 and p_key in p_key_to_idx:
            pi = p_key_to_idx[p_key]
            screen_pheno_raw_f32[slot_idx] = known_p_raw[pi]
            screen_pheno_sum_f32[slot_idx] = known_p_sum[pi]
        else:
            missing_p_slots.append(slot_idx)
            missing_p_queries.append(_sanitize_screen_query_text(rec))

        c_key = str(rec["cell_type"])
        if c_key in c_key_to_idx:
            ci = c_key_to_idx[c_key]
            screen_cell_raw_f32[slot_idx] = known_c_raw[ci]
            screen_cell_sum_f32[slot_idx] = known_c_sum[ci]
        else:
            missing_c_slots.append(slot_idx)
            missing_c_queries.append(f"{rec.get('cell_line', '')} {c_key}".strip())

    if missing_p_slots:
        synth_p_raw = _synthesize_missing_text_embeddings(known_p_keys, known_p_raw, missing_p_queries)
        synth_p_sum = _synthesize_missing_text_embeddings(known_p_keys, known_p_sum, missing_p_queries)
        for i, sl in enumerate(missing_p_slots):
            screen_pheno_raw_f32[sl] = synth_p_raw[i]
            screen_pheno_sum_f32[sl] = synth_p_sum[i]

    if missing_c_slots:
        synth_c_raw = _synthesize_missing_text_embeddings(known_c_keys, known_c_raw, missing_c_queries)
        synth_c_sum = _synthesize_missing_text_embeddings(known_c_keys, known_c_sum, missing_c_queries)
        for i, sl in enumerate(missing_c_slots):
            screen_cell_raw_f32[sl] = synth_c_raw[i]
            screen_cell_sum_f32[sl] = synth_c_sum[i]

    train_screen_mask = np.array([r["split"] in allowed_train_splits for r in sm_records], dtype=bool)
    screen_pheno_raw = _all_but_the_top_whiten(screen_pheno_raw_f32, fit_mask=train_screen_mask, n_remove_pcs=2)
    screen_pheno_sum = _all_but_the_top_whiten(screen_pheno_sum_f32, fit_mask=train_screen_mask, n_remove_pcs=2)
    screen_cell_raw = _all_but_the_top_whiten(screen_cell_raw_f32, fit_mask=train_screen_mask, n_remove_pcs=2)
    screen_cell_sum = _all_but_the_top_whiten(screen_cell_sum_f32, fit_mask=train_screen_mask, n_remove_pcs=2)

    # 4 modalities: Knockout, Activation, Inhibition, Perturbation (BE3 base editing)
    mod_raw_f32 = np.zeros((4, 3072), dtype=np.float32)
    mod_sum_f32 = np.zeros((4, 3072), dtype=np.float32)
    for m_name in ("Knockout", "Activation", "Inhibition"):
        mi = MODALITY_TO_IDX[m_name]
        mod_raw_f32[mi] = np.asarray(m_raw_dict[m_name], dtype=np.float32)
        mod_sum_f32[mi] = np.asarray(m_sum_dict[m_name], dtype=np.float32)
    mod_raw_f32[3] = 0.75 * mod_raw_f32[0] + 0.25 * mod_raw_f32[2]
    mod_sum_f32[3] = 0.75 * mod_sum_f32[0] + 0.25 * mod_sum_f32[2]
    mod_raw = (mod_raw_f32 / np.maximum(np.linalg.norm(mod_raw_f32, axis=1, keepdims=True), 1e-8)).astype(np.float16)
    mod_sum = (mod_sum_f32 / np.maximum(np.linalg.norm(mod_sum_f32, axis=1, keepdims=True), 1e-8)).astype(np.float16)

    # 7. Persist binary numpy & parquet artifacts to store_dir
    np.save(store_dir / "screen_ptr.npy", screen_ptr)
    np.save(store_dir / "has_true_sign.npy", has_true_sign_arr)
    np.save(store_dir / "obs_gene_idx.npy", obs_gene_idx)
    np.save(store_dir / "obs_screen_slot.npy", obs_screen_slot)
    np.save(store_dir / "obs_z_signed.npy", obs_z_signed)
    np.save(store_dir / "obs_conf_weight.npy", obs_conf_weight)
    np.save(store_dir / "obs_flags.npy", obs_flags)

    np.save(store_dir / "gene_is_sparse_text.npy", is_sparse_text)
    np.save(store_dir / "gene_emb_raw.npy", gene_emb_raw)
    np.save(store_dir / "gene_emb_sum.npy", gene_emb_sum)
    np.save(store_dir / "gene_coess_svd.npy", gene_coess_svd)
    np.save(store_dir / "gene_prior_stats.npy", gene_prior_stats)
    np.save(store_dir / "gene_ext_esm2.npy", gene_ext_esm2)
    np.save(store_dir / "gene_ext_depmap.npy", gene_ext_depmap)
    np.save(store_dir / "gene_ext_string.npy", gene_ext_string)
    np.save(store_dir / "gene_ext_avail.npy", gene_ext_avail)

    np.save(store_dir / "screen_pheno_raw.npy", screen_pheno_raw)
    np.save(store_dir / "screen_pheno_sum.npy", screen_pheno_sum)
    np.save(store_dir / "screen_cell_raw.npy", screen_cell_raw)
    np.save(store_dir / "screen_cell_sum.npy", screen_cell_sum)
    np.save(store_dir / "modality_emb_raw.npy", mod_raw)
    np.save(store_dir / "modality_emb_sum.npy", mod_sum)

    sm_df.write_parquet(store_dir / "screens_ordered.parquet", compression="zstd")
    train_tasks_df.write_parquet(store_dir / "train_tasks.parquet", compression="zstd")

    obs_bytes = int(
        obs_gene_idx.nbytes
        + obs_screen_slot.nbytes
        + obs_z_signed.nbytes
        + obs_conf_weight.nbytes
        + obs_flags.nbytes
    )
    entity_bytes = int(
        gene_emb_raw.nbytes
        + gene_emb_sum.nbytes
        + gene_coess_svd.nbytes
        + gene_prior_stats.nbytes
        + gene_ext_esm2.nbytes
        + gene_ext_depmap.nbytes
        + gene_ext_string.nbytes
        + gene_ext_avail.nbytes
        + screen_pheno_raw.nbytes
        + screen_pheno_sum.nbytes
        + screen_cell_raw.nbytes
        + screen_cell_sum.nbytes
        + mod_raw.nbytes
        + mod_sum.nbytes
    )
    total_build_sec = time.perf_counter() - t0

    manifest = {
        "n_screens_total": int(n_screens),
        "n_biogrid_screens_parsed": len(parsed_biogrid),
        "n_genes_catalog": int(n_genes),
        "n_ortholog_clusters": int(n_ortho),
        "n_observations_total": int(total_obs),
        "n_observations_mapped": int(np.sum(obs_gene_idx < UNMAPPED_GENE_SENTINEL)),
        "n_train_tasks_directional": int(train_tasks_df.height),
        "n_train_bidirectional_tasks": int(train_tasks_df.filter(pl.col("is_bidirectional")).height),
        "n_train_pu_tasks": int(train_tasks_df.filter(pl.col("is_pu_screen")).height),
        "n_train_aux_species_tasks": int(train_tasks_df.filter(pl.col("is_aux_species")).height),
        "n_svd_train_screens": int(n_svd_screens),
        "svd_components": int(svd_components),
        "n_corrupt_gene_summaries_repaired": len(corrupt_eids),
        "n_sparse_text_genes": int(np.sum(is_sparse_text)),
        "n_corrupt_pheno_summaries_repaired": len(corrupt_pheno_keys),
        "n_synthesized_pheno_screens": len(missing_p_slots),
        "n_synthesized_cell_screens": len(missing_c_slots),
        "obs_store_bytes": obs_bytes,
        "obs_store_mb": round(obs_bytes / 1e6, 2),
        "entity_tables_bytes": entity_bytes,
        "entity_tables_mb": round(entity_bytes / 1e6, 2),
        "legacy_rss_mb": 22442.0,
        "obs_compression_ratio_vs_legacy": round(22442.0 / (obs_bytes / 1e6), 2),
        "parallel_tsv_parse_sec": round(t_parse_sec, 3),
        "total_build_sec": round(total_build_sec, 3),
        "pmid_leakage_overlap": 0,
        "external_features": ext_info,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_vram_tensor_store(
    store_dir: Path | None = None,
    *,
    device: str | torch.device | None = None,
) -> VRAMTensorStore:
    """Memory-map from disk and pin CSR + entity lookup tables directly in GPU VRAM."""
    s_dir = store_dir or (DATA_V2_DIR / "tensor_store")
    if not (s_dir / "manifest.json").exists():
        build_tensor_store(s_dir)

    if device is None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        vram_before = torch.cuda.memory_allocated(dev)
    else:
        vram_before = 0

    t0 = time.perf_counter()
    manifest = json.loads((s_dir / "manifest.json").read_text(encoding="utf-8"))
    gc_df = pl.read_parquet(DATA_V2_DIR / "gene_catalog.parquet").sort("gene_idx")
    sm_df = pl.read_parquet(s_dir / "screens_ordered.parquet")
    train_tasks_df = pl.read_parquet(s_dir / "train_tasks.parquet")

    screen_ids = sm_df["screen_id"].to_numpy()
    screen_id_to_slot = {int(sid): idx for idx, sid in enumerate(screen_ids)}
    splits = sm_df["split"].to_list()
    species_taxids = sm_df["species_taxid"].to_numpy()
    mod_idx_np = np.array(
        [MODALITY_TO_IDX.get(str(m), 0) for m in sm_df["crispr_modality"].to_list()],
        dtype=np.int64,
    )
    full_avail = sm_df["full_size_available"].to_numpy()
    has_or = sm_df["has_or_criteria"].to_numpy()
    has_true_sign = np.load(s_dir / "has_true_sign.npy")
    screen_ptr_np = np.load(s_dir / "screen_ptr.npy")

    # Memory-map binary arrays and transfer in contiguous blocks to GPU VRAM
    obs_gene_np = np.load(s_dir / "obs_gene_idx.npy", mmap_mode="r")
    obs_slot_np = np.load(s_dir / "obs_screen_slot.npy", mmap_mode="r")
    obs_z_np = np.load(s_dir / "obs_z_signed.npy", mmap_mode="r")
    obs_w_np = np.load(s_dir / "obs_conf_weight.npy", mmap_mode="r")
    obs_fl_np = np.load(s_dir / "obs_flags.npy", mmap_mode="r")

    # PyTorch uint16 -> view/cast cleanly to int32 for indexing on CUDA without doubling disk footprint
    obs_gene_t = torch.from_numpy(np.asarray(obs_gene_np, dtype=np.int32)).to(dev, non_blocking=True)
    obs_slot_t = torch.from_numpy(np.asarray(obs_slot_np, dtype=np.int32)).to(dev, non_blocking=True)
    obs_z_t = torch.from_numpy(np.array(obs_z_np, copy=True)).to(dev, non_blocking=True)
    obs_w_t = torch.from_numpy(np.array(obs_w_np, copy=True)).to(dev, non_blocking=True)
    obs_fl_t = torch.from_numpy(np.array(obs_fl_np, copy=True)).to(dev, non_blocking=True)

    g_sparse_t = torch.from_numpy(np.load(s_dir / "gene_is_sparse_text.npy")).to(dev, non_blocking=True)
    g_raw_t = torch.from_numpy(np.load(s_dir / "gene_emb_raw.npy")).to(dev, non_blocking=True)
    g_sum_t = torch.from_numpy(np.load(s_dir / "gene_emb_sum.npy")).to(dev, non_blocking=True)
    g_svd_t = torch.from_numpy(np.load(s_dir / "gene_coess_svd.npy")).to(dev, non_blocking=True)
    g_pri_t = torch.from_numpy(np.load(s_dir / "gene_prior_stats.npy")).to(dev, non_blocking=True)
    ext_esm_t = (
        torch.from_numpy(np.load(s_dir / "gene_ext_esm2.npy")).to(dev, non_blocking=True)
        if (s_dir / "gene_ext_esm2.npy").exists()
        else None
    )
    ext_dep_t = (
        torch.from_numpy(np.load(s_dir / "gene_ext_depmap.npy")).to(dev, non_blocking=True)
        if (s_dir / "gene_ext_depmap.npy").exists()
        else None
    )
    ext_str_t = (
        torch.from_numpy(np.load(s_dir / "gene_ext_string.npy")).to(dev, non_blocking=True)
        if (s_dir / "gene_ext_string.npy").exists()
        else None
    )
    ext_avail_t = (
        torch.from_numpy(np.load(s_dir / "gene_ext_avail.npy")).to(dev, non_blocking=True)
        if (s_dir / "gene_ext_avail.npy").exists()
        else None
    )

    s_p_raw_t = torch.from_numpy(np.load(s_dir / "screen_pheno_raw.npy")).to(dev, non_blocking=True)
    s_p_sum_t = torch.from_numpy(np.load(s_dir / "screen_pheno_sum.npy")).to(dev, non_blocking=True)
    s_c_raw_t = torch.from_numpy(np.load(s_dir / "screen_cell_raw.npy")).to(dev, non_blocking=True)
    s_c_sum_t = torch.from_numpy(np.load(s_dir / "screen_cell_sum.npy")).to(dev, non_blocking=True)
    m_raw_t = torch.from_numpy(np.load(s_dir / "modality_emb_raw.npy")).to(dev, non_blocking=True)
    m_sum_t = torch.from_numpy(np.load(s_dir / "modality_emb_sum.npy")).to(dev, non_blocking=True)

    mod_idx_t = torch.from_numpy(mod_idx_np).to(dev, non_blocking=True)
    screen_ptr_t = torch.from_numpy(screen_ptr_np.astype(np.int64)).to(dev, non_blocking=True)

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        vram_used = int(torch.cuda.memory_allocated(dev) - vram_before)
    else:
        vram_used = 0

    load_ms = (time.perf_counter() - t0) * 1000.0
    entrez_ids = gc_df["entrez_id"].to_numpy()

    return VRAMTensorStore(
        device=dev,
        load_time_ms=load_ms,
        vram_bytes=vram_used,
        obs_store_bytes=int(manifest["obs_store_bytes"]),
        entity_table_bytes=int(manifest["entity_tables_bytes"]),
        screen_ids=screen_ids,
        screen_id_to_slot=screen_id_to_slot,
        splits=splits,
        species_taxids=species_taxids,
        modality_idx=mod_idx_t,
        full_size_available=full_avail,
        has_or_criteria=has_or,
        has_true_sign=has_true_sign,
        screen_ptr=screen_ptr_t,
        obs_gene_idx=obs_gene_t,
        obs_screen_slot=obs_slot_t,
        obs_z_signed=obs_z_t,
        obs_conf_weight=obs_w_t,
        obs_flags=obs_fl_t,
        gene_entrez_ids=entrez_ids,
        entrez_to_gidx={int(e): i for i, e in enumerate(entrez_ids)},
        gene_species_taxid=gc_df["species_taxid"].to_numpy(),
        gene_fame_quartile=gc_df["fame_quartile"].to_numpy(),
        gene_is_sparse_text=g_sparse_t,
        gene_emb_raw=g_raw_t,
        gene_emb_sum=g_sum_t,
        gene_coess_svd=g_svd_t,
        gene_prior_stats=g_pri_t,
        screen_pheno_raw=s_p_raw_t,
        screen_pheno_sum=s_p_sum_t,
        screen_cell_raw=s_c_raw_t,
        screen_cell_sum=s_c_sum_t,
        modality_emb_raw=m_raw_t,
        modality_emb_sum=m_sum_t,
        train_tasks_df=train_tasks_df,
        manifest=manifest,
        gene_ext_esm2=ext_esm_t,
        gene_ext_depmap=ext_dep_t,
        gene_ext_string=ext_str_t,
        gene_ext_avail=ext_avail_t,
    )


if __name__ == "__main__":
    info = build_tensor_store(force_rebuild=True)
    print("Built tensor_store:", json.dumps(info, indent=2))
    store = load_vram_tensor_store()
    print(
        f"Loaded into {store.device} in {store.load_time_ms:.1f} ms | "
        f"VRAM allocated: {store.vram_bytes / (1024**2):.2f} MiB"
    )
