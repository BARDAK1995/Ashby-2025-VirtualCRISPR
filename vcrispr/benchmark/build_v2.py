"""Build VirtualCRISPR-Bench v2 clean Parquet datasets and consolidate all legacy runs."""

from __future__ import annotations

import io
import os
import re
import subprocess
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import rankdata

from vcrispr import ARCHIVE_ACL_DIR, DATA_V2_DIR, WORKSPACE_ROOT
from vcrispr.benchmark.metrics import (
    CAL_FOLD_CONF,
    CAL_FOLD_FIT,
    assign_cal_folds,
    evaluate_predictions,
)
from vcrispr.benchmark.screen_scoring import (
    determine_screen_directions,
    extract_biogrid_signed_scores,
    rank_gauss_signed,
)
from vcrispr.schemas.models import (
    GENE_CATALOG_SCHEMA,
    GROUND_TRUTH_SCHEMA,
    LEGACY_PREDICTIONS_SCHEMA,
    SCREENS_META_SCHEMA,
    validate_ground_truth_table,
    validate_predictions_table,
)

SPECIES_TAXID_MAP = {
    "H. sapiens": 9606,
    "Homo sapiens": 9606,
    "M. musculus": 10090,
    "Mus musculus": 10090,
    "C. sabaeus": 60711,
    "Chlorocebus sabaeus": 60711,
    "D. melanogaster": 7227,
    "Drosophila melanogaster": 7227,
    "S. cerevisiae": 559292,
    "Saccharomyces cerevisiae (S288c)": 559292,
}

LEGACY_SCREEN_FILE_MAP: dict[str, tuple[int, int, str]] = {
    "BIOGRID-1733.tsv": (1733, 1, "simple_v2"),
    "BIOGRID-1835.tsv": (1835, 1, "simple_v2"),
    "BIOGRID-1837.tsv": (1837, 1, "simple_v2"),
    "BIOGRID-1885.tsv": (1885, 1, "simple_v2"),
    "SCREEN_17.tsv": (-17, 1, "ood_frontier"),
    "SCREEN_18.tsv": (-18, -1, "ood_frontier"),
    "SCREEN_17_HITS_ONLY.tsv": (-17, 1, "difficult_task_b"),
    "SCREEN_17_HITS_ONLY_FOR_INVERSE.tsv": (-17, -1, "difficult_task_b"),
    "SCREEN_18_HITS_ONLY.tsv": (-18, -1, "difficult_task_b"),
    "SCREEN_18_HITS_ONLY_FOR_INVERSE.tsv": (-18, 1, "difficult_task_b"),
}

POSITIVE_ANSWERS = {"yes", "valid", "apple"}
NEGATIVE_ANSWERS = {"no", "invalid", "banana"}

# Raw inputs, relative to ARCHIVE_ACL_DIR. The README section below says where they come from.
SCREENS_SUBDIR = Path("data", "screens")
GENOME_HUMAN_TSV = Path("embedding", "genomes", "genome_homo_sapiens.tsv")
GENOME_MOUSE_TSV = Path("embedding", "genomes", "genome_mus_musculus.tsv")
BENCHMARK_SIMPLE_SUBDIR = Path("benchmarks", "benchmark-simple")
BENCHMARK_DIFFICULT_SUBDIR = Path("benchmarks", "benchmark-difficult")
LEGACY_OUTPUTS_SUBDIR = Path("prompting", "outputs")
# Branches of the Team 14 repository (the parent folder of ARCHIVE_ACL_DIR) with more legacy runs.
LEGACY_GIT_BRANCHES = ("origin/Hrishi", "origin/main")
README_INPUTS_SECTION = 'vcrispr/README.md, section "Raw inputs and what cannot be rerun"'


def _git_ref_exists(repo_dir: Path, ref: str) -> bool:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
            capture_output=True,
        )
    except OSError:  # git is not installed
        return False
    return proc.returncode == 0


def check_build_inputs(acl_dir: Path) -> None:
    """Raise FileNotFoundError naming every raw input that build_all_v2_artifacts needs and cannot find."""
    if not acl_dir.is_dir():
        missing = [f"{acl_dir} (the folder does not exist)"]
    else:
        missing = []
        if not any((acl_dir / SCREENS_SUBDIR).glob("index_*.tsv")):
            missing.append(f"{SCREENS_SUBDIR.as_posix()}/index_*.tsv")
        missing += [p.as_posix() for p in (GENOME_HUMAN_TSV, GENOME_MOUSE_TSV) if not (acl_dir / p).is_file()]
        missing += [
            f"{p.as_posix()}/"
            for p in (BENCHMARK_SIMPLE_SUBDIR, BENCHMARK_DIFFICULT_SUBDIR, LEGACY_OUTPUTS_SUBDIR)
            if not (acl_dir / p).is_dir()
        ]
        missing += [
            f"git branch {br} in {acl_dir.parent} (a checkout of the Team 14 repository)"
            for br in LEGACY_GIT_BRANCHES
            if not _git_ref_exists(acl_dir.parent, br)
        ]
    if missing:
        raise FileNotFoundError(
            f"build_v2 cannot start because raw inputs are missing from {acl_dir} "
            "(set VCRISPR_ACL_DIR to use another folder):\n  - "
            + "\n  - ".join(missing)
            + f"\nSee {README_INPUTS_SECTION}."
        )


def _write_parquet_zstd(table_or_df: pa.Table | pl.DataFrame, out_path: Path, schema: pa.Schema | None = None) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(table_or_df, pl.DataFrame):
        tbl = table_or_df.to_arrow()
    else:
        tbl = table_or_df
    if schema is not None:
        tbl = tbl.select(schema.names).cast(schema)
    pq.write_table(
        tbl,
        out_path,
        compression="zstd",
        compression_level=9,
        use_dictionary=True,
    )


def _load_all_biogrid_indices(acl_dir: Path) -> pd.DataFrame:
    screens_dir = acl_dir / SCREENS_SUBDIR
    idx_files = sorted(screens_dir.glob("index_*.tsv"))
    dfs = [pd.read_csv(f, sep="\t", low_memory=False) for f in idx_files]
    all_idx = pd.concat(dfs, ignore_index=True)
    years = all_idx["AUTHOR"].astype(str).str.extract(r"\((\d{4})\)")[0].fillna("2020").astype(int)
    all_idx["YEAR"] = years
    all_idx["PMID"] = all_idx["SOURCE_ID"].astype(str).str.strip()
    return all_idx


def _norm_cell(name: str) -> str:
    """Uppercase alphanumeric-only cell line key (e.g. 'HEK293T/ACE2' -> 'HEK293TACE2')."""
    return re.sub(r"[^A-Z0-9]", "", str(name).upper())


def _assign_splits_and_regimes(all_idx: pd.DataFrame) -> pd.DataFrame:
    """Assign 100% strictly PMID-disjoint train, cal_2022, and OOD test splits."""
    df = all_idx.copy()
    is_hm = df["ORGANISM_OFFICIAL"].isin(["H. sapiens", "M. musculus"])
    is_fg = df["FULL_SIZE_AVAILABLE"].astype(str) == "Yes"

    simple_ids = {1733, 1835, 1837, 1885}
    simple_pmids = set(df.loc[df["#SCREEN_ID"].isin(simple_ids), "PMID"])

    # Candidate train: <= 2021 and NOT sharing any PMID with Simple test screens (e.g. 1885 PMID 34497417)
    prelim_train_hm = df[is_hm & (df["YEAR"] <= 2021) & (~df["PMID"].isin(simple_pmids))]
    # Round 4 integrity fix: compare cell lines by normalized base name (engineered derivatives such as
    # "A549-SunTag" or "HEK293T/ACE2" count as SEEN), and include auxiliary-species train screens.
    prelim_train_all = df[(df["YEAR"] <= 2021) & (~df["PMID"].isin(simple_pmids))]
    train_cell_norms = {
        _norm_cell(c) for c in prelim_train_all["CELL_LINE"].dropna().astype(str).unique() if len(_norm_cell(c)) >= 4
    }

    def _cell_seen(c: object) -> bool:
        n = _norm_cell(str(c))
        return any(n.startswith(t) or t.startswith(n) for t in train_cell_norms) if len(n) >= 4 else n in train_cell_norms

    cell_unseen = ~df["CELL_LINE"].astype(str).map(_cell_seen)

    # Identify all OOD H+M screens
    mask_temp_2023 = is_hm & is_fg & (df["YEAR"] == 2023)
    mask_ood_cell = is_hm & is_fg & (df["YEAR"] >= 2022) & cell_unseen
    mask_ood_mod = (
        is_hm
        & is_fg
        & (
            ((df["YEAR"] >= 2022) & df["LIBRARY_METHODOLOGY"].isin(["Activation", "Inhibition"]))
            | df["#SCREEN_ID"].isin([1733, 1885])
        )
    )
    mask_simple = df["#SCREEN_ID"].isin(simple_ids)

    ood_mask = mask_temp_2023 | mask_ood_cell | mask_ood_mod | mask_simple
    # Any PMID touched by any OOD screen or 2023 publication is strictly quarantined from train and cal_2022
    quarantined_test_pmids = (
        set(df.loc[ood_mask, "PMID"])
        | set(df.loc[df["YEAR"] >= 2023, "PMID"])
        | simple_pmids
    )

    splits: list[str] = []
    primary_regimes: list[str] = []
    eval_regimes_list: list[list[str]] = []

    for idx_row, row in df.iterrows():
        sid = int(row["#SCREEN_ID"])
        pmid = str(row["PMID"])
        yr = int(row["YEAR"])
        hm = bool(row["ORGANISM_OFFICIAL"] in ("H. sapiens", "M. musculus"))
        fg = str(row["FULL_SIZE_AVAILABLE"]) == "Yes"

        regs: list[str] = []
        if bool(mask_temp_2023.loc[idx_row]):
            regs.append("ood_temporal_2023")
        if bool(mask_ood_cell.loc[idx_row]):
            regs.append("ood_cell")
        if bool(mask_ood_mod.loc[idx_row]):
            regs.append("ood_modality")
        if sid in simple_ids:
            regs.append("simple_v2")

        if regs:
            splits.append("test_ood")
            # Deterministic priority for primary_regime label
            if "ood_modality" in regs and sid in (1733, 1885):
                primary_regimes.append("ood_modality")
            else:
                primary_regimes.append(regs[0])
            eval_regimes_list.append(regs)
        elif pmid in quarantined_test_pmids:
            # Sibling screen sharing a PMID with an OOD test screen (e.g. non-FG sibling or 1888-1890 sibling of 1885)
            splits.append("quarantined_sibling")
            primary_regimes.append("quarantined_sibling")
            eval_regimes_list.append([])
        elif yr == 2022 and hm:
            splits.append("cal_2022")
            primary_regimes.append("cal_2022")
            eval_regimes_list.append(["cal_2022"] if fg else [])
        elif yr <= 2021 and hm:
            splits.append("train")
            primary_regimes.append("train")
            eval_regimes_list.append([])
        elif yr <= 2021 and not hm:
            splits.append("train_aux_species")
            primary_regimes.append("train_aux_species")
            eval_regimes_list.append([])
        else:
            splits.append("quarantined_aux")
            primary_regimes.append("quarantined_aux")
            eval_regimes_list.append([])

    df["split"] = splits
    df["primary_regime"] = primary_regimes
    df["eval_regimes"] = eval_regimes_list

    # Assert 100% strict PMID disjointness
    train_pmids = set(df.loc[df["split"].isin(["train", "train_aux_species"]), "PMID"])
    cal_pmids = set(df.loc[df["split"] == "cal_2022", "PMID"])
    test_pmids = set(df.loc[df["split"] == "test_ood", "PMID"])
    assert not (train_pmids & cal_pmids), f"Train/Cal PMID leak: {train_pmids & cal_pmids}"
    assert not (train_pmids & test_pmids), f"Train/Test PMID leak: {train_pmids & test_pmids}"
    assert not (cal_pmids & test_pmids), f"Cal/Test PMID leak: {cal_pmids & test_pmids}"

    return df


def _scan_single_biogrid_screen(
    args: tuple[int, str, str, Path, set[int]],
) -> tuple[int, str, list[tuple[int, str, str]], list[int], list[int]]:
    """Fast worker scanning one BioGRID screen for aliases and train-only hit statistics."""
    sid, org, split_name, screen_path, valid_entrez = args
    is_hm = org in ("H. sapiens", "M. musculus")
    is_train = split_name == "train"

    if not is_hm and not is_train:
        return sid, org, [], [], []

    pdf = pl.read_csv(
        screen_path,
        separator="\t",
        columns=["IDENTIFIER_ID", "IDENTIFIER_TYPE", "OFFICIAL_SYMBOL", "ALIASES", "HIT"],
        infer_schema_length=0,
        quote_char=None,
    )
    pdf = pdf.filter(pl.col("IDENTIFIER_TYPE") == "ENTREZ_GENE")
    if pdf.height == 0:
        return sid, org, [], [], []

    eids_str = pdf["IDENTIFIER_ID"].to_list()
    syms = pdf["OFFICIAL_SYMBOL"].to_list()
    aliases = pdf["ALIASES"].to_list()
    hits = pdf["HIT"].to_list()

    alias_rows: list[tuple[int, str, str]] = []
    tested_ids: list[int] = []
    hit_ids: list[int] = []
    seen_in_screen: set[int] = set()

    for eid_s, sym, al, h in zip(eids_str, syms, aliases, hits):
        if eid_s is None or not eid_s.isdigit():
            continue
        eid = int(eid_s)
        if eid not in valid_entrez:
            continue
        alias_rows.append((eid, sym or "", al or ""))
        if is_train and eid not in seen_in_screen:
            seen_in_screen.add(eid)
            tested_ids.append(eid)
            if h == "YES":
                hit_ids.append(eid)

    return sid, org, alias_rows, tested_ids, hit_ids


class SymbolResolver:
    """Species-aware NCBI Entrez resolver with BioGRID synonym rescue (rescuing Nrk1 -> Nmrk1!)."""

    def __init__(
        self,
        exact_map: dict[tuple[int, str], int],
        lower_map: dict[tuple[int, str], int],
        alias_map: dict[tuple[int, str], int],
    ) -> None:
        self.exact_map = exact_map
        self.lower_map = lower_map
        self.alias_map = alias_map

    def resolve(self, symbol: str, species_taxid: int) -> tuple[int | None, bool]:
        """Return (entrez_id, matched_exact_official_symbol)."""
        if not symbol:
            return None, False
        s = str(symbol).strip()
        exact = self.exact_map.get((species_taxid, s))
        if exact is not None:
            return exact, True
        sl = s.lower()
        ci = self.lower_map.get((species_taxid, sl))
        if ci is not None:
            return ci, False
        al = self.alias_map.get((species_taxid, sl))
        if al is not None:
            return al, False
        return None, False


def build_gene_catalog_and_resolver(
    acl_dir: Path,
    meta_df: pd.DataFrame,
) -> tuple[pl.DataFrame, SymbolResolver, dict[int, int]]:
    """Build gene_catalog.parquet (46,846 H+M protein-coding genes) and symbol/alias resolver."""
    gh = pd.read_csv(acl_dir / GENOME_HUMAN_TSV, sep="\t")
    gm = pd.read_csv(acl_dir / GENOME_MOUSE_TSV, sep="\t")

    gh_pc = gh[gh["Gene_Type"] == "PROTEIN_CODING"].copy().reset_index(drop=True)
    gm_pc = gm[gm["Gene_Type"] == "PROTEIN_CODING"].copy().reset_index(drop=True)
    gh_pc["species_taxid"] = 9606
    gh_pc["organism_official"] = "H. sapiens"
    gm_pc["species_taxid"] = 10090
    gm_pc["organism_official"] = "M. musculus"

    cat = pd.concat([gh_pc, gm_pc], ignore_index=True)
    cat["entrez_id"] = cat["IDENTIFIER_ID"].astype(np.int32)
    cat["official_symbol"] = cat["OFFICIAL_SYMBOL"].astype(str)
    cat["gene_idx"] = np.arange(len(cat), dtype=np.uint16)

    assert cat["entrez_id"].nunique() == len(cat), "Expected globally unique NCBI Entrez IDs"

    valid_entrez = set(cat["entrez_id"].tolist())
    entrez_to_taxid = dict(zip(cat["entrez_id"].tolist(), cat["species_taxid"].tolist()))

    # Parallel scan of H+M screens to harvest aliases and pre-2022 train-only counts
    screens_dir = acl_dir / SCREENS_SUBDIR
    hm_rows = meta_df[meta_df["ORGANISM_OFFICIAL"].isin(["H. sapiens", "M. musculus"])]
    tasks = [
        (
            int(r["#SCREEN_ID"]),
            str(r["ORGANISM_OFFICIAL"]),
            str(r["split"]),
            screens_dir / f"BIOGRID-ORCS-SCREEN_{int(r['#SCREEN_ID'])}-1.1.16.screen.tab.txt",
            valid_entrez,
        )
        for _, r in hm_rows.iterrows()
    ]

    gene_aliases: dict[int, set[str]] = defaultdict(set)
    screen_counts: dict[int, int] = defaultdict(int)
    hit_counts: dict[int, int] = defaultdict(int)

    with ThreadPoolExecutor(max_workers=32) as pool:
        for _, _, alias_rows, tested_ids, hit_ids in pool.map(_scan_single_biogrid_screen, tasks):
            for eid, sym, al in alias_rows:
                if sym:
                    gene_aliases[eid].add(sym)
                if al and al != "-" and al != "nan":
                    for tok in al.split("|"):
                        t = tok.strip()
                        if t and t != "-":
                            gene_aliases[eid].add(t)
            for eid in tested_ids:
                screen_counts[eid] += 1
            for eid in hit_ids:
                hit_counts[eid] += 1

    # Build symbol & unambiguous alias lookup maps
    exact_map: dict[tuple[int, str], int] = {}
    lower_map: dict[tuple[int, str], int] = {}
    alias_candidates: dict[tuple[int, str], set[int]] = defaultdict(set)

    official_by_eid = dict(zip(cat["entrez_id"].tolist(), cat["official_symbol"].tolist()))
    for eid, sym in official_by_eid.items():
        tax = entrez_to_taxid[eid]
        exact_map[(tax, sym)] = eid
        lower_map[(tax, sym.lower())] = eid

    alias_list_col: list[list[str]] = []
    for eid in cat["entrez_id"].tolist():
        tax = entrez_to_taxid[eid]
        off_sym = official_by_eid[eid]
        als = sorted(a for a in gene_aliases.get(eid, set()) if a != off_sym)
        alias_list_col.append(als)
        for a in als:
            alias_candidates[(tax, a.lower())].add(eid)

    unambig_alias_map = {
        k: next(iter(v))
        for k, v in alias_candidates.items()
        if len(v) == 1 and k not in lower_map
    }
    resolver = SymbolResolver(exact_map=exact_map, lower_map=lower_map, alias_map=unambig_alias_map)

    # Sanity check: Nrk1 must resolve to Nmrk1 (Entrez 225994) in Mouse (10090).
    nrk1_id, _ = resolver.resolve("Nrk1", 10090)
    assert nrk1_id == 225994, f"Expected Nrk1 -> 225994 (Nmrk1), got {nrk1_id}"

    cat["aliases"] = alias_list_col
    cat["pre2022_screen_count"] = [int(screen_counts.get(eid, 0)) for eid in cat["entrez_id"]]
    cat["pre2022_hit_count"] = [int(hit_counts.get(eid, 0)) for eid in cat["entrez_id"]]

    # Within-species fame_score and fame_quartile (1 = famous hub, 4 = dark genome)
    fame_scores = np.zeros(len(cat), dtype=np.float32)
    fame_quartiles = np.zeros(len(cat), dtype=np.uint8)
    for taxid in (9606, 10090):
        mask = (cat["species_taxid"] == taxid).to_numpy()
        n_sp = int(np.sum(mask))
        eids_sp = cat.loc[mask, "entrez_id"].to_numpy(dtype=np.float64)
        hits_sp = cat.loc[mask, "pre2022_hit_count"].to_numpy(dtype=np.float64)

        pct_entrez = rankdata(-eids_sp, method="average") / n_sp
        pct_hits = rankdata(np.log1p(hits_sp), method="average") / n_sp
        fscore = (0.60 * pct_entrez + 0.40 * pct_hits).astype(np.float32)
        fame_scores[mask] = fscore

        # Quartiles: Q1 = top 25% highest fame_score, Q4 = bottom 25% lowest fame_score
        f_ranks = rankdata(-fscore, method="ordinal")
        q = np.ceil(4.0 * f_ranks / n_sp).astype(np.uint8)
        fame_quartiles[mask] = np.clip(q, 1, 4)

    cat["fame_score"] = fame_scores
    cat["fame_quartile"] = fame_quartiles
    fame_q_lookup = dict(zip(cat["entrez_id"].tolist(), cat["fame_quartile"].astype(int).tolist()))

    cat_pl = pl.from_pandas(
        cat[
            [
                "gene_idx",
                "entrez_id",
                "species_taxid",
                "organism_official",
                "official_symbol",
                "aliases",
                "pre2022_screen_count",
                "pre2022_hit_count",
                "fame_score",
                "fame_quartile",
            ]
        ]
    )
    return cat_pl, resolver, fame_q_lookup


def build_screens_meta_and_ground_truth(
    acl_dir: Path,
    meta_df: pd.DataFrame,
    resolver: SymbolResolver,
    fame_q_lookup: dict[int, int],
    valid_entrez_by_taxid: dict[int, set[int]],
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Build screens_meta.parquet (1,984 screens) and ground_truth.parquet across all eval regimes."""
    screens_dir = acl_dir / SCREENS_SUBDIR
    simple_dir = acl_dir / BENCHMARK_SIMPLE_SUBDIR
    diff_dir = acl_dir / BENCHMARK_DIFFICULT_SUBDIR

    # Identify exact subset Entrez IDs for simple_v2 on 1733 and 1885
    simple_subset_eids: dict[int, set[int]] = {}
    for sid in (1733, 1835, 1837, 1885):
        sdf = pd.read_csv(simple_dir / f"BIOGRID-{sid}.tsv", sep="\t")
        eids: set[int] = set()
        for sym in sdf["OFFICIAL_SYMBOL"].astype(str):
            eid, is_ex = resolver.resolve(sym, 9606)
            if eid is not None and is_ex:
                eids.add(eid)
        simple_subset_eids[sid] = eids

    # Identify HITS_ONLY subset Entrez IDs for difficult_task_b (-17 and -18)
    diff_hits_only_eids: dict[int, set[int]] = {-17: set(), -18: set()}
    for sid, fname in ((-17, "SCREEN_17_HITS_ONLY.tsv"), (-18, "SCREEN_18_HITS_ONLY.tsv")):
        ddf = pd.read_csv(diff_dir / fname, sep="\t")
        for sym in ddf["OFFICIAL_SYMBOL"].astype(str):
            eid, _ = resolver.resolve(sym, 10090)
            if eid is not None:
                diff_hits_only_eids[sid].add(eid)

    gt_chunks: list[pl.DataFrame] = []
    meta_records: list[dict[str, Any]] = []

    for _, row in meta_df.iterrows():
        sid = int(row["#SCREEN_ID"])
        org = str(row["ORGANISM_OFFICIAL"])
        taxid = int(SPECIES_TAXID_MAP.get(org, int(row.get("ORGANISM_ID", 0))))

        # Rectify BIOGRID-1885 Ramos human Burkitt lymphoma cell-type misattribution
        cell_line = str(row["CELL_LINE"]) if pd.notna(row["CELL_LINE"]) else "-"
        cell_type = str(row["CELL_TYPE"]) if pd.notna(row["CELL_TYPE"]) else "-"
        if sid == 1885:
            cell_line = "Ramos"
            cell_type = "Burkitt Lymphoma Cell Line"

        pheno = str(row["PHENOTYPE"]) if pd.notna(row["PHENOTYPE"]) else "-"
        notes = str(row["NOTES"]) if pd.notna(row["NOTES"]) else "-"
        pheno_notes = f"{pheno}. {notes}"
        sig_crit = str(row["SIGNIFICANCE_CRITERIA"]) if pd.notna(row["SIGNIFICANCE_CRITERIA"]) else "-"
        has_or = "OR" in sig_crit
        fg_avail = str(row["FULL_SIZE_AVAILABLE"]) == "Yes"
        eval_regs: list[str] = list(row["eval_regimes"])

        eval_dirs: list[int] = []
        if eval_regs and taxid in valid_entrez_by_taxid:
            spath = screens_dir / f"BIOGRID-ORCS-SCREEN_{sid}-1.1.16.screen.tab.txt"
            raw_sdf = pd.read_csv(spath, sep="\t", low_memory=False)
            raw_sdf = raw_sdf[raw_sdf["IDENTIFIER_TYPE"] == "ENTREZ_GENE"].copy()
            raw_sdf = raw_sdf[raw_sdf["IDENTIFIER_ID"].astype(str).str.isdigit()].copy()
            raw_sdf["entrez_id"] = raw_sdf["IDENTIFIER_ID"].astype(int)
            raw_sdf = raw_sdf[raw_sdf["entrez_id"].isin(valid_entrez_by_taxid[taxid])].copy()

            # Deduplicate any repeated Entrez IDs within the same screen (prefer HIT=='YES')
            raw_sdf["_is_hit_sort"] = (raw_sdf["HIT"].astype(str) == "YES").astype(int)
            raw_sdf["_s1_abs"] = pd.to_numeric(raw_sdf["SCORE.1"], errors="coerce").abs().fillna(0.0)
            raw_sdf = (
                raw_sdf.sort_values(["_is_hit_sort", "_s1_abs"], ascending=[False, False])
                .drop_duplicates(subset=["entrez_id"], keep="first")
                .reset_index(drop=True)
            )

            z_signed, has_true_sign = extract_biogrid_signed_scores(row, raw_sdf)
            is_raw_hit = (raw_sdf["HIT"].astype(str) == "YES").to_numpy()
            eval_dirs = determine_screen_directions(row, z_signed, is_raw_hit, has_true_sign)

            eids_arr = raw_sdf["entrez_id"].to_numpy(dtype=np.int32)
            fq_arr = np.array([fame_q_lookup[int(e)] for e in eids_arr], dtype=np.uint8)
            abs_eff = np.abs(z_signed).astype(np.float32)

            if sid in simple_subset_eids:
                in_simp = np.isin(eids_arr, list(simple_subset_eids[sid]))
            else:
                in_simp = np.zeros(eids_arr.size, dtype=bool)

            for d in eval_dirs:
                if len(eval_regs) == 1 and eval_regs[0] == "simple_v2":
                    # 1835 and 1837: filter strictly to the canonical 243 / 423 protein-coding genes
                    keep_m = in_simp
                else:
                    keep_m = np.ones(eids_arr.size, dtype=bool)

                z_sub = z_signed[keep_m]
                hit_raw_sub = is_raw_hit[keep_m]
                e_sub = eids_arr[keep_m]
                fq_sub = fq_arr[keep_m]
                abs_sub = abs_eff[keep_m]
                simp_sub = in_simp[keep_m]

                if has_true_sign or len(eval_dirs) > 1 or sid in (1733, 1835, 1837, 1885):
                    # Directional hit: raw HIT=='YES' AND score matches queried direction d
                    # (For 1835 & 1837 where BioGRID marked HIT='NO' in raw table, benchmark-simple defined hits via SCORE.1 > 0 & HIT=='YES' in benchmark file)
                    if sid in (1835, 1837):
                        bsimp = pd.read_csv(simple_dir / f"BIOGRID-{sid}.tsv", sep="\t")
                        bhit_syms = set(
                            bsimp.loc[
                                (bsimp["HIT"].astype(str) == "YES")
                                & (pd.to_numeric(bsimp["SCORE.1"], errors="coerce") * d > 0),
                                "OFFICIAL_SYMBOL",
                            ].astype(str)
                        )
                        bhit_eids = {resolver.resolve(s, 9606)[0] for s in bhit_syms}
                        dir_hit = np.isin(e_sub, [x for x in bhit_eids if x is not None]).astype(np.uint8)
                    else:
                        dir_hit = (hit_raw_sub & ((z_sub * d) > 0.0)).astype(np.uint8)
                else:
                    dir_hit = hit_raw_sub.astype(np.uint8)

                # Per-gene regime list: only include 'simple_v2' on the subset rows
                non_simp_regs = [r for r in eval_regs if r != "simple_v2"]
                row_regimes = [
                    ([*non_simp_regs, "simple_v2"] if bool(is_s) and "simple_v2" in eval_regs else non_simp_regs)
                    for is_s in simp_sub
                ]
                prim_reg = [r[0] for r in row_regimes]

                gt_chunks.append(
                    pl.DataFrame(
                        {
                            "screen_id": np.full(e_sub.size, sid, dtype=np.int32),
                            "direction": np.full(e_sub.size, d, dtype=np.int8),
                            "entrez_id": e_sub,
                            "regime": prim_reg,
                            "regimes": row_regimes,
                            "is_hit": dir_hit,
                            "z_signed": z_sub.astype(np.float32),
                            "target_z": (z_sub * float(d)).astype(np.float32),
                            "abs_effect": abs_sub,
                            "fame_quartile": fq_sub,
                            "in_simple_v2": simp_sub,
                            "in_difficult_task_b": np.zeros(e_sub.size, dtype=bool),
                            "in_legacy_exact_filter": np.ones(e_sub.size, dtype=bool),
                        }
                    )
                )
        else:
            # Default direction metadata for train screens
            stype = str(row["SCREEN_TYPE"]) if pd.notna(row["SCREEN_TYPE"]) else ""
            if has_or:
                eval_dirs = [-1, 1]
            elif "Negative Selection" in stype and "Positive" not in stype:
                eval_dirs = [-1]
            else:
                eval_dirs = [1]

        meta_records.append(
            {
                "screen_id": sid,
                "pmid": str(row["PMID"]),
                "year": int(row["YEAR"]),
                "species_taxid": taxid,
                "organism_official": org,
                "cell_line": cell_line,
                "cell_type": cell_type,
                "crispr_modality": str(row["LIBRARY_METHODOLOGY"]) if pd.notna(row["LIBRARY_METHODOLOGY"]) else "-",
                "enzyme": str(row["ENZYME"]) if pd.notna(row["ENZYME"]) else "-",
                "screen_type": str(row["SCREEN_TYPE"]) if pd.notna(row["SCREEN_TYPE"]) else "-",
                "phenotype": pheno,
                "notes": notes,
                "phenotype_notes": pheno_notes,
                "condition_name": str(row["CONDITION_NAME"]) if pd.notna(row["CONDITION_NAME"]) else "-",
                "condition_dosage": str(row["CONDITION_DOSAGE"]) if pd.notna(row["CONDITION_DOSAGE"]) else "-",
                "duration": str(row["DURATION"]) if pd.notna(row["DURATION"]) else "-",
                "significance_criteria": sig_crit,
                "has_or_criteria": bool(has_or),
                "full_size_available": bool(fg_avail),
                "scores_size": int(row["SCORES_SIZE"]) if pd.notna(row["SCORES_SIZE"]) else 0,
                "score1_type": str(row["SCORE.1_TYPE"]) if pd.notna(row["SCORE.1_TYPE"]) else "-",
                "score2_type": str(row["SCORE.2_TYPE"]) if pd.notna(row["SCORE.2_TYPE"]) else "-",
                "score3_type": str(row["SCORE.3_TYPE"]) if pd.notna(row["SCORE.3_TYPE"]) else "-",
                "score4_type": str(row["SCORE.4_TYPE"]) if pd.notna(row["SCORE.4_TYPE"]) else "-",
                "score5_type": str(row["SCORE.5_TYPE"]) if pd.notna(row["SCORE.5_TYPE"]) else "-",
                "split": str(row["split"]),
                "primary_regime": str(row["primary_regime"]),
                "eval_regimes": eval_regs,
                "eval_directions": [int(x) for x in eval_dirs],
                "is_bidirectional": len(eval_dirs) == 2,
            }
        )

    # Append Frontier Screens SCREEN_17 (-17) and SCREEN_18 (-18, rescuing Nrk1 -> Nmrk1!)
    frontier_specs = [
        (
            -17,
            "SCREEN_17.tsv",
            "FRONTIER_SCREEN_17_PD1",
            2024,
            "3LL",
            "3LL Lewis lung carcinoma cells",
            "Knockout",
            "Cas9",
            "Positive and Negative Selection",
            "resistance vs sensitivity to in vivo PD-1 blockade",
            "In vivo anti-PD-1 immunotherapy screen in 3LL mouse lung carcinoma.",
            "anti-PD-1 antibody",
        ),
        (
            -18,
            "SCREEN_18.tsv",
            "PMID_39567691_GLIOCIDIN_2024",
            2024,
            "NG2-3112",
            "NG2-3112 mouse glioblastoma cells",
            "Knockout",
            "Cas9",
            "Positive and Negative Selection",
            "gliocidin sensitivity vs resistance in glioblastoma",
            "Chen et al. Nature Nov 2024 post-cutoff prodrug gliocidin screen targeting IMPDH2/de novo guanine biosynthesis.",
            "gliocidin",
        ),
    ]

    for sid, fname, pmid, yr, cline, ctype, mod, enz, stype, pheno, notes, cond in frontier_specs:
        fdf = pd.read_csv(diff_dir / fname, sep="\t")
        resolved_rows: list[tuple[int, bool, float, bool]] = []
        for sym, s1, h in zip(
            fdf["OFFICIAL_SYMBOL"].astype(str),
            pd.to_numeric(fdf["SCORE.1"], errors="coerce").fillna(0.0),
            fdf["HIT"].astype(str) == "YES",
        ):
            eid, is_exact = resolver.resolve(sym, 10090)
            if eid is not None:
                resolved_rows.append((eid, is_exact, float(s1), bool(h)))

        r_df = pd.DataFrame(resolved_rows, columns=["entrez_id", "is_exact", "s1", "is_hit"])
        r_df["abs_s1"] = r_df["s1"].abs()
        r_df = (
            r_df.sort_values(["is_exact", "is_hit", "abs_s1"], ascending=[False, False, False])
            .drop_duplicates(subset=["entrez_id"], keep="first")
            .reset_index(drop=True)
        )

        eids_arr = r_df["entrez_id"].to_numpy(dtype=np.int32)
        raw_s1 = r_df["s1"].to_numpy(dtype=np.float64)
        z_signed = rank_gauss_signed(raw_s1)
        hit_raw = r_df["is_hit"].to_numpy(dtype=bool)
        is_exact_arr = r_df["is_exact"].to_numpy(dtype=bool)
        fq_arr = np.array([fame_q_lookup[int(e)] for e in eids_arr], dtype=np.uint8)
        in_task_b = np.isin(eids_arr, list(diff_hits_only_eids[sid]))

        for d in (-1, 1):
            dir_hit = (hit_raw & ((raw_s1 * d) > 0.0)).astype(np.uint8)
            row_regs = [
                (["ood_frontier", "difficult_task_b"] if bool(tb) else ["ood_frontier"])
                for tb in in_task_b
            ]
            gt_chunks.append(
                pl.DataFrame(
                    {
                        "screen_id": np.full(eids_arr.size, sid, dtype=np.int32),
                        "direction": np.full(eids_arr.size, d, dtype=np.int8),
                        "entrez_id": eids_arr,
                        "regime": ["ood_frontier"] * eids_arr.size,
                        "regimes": row_regs,
                        "is_hit": dir_hit,
                        "z_signed": z_signed,
                        "target_z": (z_signed * float(d)).astype(np.float32),
                        "abs_effect": np.abs(z_signed).astype(np.float32),
                        "fame_quartile": fq_arr,
                        "in_simple_v2": np.zeros(eids_arr.size, dtype=bool),
                        "in_difficult_task_b": in_task_b,
                        "in_legacy_exact_filter": is_exact_arr,
                    }
                )
            )

        meta_records.append(
            {
                "screen_id": sid,
                "pmid": pmid,
                "year": yr,
                "species_taxid": 10090,
                "organism_official": "M. musculus",
                "cell_line": cline,
                "cell_type": ctype,
                "crispr_modality": mod,
                "enzyme": enz,
                "screen_type": stype,
                "phenotype": pheno,
                "notes": notes,
                "phenotype_notes": f"{pheno}. {notes}",
                "condition_name": cond,
                "condition_dosage": "-",
                "duration": "-",
                "significance_criteria": "Beta < 0 AND FDR < 0.05 OR Beta > 0 AND FDR < 0.05",
                "has_or_criteria": True,
                "full_size_available": True,
                "scores_size": int(eids_arr.size),
                "score1_type": "Beta Score",
                "score2_type": "FDR",
                "score3_type": "-",
                "score4_type": "-",
                "score5_type": "-",
                "split": "test_ood",
                "primary_regime": "ood_frontier",
                "eval_regimes": ["ood_frontier", "difficult_task_b"],
                "eval_directions": [-1, 1],
                "is_bidirectional": True,
            }
        )

    screens_meta_pl = pl.DataFrame(meta_records).sort("screen_id")
    ground_truth_pl = pl.concat(gt_chunks, how="vertical").sort(["screen_id", "direction", "entrez_id"])
    ground_truth_pl = validate_ground_truth_table(ground_truth_pl)
    return screens_meta_pl, ground_truth_pl


def _infer_legacy_model_and_prompt(rel_folder: str, branch: str) -> tuple[str, str, str]:
    fl = rel_folder.lower()
    provider = "xai" if ("xai" in fl or "grok" in fl) else "openai"
    if "grok-4-fast" in fl or "grok" in fl:
        model = "grok-4-fast-non-reasoning"
    elif "gpt-5-mini" in fl or "gpt5-mini" in fl or "gpt5mini" in fl:
        model = "gpt-5-mini"
    elif "gpt-5-nano" in fl or "gpt5-nano" in fl or "gpt5nano" in fl:
        model = "gpt-5-nano"
    elif "gpt-4.1-mini" in fl or "gpt41mini" in fl:
        model = "gpt-4.1-mini"
    elif "gpt-4.1-nano" in fl or "gpt41nano" in fl:
        model = "gpt-4.1-nano"
    elif "gpt-4o-mini" in fl or "gpt4o-mini" in fl or branch in ("origin/Hrishi", "origin/main"):
        model = "gpt-4o-mini"
    else:
        model = "unknown-llm"

    prompt = rel_folder.split("/")[-1]
    return provider, model, prompt


def _parse_single_legacy_tsv(
    raw_bytes_or_path: bytes | Path,
    *,
    fname: str,
    branch: str,
    rel_folder: str,
    resolver: SymbolResolver,
    needs_scope_suffix: bool,
) -> pl.DataFrame | None:
    if fname not in LEGACY_SCREEN_FILE_MAP:
        return None
    sid, direction, scope = LEGACY_SCREEN_FILE_MAP[fname]
    taxid = 9606 if sid > 0 else 10090

    if isinstance(raw_bytes_or_path, Path):
        df = pd.read_csv(raw_bytes_or_path, sep="\t")
    else:
        df = pd.read_csv(io.BytesIO(raw_bytes_or_path), sep="\t")

    if "gene" not in df.columns or "answer" not in df.columns or len(df) == 0:
        return None

    provider, model_fam, prompt_name = _infer_legacy_model_and_prompt(rel_folder, branch)
    run_id = f"{branch}:{rel_folder}::{scope}" if needs_scope_suffix else f"{branch}:{rel_folder}"

    eids: list[int] = []
    genes: list[str] = []
    raw_ans: list[str] = []
    scores: list[float] = []
    pred_hits: list[int] = []
    miss_flags: list[int] = []
    seen_eids: set[int] = set()

    for g_sym, ans in zip(df["gene"].astype(str), df["answer"]):
        eid, _ = resolver.resolve(g_sym, taxid)
        if eid is None or eid in seen_eids:
            continue
        seen_eids.add(eid)
        ans_str = "" if pd.isna(ans) else str(ans).strip()
        al = ans_str.lower()
        if al in POSITIVE_ANSWERS:
            sc, ph, ms = 1.0, 1, 0
        elif al in NEGATIVE_ANSWERS:
            sc, ph, ms = 0.0, 0, 0
        else:
            sc, ph, ms = 0.0, 0, 1

        eids.append(eid)
        genes.append(g_sym)
        raw_ans.append(ans_str if ans_str else "MISSING")
        scores.append(sc)
        pred_hits.append(ph)
        miss_flags.append(ms)

    if not eids:
        return None

    n = len(eids)
    return pl.DataFrame(
        {
            "run_id": [run_id] * n,
            "branch": [branch] * n,
            "provider": [provider] * n,
            "model_family": [model_fam] * n,
            "prompt_name": [prompt_name] * n,
            "benchmark_scope": [scope] * n,
            "screen_id": np.full(n, sid, dtype=np.int32),
            "direction": np.full(n, direction, dtype=np.int8),
            "entrez_id": np.array(eids, dtype=np.int32),
            "gene_symbol": genes,
            "raw_answer": raw_ans,
            "score": np.array(scores, dtype=np.float32),
            "pred_hit": np.array(pred_hits, dtype=np.uint8),
            "is_missing": np.array(miss_flags, dtype=np.uint8),
        }
    )


def build_legacy_predictions_and_leaderboard(
    acl_dir: Path,
    resolver: SymbolResolver,
    ground_truth_pl: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Consolidate all 85+ working-tree and git-branch legacy runs into legacy_predictions.parquet."""
    out_dir = acl_dir / LEGACY_OUTPUTS_SUBDIR
    repo_dir = acl_dir.parent
    chunks: list[pl.DataFrame] = []

    # 1. Working tree (HEAD / origin/Mert: 80 run folders)
    for root, _, files in os.walk(out_dir):
        valid_files = sorted(f for f in files if f in LEGACY_SCREEN_FILE_MAP)
        if not valid_files:
            continue
        rel_folder = os.path.relpath(root, out_dir).replace("\\", "/")
        scopes_in_folder = {LEGACY_SCREEN_FILE_MAP[f][2] for f in valid_files}
        needs_suffix = len(scopes_in_folder) > 1
        for f in valid_files:
            part = _parse_single_legacy_tsv(
                Path(root) / f,
                fname=f,
                branch="HEAD",
                rel_folder=rel_folder,
                resolver=resolver,
                needs_scope_suffix=needs_suffix,
            )
            if part is not None:
                chunks.append(part)

    # 2. Git branches (origin/Hrishi and origin/main)
    for br in LEGACY_GIT_BRANCHES:
        ls_out = subprocess.check_output(
            ["git", "-C", str(repo_dir), "ls-tree", "-r", "--name-only", br],
            text=True,
        )
        folder_files: dict[str, list[tuple[str, str]]] = defaultdict(list)
        prefix = f"immune-llm-acl/{LEGACY_OUTPUTS_SUBDIR.as_posix()}/"
        for line in ls_out.splitlines():
            if line.startswith(prefix) and line.endswith(".tsv"):
                fname = os.path.basename(line)
                if fname in LEGACY_SCREEN_FILE_MAP:
                    rel_folder = os.path.dirname(line[len(prefix) :])
                    folder_files[rel_folder].append((fname, line))

        for rel_folder, flist in sorted(folder_files.items()):
            scopes_in_folder = {LEGACY_SCREEN_FILE_MAP[fn][2] for fn, _ in flist}
            needs_suffix = len(scopes_in_folder) > 1
            for fname, git_path in sorted(flist):
                raw_bytes = subprocess.check_output(
                    ["git", "-C", str(repo_dir), "show", f"{br}:{git_path}"]
                )
                part = _parse_single_legacy_tsv(
                    raw_bytes,
                    fname=fname,
                    branch=br,
                    rel_folder=rel_folder,
                    resolver=resolver,
                    needs_scope_suffix=needs_suffix,
                )
                if part is not None:
                    chunks.append(part)

    legacy_pl = pl.concat(chunks, how="vertical").sort(["run_id", "screen_id", "direction", "entrez_id"])
    legacy_pl = validate_predictions_table(legacy_pl, require_run_id=True)

    # Score legacy runs only on their target benchmark scope.
    # Note: on ood_frontier (SCREEN_18), legacy runs dropped 2,487 alias-resolved genes (incl. Nrk1/Nmrk1);
    # evaluate_predictions keeps ALL 19,539 ground-truth genes in the denominator (Gate 4!).
    lb_rows: list[pl.DataFrame] = []
    meta_cols = ["branch", "provider", "model_family", "prompt_name", "benchmark_scope"]
    for (run_id_val,), r_df in legacy_pl.group_by(["run_id"], maintain_order=True):
        scope = str(r_df["benchmark_scope"][0])
        _, reg_sum = evaluate_predictions(
            r_df.drop("run_id"),
            ground_truth_pl,
            only_scored_tasks=True,
            regime_filter=[scope],
        )
        if reg_sum.height == 0:
            continue
        extra = [pl.lit(str(run_id_val)).alias("run_id")]
        for mc in meta_cols:
            extra.append(pl.lit(str(r_df[mc][0])).alias(mc))
        reg_sum = reg_sum.with_columns(extra)
        front = ["run_id", *meta_cols]
        rest = [c for c in reg_sum.columns if c not in front]
        lb_rows.append(reg_sum.select([*front, *rest]))

    leaderboard_pl = pl.concat(lb_rows, how="diagonal_relaxed").sort(
        ["regime", "mcc"], descending=[False, True]
    )
    return legacy_pl, leaderboard_pl


def build_all_v2_artifacts(out_dir: Path | None = None) -> dict[str, Any]:
    """Execute full Step 1 build of VirtualCRISPR-Bench v2 Parquet tables."""
    t0 = time.perf_counter()
    check_build_inputs(ARCHIVE_ACL_DIR)
    d_out = out_dir or DATA_V2_DIR
    d_out.mkdir(parents=True, exist_ok=True)

    all_idx = _load_all_biogrid_indices(ARCHIVE_ACL_DIR)
    meta_df = _assign_splits_and_regimes(all_idx)

    gene_cat_pl, resolver, fame_q_lookup = build_gene_catalog_and_resolver(ARCHIVE_ACL_DIR, meta_df)
    valid_by_tax = {
        9606: set(gene_cat_pl.filter(pl.col("species_taxid") == 9606)["entrez_id"].to_list()),
        10090: set(gene_cat_pl.filter(pl.col("species_taxid") == 10090)["entrez_id"].to_list()),
    }

    screens_meta_pl, ground_truth_pl = build_screens_meta_and_ground_truth(
        ARCHIVE_ACL_DIR,
        meta_df,
        resolver,
        fame_q_lookup,
        valid_by_tax,
    )

    legacy_preds_pl, leaderboard_legacy_pl = build_legacy_predictions_and_leaderboard(
        ARCHIVE_ACL_DIR,
        resolver,
        ground_truth_pl,
    )

    _write_parquet_zstd(gene_cat_pl, d_out / "gene_catalog.parquet", GENE_CATALOG_SCHEMA)
    _write_screens_meta_with_cal_fold(screens_meta_pl, d_out / "screens_meta.parquet")
    _write_parquet_zstd(ground_truth_pl, d_out / "ground_truth.parquet", GROUND_TRUTH_SCHEMA)
    _write_parquet_zstd(legacy_preds_pl, d_out / "legacy_predictions.parquet", LEGACY_PREDICTIONS_SCHEMA)
    _write_parquet_zstd(leaderboard_legacy_pl, d_out / "leaderboard_legacy.parquet")

    elapsed = time.perf_counter() - t0
    stats = {
        "elapsed_sec": round(elapsed, 2),
        "gene_catalog_rows": gene_cat_pl.height,
        "screens_meta_rows": screens_meta_pl.height,
        "ground_truth_rows": ground_truth_pl.height,
        "legacy_predictions_rows": legacy_preds_pl.height,
        "legacy_unique_runs": legacy_preds_pl["run_id"].n_unique(),
        "leaderboard_legacy_rows": leaderboard_legacy_pl.height,
        "splits": screens_meta_pl.group_by("split").len().sort("split").to_dicts(),
        "cal_folds": _cal_fold_summary(screens_meta_pl),
    }
    return stats


def _cal_fold_summary(screens_meta_pl: pl.DataFrame) -> dict[str, Any]:
    fmap = assign_cal_folds(screens_meta_pl)
    out: dict[str, Any] = {}
    cal = screens_meta_pl.filter(pl.col("split") == "cal_2022")
    for fold in (CAL_FOLD_FIT, CAL_FOLD_CONF):
        sub = cal.filter(pl.col("screen_id").is_in([s for s, f in fmap.items() if f == fold]))
        ev = sub.filter(pl.col("eval_regimes").list.len() > 0)
        out[fold] = {
            "n_screens": sub.height,
            "n_pmids": sub["pmid"].n_unique(),
            "n_eval_screens": ev.height,
            "n_eval_tasks": int(ev["eval_directions"].list.len().sum() or 0),
            "n_eval_activation_tasks": int(
                ev.filter(pl.col("crispr_modality") == "Activation")["eval_directions"].list.len().sum() or 0
            ),
        }
    return out


def _write_screens_meta_with_cal_fold(screens_meta_pl: pl.DataFrame, out_path: Path) -> None:
    """Write screens_meta with the canonical schema plus a ``cal_fold`` column.

    ``split`` keeps the value 'cal_2022' for backward compatibility; ``cal_fold`` is 'cal_fit' or
    'cal_conf' for cal_2022 screens and null elsewhere (deterministic PMID-grouped assignment).
    """
    fmap = assign_cal_folds(screens_meta_pl)
    tbl = screens_meta_pl.to_arrow().select(SCREENS_META_SCHEMA.names).cast(SCREENS_META_SCHEMA)
    fold_col = pa.array(
        [fmap.get(int(s)) for s in screens_meta_pl["screen_id"].to_list()], type=pa.string()
    )
    tbl = tbl.append_column("cal_fold", fold_col)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(tbl, out_path, compression="zstd", compression_level=9, use_dictionary=True)


if __name__ == "__main__":
    summary = build_all_v2_artifacts()
    for k, v in summary.items():
        print(f"{k}: {v}")
