"""Leakage-controlled external gene features: DepMap 21Q4 summaries and STRING v11.5 spectral embedding.

DepMap block (human genes; mouse via NCBI human-mouse orthologs):
  * every DepMap cell line whose normalized base name matches a cell line of any screen with
    split in {cal_2022, test_ood} is removed BEFORE any statistic is computed;
  * per-gene mean, SD, fraction of lines with effect < -0.5, number of lines, and 32-d truncated
    SVD gene loadings (U * S) of the gene-centered gene x line matrix.

STRING block (per species):
  * only the ``experimental`` and ``database`` channels of protein.links.detailed v11.5 are used
    (no text-mining, co-expression, neighborhood, fusion or co-occurrence);
  * channels are combined with the STRING prior-corrected noisy-OR (prior 0.041); edges with
    combined score >= 400 are kept;
  * a 64-d embedding is taken from the truncated SVD of the symmetric normalized adjacency
    D^-1/2 W D^-1/2 (U * sqrt(S)), plus log1p weighted degree.

Output: ``data_external/gene_features_external.parquet`` (one row per gene_catalog gene) and
``data_external/gene_features_provenance.json``.

Usage:
    python -m vcrispr.external.gene_features
"""

from __future__ import annotations

import gzip
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl

from vcrispr import DATA_V2_DIR
from vcrispr.external import EXTERNAL_DIR, MANIFEST_PATH, RAW_DIR

HELDOUT_SPLITS = ("cal_2022", "test_ood")
DEPMAP_DIR = RAW_DIR / "depmap_21q4"
STRING_DIR = RAW_DIR / "string_v11.5"
DEPMAP_SVD_DIM = 32
STRING_DIM = 64
STRING_MIN_SCORE = 400
STRING_PRIOR = 0.041
STRING_CHANNELS_USED = ("experimental", "database")
STRING_CHANNELS_EXCLUDED = ("neighborhood", "fusion", "cooccurence", "coexpression", "textmining")
OUT_PARQUET = EXTERNAL_DIR / "gene_features_external.parquet"
OUT_PROVENANCE = EXTERNAL_DIR / "gene_features_provenance.json"

# Engineering / reporter / clone tags appended to parental cell line names
_SUFFIX_TAGS = (
    "RELAMNEONGREEN", "MNEONGREEN", "DELTASTAT1", "SUNTAG", "GFP110", "GFP", "ACE2", "CAS9",
    "DCAS9", "KRAB", "VP64", "KO", "WT", "PARENTAL",
)


# --------------------------------------------------------------------------------------------
# Cell line normalization (mirrors build_v2._norm_cell, plus suffix-tag stripping)
# --------------------------------------------------------------------------------------------
def norm_cell(name: str) -> str:
    """Uppercase alphanumeric-only key (same rule as ``benchmark.build_v2._norm_cell``)."""
    return re.sub(r"[^A-Z0-9]", "", str(name).upper())


def base_cell(name: str) -> str:
    """Normalized parental base name: strips clone tags and engineering suffixes repeatedly."""
    n = norm_cell(name)
    n = re.sub(r"CLONE\d*[A-Z]?$", "", n)
    changed = True
    while changed and n:
        changed = False
        for tag in _SUFFIX_TAGS:
            if n.endswith(tag) and len(n) - len(tag) >= 2:
                n = n[: -len(tag)]
                changed = True
    return n


def _keys_match(a: str, b: str) -> bool:
    """Exact match, or prefix match when the shorter key has >= 4 characters (derivative lines)."""
    if not a or not b:
        return False
    if a == b:
        return True
    if min(len(a), len(b)) >= 4:
        return a.startswith(b) or b.startswith(a)
    return False


def heldout_cell_keys(screens_meta_path: Path | None = None) -> dict[str, list[str]]:
    """{normalized key: [raw held-out cell_line strings]} for cal_2022 / test_ood screens."""
    sm = pl.read_parquet(screens_meta_path or (DATA_V2_DIR / "screens_meta.parquet"))
    raw = sm.filter(pl.col("split").is_in(list(HELDOUT_SPLITS)))["cell_line"].drop_nulls().unique().to_list()
    keys: dict[str, list[str]] = defaultdict(list)
    for c in raw:
        for k in {norm_cell(c), base_cell(c)}:
            if len(k) >= 2 and k not in ("UNKNOWN",):
                keys[k].append(c)
    return dict(keys)


def depmap_heldout_exclusions(sample_info: pl.DataFrame, keys: dict[str, list[str]]) -> pl.DataFrame:
    """DepMap lines whose name / stripped name / CCLE prefix / alias matches any held-out key."""
    rows = []
    for r in sample_info.iter_rows(named=True):
        names = [r.get("cell_line_name"), r.get("stripped_cell_line_name")]
        ccle = r.get("CCLE_Name")
        if ccle:
            names.append(str(ccle).split("_")[0])
        for al in str(r.get("alias") or "").split(","):
            if al.strip():
                names.append(al.strip())
        dkeys = {base_cell(n) for n in names if n} | {norm_cell(n) for n in names if n}
        hits = sorted({raw for dk in dkeys for hk, raws in keys.items() if _keys_match(dk, hk) for raw in raws})
        if hits:
            rows.append({"DepMap_ID": r["DepMap_ID"], "cell_line_name": r.get("cell_line_name"),
                         "stripped_cell_line_name": r.get("stripped_cell_line_name"), "matched_heldout": hits})
    return pl.DataFrame(rows, schema={"DepMap_ID": pl.String, "cell_line_name": pl.String,
                                      "stripped_cell_line_name": pl.String, "matched_heldout": pl.List(pl.String)})


# --------------------------------------------------------------------------------------------
# DepMap
# --------------------------------------------------------------------------------------------
def load_depmap_effect() -> tuple[np.ndarray, list[str], list[int]]:
    """Return (lines x genes float32 matrix, DepMap_IDs, Entrez IDs) from CRISPR_gene_effect.csv."""
    df = pl.read_csv(DEPMAP_DIR / "CRISPR_gene_effect.csv", infer_schema_length=0)
    ids = df["DepMap_ID"].to_list()
    gene_cols = [c for c in df.columns if c != "DepMap_ID"]
    entrez = [int(re.search(r"\((\d+)\)\s*$", c).group(1)) for c in gene_cols]
    X = df.select([pl.col(c).cast(pl.Float32, strict=False) for c in gene_cols]).to_numpy().astype(np.float32)
    return X, ids, entrez


def depmap_summaries(X: np.ndarray, entrez: list[int], k: int = DEPMAP_SVD_DIM) -> pl.DataFrame:
    """Gene-level summaries over the (already filtered) lines x genes matrix."""
    n_obs = np.sum(~np.isnan(X), axis=0)
    mean = np.nanmean(X, axis=0)
    sd = np.nanstd(X, axis=0, ddof=1)
    frac = np.nansum(X < -0.5, axis=0) / np.maximum(n_obs, 1)
    G = X.T.copy()  # genes x lines
    G = np.where(np.isnan(G), mean[:, None], G) - mean[:, None]
    U, S, _ = np.linalg.svd(G.astype(np.float64), full_matrices=False)
    load = (U[:, :k] * S[:k]).astype(np.float32)
    return pl.DataFrame({
        "entrez_id": pl.Series(entrez, dtype=pl.Int32),
        "depmap_mean": mean.astype(np.float32),
        "depmap_sd": sd.astype(np.float32),
        "depmap_frac_lt_m05": frac.astype(np.float32),
        "depmap_n_lines": n_obs.astype(np.int32),
        "depmap_svd": pl.Series(load, dtype=pl.Array(pl.Float32, k)),
    })


def load_human_mouse_orthologs() -> tuple[dict[int, int], str]:
    """{mouse Entrez: human Entrez} from NCBI gene_orthologs (1:1 preferred); falls back to symbol match."""
    path = RAW_DIR / "ncbi" / "gene_orthologs.gz"
    if not path.exists():
        return {}, "symbol_uppercase_fallback"
    m2h: dict[int, list[int]] = defaultdict(list)
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            t1, g1, _, t2, g2 = line.rstrip("\n").split("\t")
            if t1 == "9606" and t2 == "10090":
                m2h[int(g2)].append(int(g1))
            elif t1 == "10090" and t2 == "9606":
                m2h[int(g1)].append(int(g2))
    return {m: sorted(h)[0] for m, h in m2h.items()}, "ncbi_gene_orthologs"


# --------------------------------------------------------------------------------------------
# STRING
# --------------------------------------------------------------------------------------------
_ENTREZ_SOURCES = (
    "Ensembl_HGNC_Entrez_Gene_ID", "Ensembl_HGNC_Entrez_Gene_ID(supplied_by_NCBI)",
    "Ensembl_UniProt_DR_GeneID", "BLAST_UniProt_DR_GeneID",
    "Ensembl_HGNC_UniProt_ID(supplied_by_UniProt)_DR_GeneID", "BLAST_KEGG_GENEID",
)


def string_protein_to_entrez(taxid: int, catalog_ids: set[int]) -> dict[str, int]:
    """STRING protein -> Entrez (highest-priority numeric GeneID alias that is in the catalog)."""
    prio = {s: i for i, s in enumerate(_ENTREZ_SOURCES)}
    best: dict[str, tuple[int, int]] = {}
    with gzip.open(STRING_DIR / f"{taxid}.protein.aliases.v11.5.txt.gz", "rt") as fh:
        fh.readline()
        for line in fh:
            pid, alias, src = line.rstrip("\n").split("\t")
            if src not in prio or not alias.isdigit():
                continue
            gid = int(alias)
            if gid not in catalog_ids:
                continue
            p = prio[src]
            if pid not in best or p < best[pid][0]:
                best[pid] = (p, gid)
    return {pid: g for pid, (_, g) in best.items()}


def combine_channels(scores: np.ndarray, prior: float = STRING_PRIOR) -> np.ndarray:
    """STRING prior-corrected noisy-OR over channel scores (0..1000 ints) -> 0..1000 combined."""
    s = scores.astype(np.float64) / 1000.0
    s_np = np.clip((s - prior) / (1.0 - prior), 0.0, 1.0)
    s_np = np.where(s > 0, s_np, 0.0)
    tot_np = 1.0 - np.prod(1.0 - s_np, axis=1)
    tot = tot_np + prior * (1.0 - tot_np)
    tot = np.where(np.all(scores == 0, axis=1), 0.0, tot)
    return np.round(tot * 1000.0)


def load_string_edges(taxid: int, p2e: dict[str, int], min_score: int = STRING_MIN_SCORE,
                      links_path: Path | None = None) -> tuple[pl.DataFrame, dict]:
    """Gene-level undirected edges using only experimental + database channels."""
    lf = pl.read_csv(links_path or (STRING_DIR / f"{taxid}.protein.links.detailed.v11.5.txt.gz"), separator=" ")
    header = lf.columns
    assert header[-1] == "combined_score" and "textmining" in header
    used = lf.select(list(STRING_CHANNELS_USED)).to_numpy()
    comb = combine_channels(used)
    edges = pl.DataFrame({"p1": lf["protein1"], "p2": lf["protein2"], "score": comb})
    n_raw = edges.height
    edges = edges.filter(pl.col("score") >= min_score)
    mp = pl.DataFrame({"pid": list(p2e), "eid": list(p2e.values())}, schema={"pid": pl.String, "eid": pl.Int32})
    edges = (edges.join(mp.rename({"pid": "p1", "eid": "g1"}), on="p1").join(mp.rename({"pid": "p2", "eid": "g2"}), on="p2")
             .filter(pl.col("g1") != pl.col("g2"))
             # links file lists both directions; canonicalize to g1 < g2, max over protein pairs per gene pair
             .with_columns(pl.min_horizontal("g1", "g2").alias("a"), pl.max_horizontal("g1", "g2").alias("b"))
             .group_by(["a", "b"]).agg(pl.col("score").max())
             .rename({"a": "g1", "b": "g2"}).sort(["g1", "g2"]))
    info = {"links_rows": n_raw, "header": header, "channels_used": list(STRING_CHANNELS_USED),
            "edges_after_threshold_gene_level": edges.height}
    return edges, info


def spectral_embedding(edges: pl.DataFrame, k: int = STRING_DIM) -> tuple[list[int], np.ndarray, np.ndarray]:
    from scipy.sparse import coo_matrix, diags
    from sklearn.utils.extmath import randomized_svd

    nodes = sorted(set(edges["g1"].to_list()) | set(edges["g2"].to_list()))
    pos = {g: i for i, g in enumerate(nodes)}
    r = np.array([pos[g] for g in edges["g1"].to_list()])
    c = np.array([pos[g] for g in edges["g2"].to_list()])
    w = edges["score"].to_numpy() / 1000.0
    n = len(nodes)
    W = coo_matrix((np.r_[w, w], (np.r_[r, c], np.r_[c, r])), shape=(n, n)).tocsr()
    W.sum_duplicates()
    deg = np.asarray(W.sum(axis=1)).ravel()
    dinv = diags(1.0 / np.sqrt(np.maximum(deg, 1e-12)))
    A = (dinv @ W @ dinv).astype(np.float64)
    # randomized_svd avoids ARPACK stalling on multiplicity-1 eigenvalues from small disconnected components.
    U, S, _ = randomized_svd(A, n_components=k, n_iter=8, random_state=0)
    order = np.argsort(-S)
    emb = (U[:, order] * np.sqrt(S[order])).astype(np.float32)
    # deterministic sign: largest-magnitude entry of each component positive
    sgn = np.sign(emb[np.abs(emb).argmax(axis=0), np.arange(k)])
    emb *= np.where(sgn == 0, 1, sgn)
    return nodes, emb, np.log1p(deg).astype(np.float32)


# --------------------------------------------------------------------------------------------
def build(out_parquet: Path = OUT_PARQUET, out_prov: Path = OUT_PROVENANCE) -> dict:
    t0 = time.time()
    gc = pl.read_parquet(DATA_V2_DIR / "gene_catalog.parquet").select(["entrez_id", "species_taxid", "official_symbol"])
    prov: dict = {"inputs": {}, "heldout_splits": list(HELDOUT_SPLITS)}
    if MANIFEST_PATH.exists():
        man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["files"]
        prov["inputs"] = {k: {kk: v[kk] for kk in ("url", "release", "release_date", "sha256")} for k, v in man.items()
                          if not k.startswith("uniprot/")}

    # ---------------- DepMap ----------------
    si = pl.read_csv(DEPMAP_DIR / "sample_info.csv", infer_schema_length=0)
    keys = heldout_cell_keys()
    excl = depmap_heldout_exclusions(si, keys)
    excl_ids = set(excl["DepMap_ID"].to_list())
    X, line_ids, entrez = load_depmap_effect()
    keep = np.array([lid not in excl_ids for lid in line_ids])
    included_ids = [lid for lid, k in zip(line_ids, keep) if k]
    excluded_in_matrix = sorted(set(line_ids) & excl_ids)
    print(f"[DepMap] lines in matrix={len(line_ids)}, excluded (held-out match)={len(excluded_in_matrix)}, kept={len(included_ids)}")
    for r in excl.filter(pl.col("DepMap_ID").is_in(excluded_in_matrix)).iter_rows(named=True):
        print(f"    exclude {r['DepMap_ID']} {r['cell_line_name']} <- {r['matched_heldout']}")
    dm = depmap_summaries(X[keep], entrez)

    human_ids = set(gc.filter(pl.col("species_taxid") == 9606)["entrez_id"].to_list())
    dm_h = dm.filter(pl.col("entrez_id").is_in(list(human_ids))).with_columns(pl.lit("human_direct").alias("depmap_source"))
    m2h, orth_method = load_human_mouse_orthologs()
    mouse = gc.filter(pl.col("species_taxid") == 10090)
    if orth_method == "symbol_uppercase_fallback":
        hsym = dict(zip(gc.filter(pl.col("species_taxid") == 9606)["official_symbol"].str.to_uppercase().to_list(),
                        gc.filter(pl.col("species_taxid") == 9606)["entrez_id"].to_list()))
        m2h = {m: hsym[s.upper()] for m, s in zip(mouse["entrez_id"].to_list(), mouse["official_symbol"].to_list()) if s.upper() in hsym}
    mmap = pl.DataFrame({"entrez_id": list(m2h), "human_entrez": list(m2h.values())}, schema={"entrez_id": pl.Int32, "human_entrez": pl.Int32})
    dm_m = (mouse.select("entrez_id").join(mmap, on="entrez_id")
            .join(dm.rename({"entrez_id": "human_entrez"}), on="human_entrez").drop("human_entrez")
            .with_columns(pl.lit(f"mouse_via_{orth_method}").alias("depmap_source")))
    dm_all = pl.concat([dm_h, dm_m.select(dm_h.columns)])

    prov["depmap"] = {
        "release": "DepMap Public 21Q4", "matrix": "CRISPR_gene_effect.csv",
        "lines_in_matrix": len(line_ids), "lines_excluded": len(excluded_in_matrix), "lines_included": len(included_ids),
        "excluded_lines": excl.filter(pl.col("DepMap_ID").is_in(excluded_in_matrix)).to_dicts(),
        "excluded_lines_not_in_matrix": excl.filter(~pl.col("DepMap_ID").is_in(excluded_in_matrix)).height,
        "included_depmap_ids": included_ids,
        "heldout_cell_keys": {k: v for k, v in sorted(keys.items())},
        "normalization": "uppercase, strip non-alphanumerics, strip clone/engineering suffix tags; exact match or prefix match if shorter key >= 4 chars",
        "features": ["mean", "sd(ddof=1)", "fraction effect < -0.5", "n_lines", f"{DEPMAP_SVD_DIM}-d SVD gene loadings U*S (gene-centered, NaN->gene mean)"],
        "mouse_ortholog_method": orth_method,
        "mouse_ortholog_note": "NCBI gene_orthologs human-mouse pairs; first human GeneID if several" if orth_method == "ncbi_gene_orthologs"
        else "FLAG: uppercase symbol match fallback (no ortholog table available)",
    }

    # ---------------- STRING ----------------
    st_frames = []
    prov["string"] = {"release": "STRING v11.5", "channels_used": list(STRING_CHANNELS_USED),
                      "channels_excluded": list(STRING_CHANNELS_EXCLUDED), "min_combined_score": STRING_MIN_SCORE,
                      "prior": STRING_PRIOR, "embedding": f"truncated SVD (k={STRING_DIM}) of D^-1/2 W D^-1/2, U*sqrt(S)", "species": {}}
    for taxid in (9606, 10090):
        cat = set(gc.filter(pl.col("species_taxid") == taxid)["entrez_id"].to_list())
        p2e = string_protein_to_entrez(taxid, cat)
        edges, info = load_string_edges(taxid, p2e)
        nodes, emb, ldeg = spectral_embedding(edges)
        print(f"[STRING] taxid={taxid}: proteins mapped={len(p2e)}, gene edges={edges.height}, nodes={len(nodes)}")
        st_frames.append(pl.DataFrame({
            "entrez_id": pl.Series(nodes, dtype=pl.Int32),
            "string_log_degree": ldeg,
            "string_spec": pl.Series(emb, dtype=pl.Array(pl.Float32, STRING_DIM)),
        }))
        info.update({"proteins_mapped_to_catalog": len(p2e), "nodes": len(nodes)})
        prov["string"]["species"][str(taxid)] = info
    st = pl.concat(st_frames)

    # ---------------- Assemble ----------------
    out = (gc.select(["entrez_id", "species_taxid"])
           .join(dm_all, on="entrez_id", how="left")
           .join(st, on="entrez_id", how="left"))
    esm_idx = EXTERNAL_DIR / "esm2_gene.parquet"
    esm_ids = set(pl.read_parquet(esm_idx)["entrez_id"].to_list()) if esm_idx.exists() else set()
    out = out.with_columns(
        pl.col("depmap_mean").is_not_null().alias("has_depmap"),
        pl.col("string_spec").is_not_null().alias("has_string"),
        pl.col("entrez_id").is_in(list(esm_ids)).alias("has_esm"),
    )
    out.write_parquet(out_parquet)

    cov = {}
    for taxid in (9606, 10090):
        sub = out.filter(pl.col("species_taxid") == taxid)
        cov[str(taxid)] = {"catalog_genes": sub.height,
                           **{b: {"n": int(sub[f"has_{b}"].sum()), "frac": round(float(sub[f"has_{b}"].mean()), 4)}
                              for b in ("depmap", "string", "esm")}}
    prov["coverage"] = cov
    prov["schema"] = {k: str(v) for k, v in out.schema.items()}
    prov["runtime_sec"] = round(time.time() - t0, 1)
    out_prov.write_text(json.dumps(prov, indent=2, default=str), encoding="utf-8")
    print(json.dumps(cov, indent=2), f"runtime {prov['runtime_sec']}s")
    return prov


def main(argv=None) -> dict:
    """CLI / orchestrator entry point for building external DepMap + STRING gene features."""
    return build()


if __name__ == "__main__":
    build()
