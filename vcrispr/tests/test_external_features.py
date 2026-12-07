"""Leakage gates for external gene features (DepMap 21Q4, STRING v11.5, ESM-2) and the literature grounder."""

from __future__ import annotations

import gzip
import json
from datetime import date

import httpx
import numpy as np
import polars as pl
import pytest

from vcrispr.external import EXTERNAL_DIR, MANIFEST_PATH, RAW_DIR, RELEASE_DATE_CEILING
from vcrispr.external import gene_features as gf
from vcrispr.rag.perturbation_grounder import (
    PerturbationGrounder,
    build_dated_epmc_query,
    extract_numeric_pmid,
)

PROV_PATH = EXTERNAL_DIR / "gene_features_provenance.json"
FEAT_PATH = EXTERNAL_DIR / "gene_features_external.parquet"

needs_manifest = pytest.mark.skipif(not MANIFEST_PATH.exists(), reason="external downloads not present")
needs_features = pytest.mark.skipif(not (PROV_PATH.exists() and FEAT_PATH.exists()), reason="gene features not built")


# ------------------------------------------------------------------------------------- manifest
@needs_manifest
def test_manifest_release_dates_within_ceiling() -> None:
    files = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["files"]
    required = [
        "depmap_21q4/CRISPR_gene_effect.csv",
        "depmap_21q4/sample_info.csv",
        "string_v11.5/9606.protein.links.detailed.v11.5.txt.gz",
        "string_v11.5/10090.protein.links.detailed.v11.5.txt.gz",
    ]
    for k in required:
        assert k in files, f"missing manifest entry {k}"
    constrained = {k: v for k, v in files.items() if k.startswith(("depmap", "string"))}
    assert constrained
    for k, v in constrained.items():
        assert v["date_constrained"] is True, k
        assert date.fromisoformat(v["release_date"]) <= date.fromisoformat(RELEASE_DATE_CEILING), k
        if v.get("file_last_modified"):
            assert v["file_last_modified"] <= RELEASE_DATE_CEILING, k
        assert len(v["sha256"]) == 64 and v["size_bytes"] > 0
    assert "21Q4" in files["depmap_21q4/CRISPR_gene_effect.csv"]["release"]
    assert "v11.5" in files["string_v11.5/9606.protein.links.detailed.v11.5.txt.gz"]["release"]


# ------------------------------------------------------------------------------------- DepMap
def test_cell_line_normalization_rules() -> None:
    assert gf.base_cell("A549-ACE2-Cas9-GFP1\u201310") == "A549"
    assert gf.base_cell("A549-deltaSTAT1-SunTag") == "A549"
    assert gf.base_cell("HEK293T/ACE2") == "HEK293T"
    assert gf.base_cell("HeLa RelA-mNeonGreen") == "HELA"
    assert gf._keys_match("HUH751", "HUH7")
    assert not gf._keys_match("HEL", "HELA")  # short keys require exact match


@needs_features
def test_no_heldout_cell_line_contributes_to_depmap() -> None:
    prov = json.loads(PROV_PATH.read_text(encoding="utf-8"))
    included = set(prov["depmap"]["included_depmap_ids"])
    # Independent recomputation of the exclusion set from screens_meta + sample_info
    si = pl.read_csv(RAW_DIR / "depmap_21q4" / "sample_info.csv", infer_schema_length=0)
    excl = set(gf.depmap_heldout_exclusions(si, gf.heldout_cell_keys())["DepMap_ID"].to_list())
    assert excl, "expected at least one held-out cell line in DepMap"
    assert not (included & excl)
    assert {r["DepMap_ID"] for r in prov["depmap"]["excluded_lines"]} <= excl

    # Simple exact-name check independent of the prefix rule
    sm = pl.read_parquet(gf.DATA_V2_DIR / "screens_meta.parquet")
    held = {gf.norm_cell(c) for c in sm.filter(pl.col("split").is_in(["cal_2022", "test_ood"]))["cell_line"].drop_nulls().to_list()}
    for r in si.iter_rows(named=True):
        if gf.norm_cell(r["stripped_cell_line_name"] or "") in held:
            assert r["DepMap_ID"] not in included, r

    # Numeric check: stored summaries equal statistics over included lines only
    feats = pl.read_parquet(FEAT_PATH).filter(pl.col("depmap_source") == "human_direct")
    eff = pl.read_csv(RAW_DIR / "depmap_21q4" / "CRISPR_gene_effect.csv", infer_schema_length=0)
    col_by_entrez = {int(c.rsplit("(", 1)[1].rstrip(")")): c for c in eff.columns[1:]}
    sub = eff.filter(pl.col("DepMap_ID").is_in(list(included)))
    assert sub.height == len(included) == prov["depmap"]["lines_included"]
    for row in feats.head(25).iter_rows(named=True):
        x = sub[col_by_entrez[row["entrez_id"]]].cast(pl.Float64, strict=False).drop_nulls().to_numpy()
        assert row["depmap_n_lines"] == x.size <= len(included)
        assert np.isclose(row["depmap_mean"], x.mean(), atol=1e-4)


# ------------------------------------------------------------------------------------- STRING
def test_string_edges_ignore_textmining(tmp_path) -> None:
    links = tmp_path / "links.txt.gz"
    with gzip.open(links, "wt") as fh:
        fh.write("protein1 protein2 neighborhood fusion cooccurence coexpression experimental database textmining combined_score\n")
        fh.write("9606.P1 9606.P2 0 0 0 999 0 0 999 999\n")  # literature/co-expression only -> dropped
        fh.write("9606.P1 9606.P3 0 0 0 0 900 0 0 900\n")  # experimental -> kept
        fh.write("9606.P2 9606.P3 0 0 0 0 0 500 950 970\n")  # database 500 -> kept with score from database only
    p2e = {"9606.P1": 1, "9606.P2": 2, "9606.P3": 3}
    edges, info = gf.load_string_edges(9606, p2e, links_path=links)
    pairs = {(a, b): s for a, b, s in edges.iter_rows()}
    assert (1, 2) not in pairs
    assert pairs[(1, 3)] == 900
    assert pairs[(2, 3)] == 500
    assert info["channels_used"] == ["experimental", "database"]


@needs_features
def test_string_provenance_excludes_textmining() -> None:
    prov = json.loads(PROV_PATH.read_text(encoding="utf-8"))["string"]
    assert prov["channels_used"] == ["experimental", "database"]
    assert "textmining" in prov["channels_excluded"] and "textmining" not in prov["channels_used"]
    assert prov["min_combined_score"] >= 400
    feats = pl.read_parquet(FEAT_PATH)
    for c in ("has_depmap", "has_string", "has_esm", "entrez_id", "species_taxid"):
        assert c in feats.columns
    assert feats.schema["string_spec"] == pl.Array(pl.Float32, 64)
    assert feats.schema["depmap_svd"] == pl.Array(pl.Float32, 32)


# ------------------------------------------------------------------------------------- ESM-2
@pytest.mark.skipif(not (EXTERNAL_DIR / "esm2_gene.parquet").exists(), reason="ESM-2 embeddings not built")
def test_esm_embeddings_shape_and_alignment() -> None:
    idx = pl.read_parquet(EXTERNAL_DIR / "esm2_gene.parquet")
    emb = np.load(EXTERNAL_DIR / "esm2_gene_emb.npy", mmap_mode="r")
    assert emb.dtype == np.float16 and emb.shape == (idx.height, 1280)
    assert idx["row"].to_list() == list(range(idx.height))
    assert idx.select(["entrez_id", "species_taxid"]).is_duplicated().sum() == 0
    assert np.isfinite(np.asarray(emb[:200], dtype=np.float32)).all()


# ------------------------------------------------------------------------------------- grounder
def test_grounder_query_has_date_ceiling_and_excludes_own_pmid() -> None:
    g = PerturbationGrounder()
    q, ceiling, own = g.prepare_epmc_query('"RelA" AND CRISPR', screen_pmid="35050652", screen_year=2022)
    assert ceiling == date(2022, 1, 1)
    assert "FIRST_PDATE:[1900-01-01 TO 2021-12-31]" in q
    assert "NOT (EXT_ID:35050652 AND SRC:MED)" in q
    assert own == "35050652"
    q2, c2, _ = g.prepare_epmc_query("x", screen_pmid="PMID_39567691_GLIOCIDIN_2024", screen_pub_date="2024-11-20")
    assert "TO 2024-11-19]" in q2 and "EXT_ID:39567691" in q2
    assert extract_numeric_pmid("FRONTIER_SCREEN_17_PD1") is None
    with pytest.raises(ValueError):
        g.prepare_epmc_query("x")
    assert "FIRST_PDATE" in build_dated_epmc_query("x", ceiling=date(2020, 1, 1), exclude_pmid=None)


def test_grounder_post_filters_results_and_defaults(tmp_path) -> None:
    from vcrispr import DATA_V2_DIR

    payload = {"resultList": {"result": [
        {"pmid": "35050652", "title": "own paper", "firstPublicationDate": "2021-06-01", "pubYear": "2021"},
        {"pmid": "1", "title": "later paper", "firstPublicationDate": "2022-03-01", "pubYear": "2022"},
        {"pmid": "2", "title": "earlier paper", "firstPublicationDate": "2019-05-05", "pubYear": "2019"},
    ]}}
    client = httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200, json=payload)))
    cat_path = DATA_V2_DIR / "gene_catalog.parquet"
    if not cat_path.exists():
        cat_path = tmp_path / "gene_catalog.parquet"
        pl.DataFrame({
            "species_taxid": [9606, 10090],
            "official_symbol": ["NMRK1", "Nmrk1"],
            "aliases": [["NRK1"], ["Nrk1"]],
        }).write_parquet(cat_path)
    g = PerturbationGrounder(gene_catalog_path=cat_path)
    cits = g.query_europepmc(client, "q", ceiling=date(2022, 1, 1), exclude_pmid="35050652")
    assert [c.pmid for c in cits] == ["2"]
    assert g.use_curated_pathway_modules is False
    assert g.normalize_symbol("Nrk1", 10090) == "Nmrk1"
    assert g.normalize_symbol("NRK1", 9606) == "NMRK1"
