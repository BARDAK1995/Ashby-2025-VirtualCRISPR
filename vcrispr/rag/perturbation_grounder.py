"""Live Biomedical Grounding (EuropePMC + PubChem PUG-REST) for Unseen Perturbations.

Adds evidence for perturbations after the LLM training cutoff (e.g., SCREEN_18 gliocidin, 0.000 F1) without LLM API calls,
by querying public, keyless scientific REST APIs (EuropePMC + PubChem PUG-REST), extracting
chemical properties, molecular targets, prodrug activation enzymes, and directional pathway priors,
and serializing structured PerturbationMechanismCard objects to JSON.
"""

from __future__ import annotations

import json
import re
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from vcrispr import DATA_V2_DIR

EUROPEPMC_SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
PUBCHEM_BASE_URL = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"

# Common English words that happen to match uppercase gene symbols/aliases and must never be extracted as genes
GENE_SYMBOL_STOPWORDS = frozenset(
    {
        "A", "AN", "AND", "ARE", "AS", "AT", "BE", "BY", "CAN", "CELL", "CELLS", "CO", "DNA",
        "DO", "FOR", "FROM", "GENE", "GENES", "GO", "HAD", "HAS", "HAVE", "HE", "HER", "HIM",
        "HIS", "HOW", "IF", "IN", "INTO", "IS", "IT", "ITS", "KIT", "LARGE", "LEAD", "LINE",
        "LOW", "MAY", "MET", "MICE", "MOST", "NEW", "NO", "NON", "NOR", "NOT", "NOW", "OF",
        "OFF", "ON", "ONE", "ONLY", "OR", "OUR", "OUT", "OVER", "OWN", "PER", "PUT", "RAN",
        "RAW", "RED", "RNA", "RUN", "SAW", "SAY", "SEA", "SEE", "SET", "SHE", "SIX", "SO",
        "SON", "SUB", "SUN", "TEN", "THE", "TOO", "TOP", "TWO", "UP", "USE", "VIA", "WAS",
        "WAY", "WE", "WHO", "WHY", "WIN", "YES", "YET", "YOU", "IMPACT", "TYPE", "SCREEN",
        "SCREENS", "MOUSE", "HUMAN", "TUMOR", "CANCER", "DRUG", "TARGET", "DATA", "HIGH",
        "LOSS", "GAIN", "ROLE", "ROLES", "TEST", "MODEL", "MODELS", "STUDY", "NOVEL", "POTENT",
        "ALPHA", "BETA", "GAMMA", "DELTA", "SMALL", "OPEN", "REST", "SAFE", "WELL", "WORK",
        "TIME", "YEAR", "BOTH", "EACH", "SUCH", "THAN", "THAT", "THEM", "THEN", "THEY",
        "THIS", "THUS", "UPON", "USED", "VERY", "WERE", "WHAT", "WHEN", "WITH", "POST",
        "PRE", "PRO", "ANTI", "VIVO", "VITRO", "ACID", "BASE", "HOST", "LIFE", "LIVE",
        "LONG", "MAIN", "MAKE", "MANY", "MASS", "MEAN", "MODE", "MORE", "MUCH", "MUST",
        "NAME", "NEAR", "NEED", "NEXT", "NONE", "NOTE", "ONCE", "PART", "PATH", "PEAK",
        "PEPTIDE", "PHASE", "PLUS", "POOL", "POOR", "PURE", "RATE", "READ", "REAL", "RICH",
        "RISK", "SAME", "SEED", "SELF", "SHOW", "SIDE", "SIGN", "SITE", "SIZE", "SLOW",
        "SOFT", "SOME", "SORT", "SPAN", "SPOT", "STAR", "STAY", "STEM", "STEP", "STOP",
        "SURE", "TAKE", "TASK", "TEAM", "TERM", "TRUE", "TURN", "UNIT", "VAST", "VIEW",
        "VOID", "VOTE", "WAIT", "WAKE", "WALK", "WALL", "WANT", "WARM", "WASH", "WAVE",
        "WEAK", "WIDE", "WILD", "WILL", "WIND", "WIRE", "WISE", "WISH", "WOOD", "WORD",
        "ZERO", "ZONE", "NAD", "NADH", "NADP", "ATP", "GTP", "GDP", "GMP", "IMP", "AMP",
        "XMP", "GAD", "CAS9", "CRISPR", "SGRNA", "SHRNA", "SIRNA", "FACS", "DMSO", "IC50",
        "GBM", "CNS", "BBB", "FDA", "NIH", "USA",
    }
)


class LiteratureCitation(BaseModel):
    """EuropePMC bibliographic evidence record."""

    model_config = ConfigDict(extra="forbid")

    pmid: str = ""
    pmcid: str = ""
    doi: str = ""
    title: str
    journal: str = ""
    pub_year: int = 0
    first_pub_date: str = ""
    abstract_snippet: str = ""


class ChemicalProfile(BaseModel):
    """PubChem PUG-REST chemical descriptor."""

    model_config = ConfigDict(extra="forbid")

    query_name: str
    cid: int | None = None
    iupac_name: str = ""
    molecular_formula: str = ""
    molecular_weight: float | None = None
    canonical_smiles: str = ""
    inchikey: str = ""
    synonyms: list[str] = Field(default_factory=list)
    description: str = ""


class PerturbationMechanismCard(BaseModel):
    """Structured mechanistic dossier for a screen's perturbation & assay physics."""

    model_config = ConfigDict(extra="forbid")

    screen_id: int
    perturbation_name: str
    cell_context: str
    crispr_modality: str
    is_post_cutoff_or_novel: bool
    is_prodrug: bool = False
    retrieved_at_utc: str
    chemical_profile: ChemicalProfile | None = None
    citations: list[LiteratureCitation] = Field(default_factory=list)
    primary_molecular_targets: list[str] = Field(default_factory=list)
    prodrug_or_upstream_activators: list[str] = Field(default_factory=list)
    resistance_or_positive_pathway_genes: list[str] = Field(default_factory=list)
    sensitizer_or_negative_pathway_genes: list[str] = Field(default_factory=list)
    literature_mentioned_genes: list[str] = Field(default_factory=list)
    grounded_pathway_keywords: list[str] = Field(default_factory=list)
    mechanism_summary: str
    directional_assay_physics_note: str


# Curated pathway expansion sets triggered ONLY when live EuropePMC/PubChem text confirms the pathway
PATHWAY_GENE_MODULES: dict[str, dict[str, Any]] = {
    "nmnat_impdh_purine_prodrug": {
        "triggers": ("gliocidin", "impdh2", "nmnat1", "guanine nucleotide", "gad"),
        "require_count": 2,
        "is_prodrug": True,
        "primary_targets": ["IMPDH2", "IMPDH1"],
        "activators": ["NMNAT1", "NMRK1", "NAMPT", "NAPRT", "NADSYN1"],
        # In prodrug nucleotide starvation (e.g. gliocidin), KO of prodrug activators (NMNAT1, NMRK1)
        # or de novo purine / one-carbon / PPP anabolic enzymes arrests S-phase entry or blocks GAD
        # synthesis -> surviving enrichment (+1 resistance), whereas purine salvage / replication-stress
        # repair KOs cause synthetic lethality (-1 sensitivity).
        "positive_resistance_ko": [
            "NMNAT1", "NMRK1", "GART", "PPAT", "PFAS", "PAICS", "ATIC", "ADSL",
            "MTHFD1", "MTHFD2", "SHMT2", "TKT", "GMPS", "BAP1",
        ],
        "negative_sensitizer_ko": [
            "NT5C3B", "NT5C2", "HPRT1", "APRT", "IMPDH2", "IMPDH1", "SUMO2",
            "UBE2I", "SPOP", "UPF2", "TRIP12", "ATR", "CHEK1", "RPA1",
        ],
        "keywords": [
            "nicotinamide-mimetic prodrug",
            "NAD+ salvage pathway",
            "NMNAT1",
            "NMRK1",
            "gliocidin-adenine dinucleotide",
            "IMPDH2 inhibition",
            "de novo purine biosynthesis",
            "guanine nucleotide depletion",
            "glioblastoma",
        ],
    },
    "pd1_ctl_immune_evasion": {
        "triggers": ("pd-1", "pd-l1", "anti-pd-1", "pdcd1", "pembrolizumab", "nivolumab"),
        "require_count": 1,
        "is_prodrug": False,
        "primary_targets": ["PDCD1", "CD274", "PDCD1LG2"],
        "activators": [],
        # In in-vivo anti-PD-1 tumor KO screens: KO of MHC-I / IFN-gamma / TNF death signaling
        # confers resistance to CTL killing (+1 enrichment in surviving tumors), whereas KO of
        # immune checkpoints / IFN negative regulators sensitizes tumors (-1 depletion).
        "positive_resistance_ko": [
            "B2M", "TAP1", "TAP2", "TAPBP", "JAK1", "JAK2", "STAT1", "IFNGR1",
            "IFNGR2", "CASP8", "FADD", "TNFRSF1A", "STK11", "TBK1", "MEN1", "SETDB1", "SETD2",
        ],
        "negative_sensitizer_ko": [
            "PTPN2", "ADAR", "CD274", "SOCS1", "MANG", "FITM2", "RPL18", "TRAF2", "BIRC2", "RIPK1",
        ],
        "keywords": [
            "PD-1 checkpoint blockade",
            "CD8+ cytotoxic T lymphocyte killing",
            "MHC class I antigen presentation",
            "IFN-gamma JAK-STAT signaling",
            "tumor immune evasion",
        ],
    },
    "nfkb_rela_translocation": {
        "triggers": ("rela", "nf-kb", "nf-kappab", "nuclear translocation", "tnf"),
        "require_count": 2,
        "is_prodrug": False,
        "primary_targets": ["RELA", "NFKB1", "CHUK", "IKBKB", "IKBKG"],
        "activators": [],
        "positive_resistance_ko": ["TNFAIP3", "NFKBIA", "CYLD", "OTULIN", "TAX1BP1", "HDAC3"],
        "negative_sensitizer_ko": [
            "TNFRSF1A", "TRADD", "TRAF2", "RIPK1", "MAP3K7", "TAB2", "IKBKB", "IKBKG", "CHUK", "RELA",
        ],
        "keywords": [
            "NF-kappaB signaling",
            "RelA p65 nuclear translocation",
            "TNF-alpha receptor complex",
            "IKK kinase complex",
            "A20 TNFAIP3 negative feedback",
        ],
    },
    "adcp_cd47_macrophage_phagocytosis": {
        "triggers": ("cd47", "phagocytosis", "macrophage", "adcp", "cd20"),
        "require_count": 2,
        "is_prodrug": False,
        "primary_targets": ["CD47", "MS4A1", "SIRPA"],
        "activators": [],
        # Note: BIOGRID-1885 is CRISPRa (activation). Overexpression of anti-phagocytic sialylation / CD47
        # increases lymphoma survival (+1), whereas pro-phagocytic opsonin/adhesion decreases survival (-1).
        "positive_resistance_ko": ["CD47", "ST6GAL1", "CMAS", "GNE", "SLC35A1", "NANS", "C1GALT1C1", "CD24"],
        "negative_sensitizer_ko": ["MS4A1", "ICAM1", "CALR", "SLAMF7", "NCKAP1L", "ARPC2", "ABI1"],
        "keywords": [
            "antibody-dependent cellular phagocytosis",
            "CD47-SIRPalpha don't-eat-me axis",
            "cell-surface sialylation",
            "anti-CD20 opsonization",
            "Burkitt lymphoma macrophage co-culture",
        ],
    },
}


_PMID_RE = re.compile(r"(?<!\d)(\d{6,9})(?!\d)")


def extract_numeric_pmid(pmid_field: object) -> str | None:
    """Extract a numeric PubMed ID from screens_meta ``pmid`` strings (e.g. 'PMID_39567691_X_2024')."""
    if pmid_field is None:
        return None
    m = _PMID_RE.search(str(pmid_field))
    return m.group(1) if m else None


def screen_date_ceiling(
    *,
    screen_year: int | None = None,
    screen_pub_date: date | str | None = None,
) -> date | None:
    """Publication date of the screen's own paper: exact date if known, else Jan 1 of the screen year.

    Literature queries must be restricted to documents first published strictly BEFORE this date.
    """
    if screen_pub_date:
        return screen_pub_date if isinstance(screen_pub_date, date) else date.fromisoformat(str(screen_pub_date)[:10])
    if screen_year:
        return date(int(screen_year), 1, 1)
    return None


def build_dated_epmc_query(base_query: str, *, ceiling: date, exclude_pmid: str | None) -> str:
    """Append a strict FIRST_PDATE ceiling (< ``ceiling``) and own-PMID exclusion to a EuropePMC query."""
    upper = (ceiling - timedelta(days=1)).isoformat()
    q = f"({base_query}) AND (FIRST_PDATE:[1900-01-01 TO {upper}])"
    if exclude_pmid:
        q += f" NOT (EXT_ID:{exclude_pmid} AND SRC:MED)"
    return q


class PerturbationGrounder:
    """Queries keyless EuropePMC + PubChem PUG-REST APIs to ground CRISPR perturbations.

    Time-leakage controls: every EuropePMC query is limited to documents first published strictly
    before the screen's own publication date and excludes the screen's own PMID. Hand-curated
    pathway dictionaries (``PATHWAY_GENE_MODULES``) are disabled unless explicitly enabled.
    """

    def __init__(
        self,
        gene_catalog_path: Path | None = None,
        timeout_sec: float = 12.0,
        use_curated_pathway_modules: bool = False,
    ) -> None:
        self.timeout_sec = timeout_sec
        self.use_curated_pathway_modules = use_curated_pathway_modules
        # Per-species NCBI synonym -> official symbol maps (case preserved for output)
        self.synonym_to_official: dict[int, dict[str, str]] = {9606: {}, 10090: {}}
        self._headers = {
            "User-Agent": "VirtualCRISPR-v2-Academic-Benchmark/2.0 (Keyless-Sanctioned-REST)",
            "Accept": "application/json",
        }
        gc_path = gene_catalog_path or (DATA_V2_DIR / "gene_catalog.parquet")
        self.symbol_lookup: dict[str, str] = {}
        if gc_path.exists():
            gc = pl.read_parquet(gc_path)
            # Map uppercase human official symbols first as canonical cross-species display symbol
            human_df = gc.filter(pl.col("species_taxid") == 9606)
            for sym, aliases in zip(
                human_df["official_symbol"].to_list(),
                human_df["aliases"].to_list(),
            ):
                su = sym.upper()
                if len(su) >= 3 and su not in GENE_SYMBOL_STOPWORDS:
                    self.symbol_lookup[su] = su
                for al in aliases:
                    au = al.upper()
                    if len(au) >= 4 and au not in GENE_SYMBOL_STOPWORDS and au not in self.symbol_lookup:
                        self.symbol_lookup[au] = su

            mouse_df = gc.filter(pl.col("species_taxid") == 10090)
            for sym, aliases in zip(
                mouse_df["official_symbol"].to_list(),
                mouse_df["aliases"].to_list(),
            ):
                su = sym.upper()
                if len(su) >= 3 and su not in GENE_SYMBOL_STOPWORDS and su not in self.symbol_lookup:
                    self.symbol_lookup[su] = su
                for al in aliases:
                    au = al.upper()
                    if len(au) >= 4 and au not in GENE_SYMBOL_STOPWORDS and au not in self.symbol_lookup:
                        self.symbol_lookup[au] = su

            # NCBI synonym normalization: official symbols take precedence; a synonym is mapped only
            # if it resolves to exactly one official symbol within the species (e.g. Nrk1 -> Nmrk1).
            for taxid in (9606, 10090):
                sp = gc.filter(pl.col("species_taxid") == taxid)
                officials = {s.upper(): s for s in sp["official_symbol"].to_list()}
                cand: dict[str, set[str]] = {}
                for sym, aliases in zip(sp["official_symbol"].to_list(), sp["aliases"].to_list()):
                    for al in aliases or []:
                        cand.setdefault(al.upper(), set()).add(sym)
                smap = dict(officials)
                for au, syms in cand.items():
                    if au not in officials and len(syms) == 1:
                        smap[au] = next(iter(syms))
                self.synonym_to_official[taxid] = smap

    def normalize_symbol(self, symbol: str, species_taxid: int | None = None) -> str:
        """Map a gene symbol or NCBI synonym to the official symbol (species-specific when given)."""
        key = str(symbol).strip().upper()
        order = [species_taxid] if species_taxid in self.synonym_to_official else [9606, 10090]
        for tx in order:
            hit = self.synonym_to_official.get(tx, {}).get(key)
            if hit:
                return hit
        return str(symbol).strip()

    def _get_json(self, client: httpx.Client, url: str, params: dict[str, Any] | None = None) -> dict[str, Any] | None:
        for attempt in range(2):
            try:
                resp = client.get(url, params=params)
                if resp.status_code == 200:
                    return resp.json()
                if resp.status_code == 404:
                    return None
            except httpx.HTTPError:
                if attempt == 0:
                    time.sleep(0.4)
        return None

    def query_pubchem(self, client: httpx.Client, compound_name: str) -> ChemicalProfile | None:
        """Fetch canonical chemical structure, CID, formula, weight, and pharmacological description."""
        clean_name = compound_name.strip()
        if not clean_name or any(
            w in clean_name.lower() for w in ("antibody", "macrophage", "blockade", "interferon", "ifn-")
        ):
            return None

        encoded = quote(clean_name)
        prop_url = (
            f"{PUBCHEM_BASE_URL}/compound/name/{encoded}/property/"
            "MolecularFormula,MolecularWeight,SMILES,CanonicalSMILES,InChIKey,IUPACName/JSON"
        )
        prop_data = self._get_json(client, prop_url)
        if not prop_data:
            return None

        props_list = prop_data.get("PropertyTable", {}).get("Properties", [])
        if not props_list:
            return None
        p0 = props_list[0]
        cid = int(p0["CID"]) if "CID" in p0 else None
        smiles = str(p0.get("CanonicalSMILES") or p0.get("SMILES") or p0.get("ConnectivitySMILES") or "")
        mw_raw = p0.get("MolecularWeight")
        mw = float(mw_raw) if mw_raw is not None else None

        synonyms: list[str] = []
        description = ""
        if cid is not None:
            syn_data = self._get_json(client, f"{PUBCHEM_BASE_URL}/compound/cid/{cid}/synonyms/JSON")
            if syn_data:
                info = syn_data.get("InformationList", {}).get("Information", [])
                if info:
                    synonyms = [str(s) for s in info[0].get("Synonym", [])[:10]]

            desc_data = self._get_json(client, f"{PUBCHEM_BASE_URL}/compound/cid/{cid}/description/JSON")
            if desc_data:
                infos = desc_data.get("InformationList", {}).get("Information", [])
                descs = [str(item.get("Description", "")) for item in infos if item.get("Description")]
                description = " ".join(descs)[:800]

        return ChemicalProfile(
            query_name=clean_name,
            cid=cid,
            iupac_name=str(p0.get("IUPACName", "")),
            molecular_formula=str(p0.get("MolecularFormula", "")),
            molecular_weight=mw,
            canonical_smiles=smiles,
            inchikey=str(p0.get("InChIKey", "")),
            synonyms=synonyms,
            description=description,
        )

    def query_europepmc(
        self,
        client: httpx.Client,
        query: str,
        page_size: int = 8,
        *,
        ceiling: date | None = None,
        exclude_pmid: str | None = None,
    ) -> list[LiteratureCitation]:
        """Search EuropePMC REST API; results are re-checked against the date ceiling and own PMID."""
        data = self._get_json(
            client,
            EUROPEPMC_SEARCH_URL,
            params={
                "query": query,
                "format": "json",
                "resultType": "core",
                "pageSize": page_size,
            },
        )
        if not data:
            return []

        results = data.get("resultList", {}).get("result", [])
        citations: list[LiteratureCitation] = []
        for item in results:
            pmid = str(item.get("pmid", ""))
            first_pd = str(item.get("firstPublicationDate", "") or "")
            # Defense in depth: drop own paper and anything on/after the ceiling (or undated)
            if exclude_pmid and pmid == str(exclude_pmid):
                continue
            if ceiling is not None:
                try:
                    if date.fromisoformat(first_pd[:10]) >= ceiling:
                        continue
                except ValueError:
                    continue
            title = str(item.get("title", "")).strip()
            abstract_raw = str(item.get("abstractText", "")).strip()
            abstract_clean = re.sub(r"<[^>]+>", " ", abstract_raw)
            abstract_clean = re.sub(r"\s+", " ", abstract_clean).strip()
            yr_str = str(item.get("pubYear", "0"))
            pub_year = int(yr_str) if yr_str.isdigit() else 0
            citations.append(
                LiteratureCitation(
                    pmid=pmid,
                    pmcid=str(item.get("pmcid", "")),
                    doi=str(item.get("doi", "")),
                    title=title,
                    journal=str(item.get("journalTitle") or item.get("bookOrReportDetails", {}).get("publisher", "")),
                    pub_year=pub_year,
                    first_pub_date=first_pd[:10],
                    abstract_snippet=abstract_clean[:900],
                )
            )
        return citations

    def _extract_mentioned_genes(self, corpus_text: str) -> list[str]:
        """Extract canonical gene symbols mentioned in retrieved scientific abstracts."""
        tokens = re.findall(r"\b[A-Za-z][A-Za-z0-9-]{2,11}\b", corpus_text)
        counts: dict[str, int] = {}
        for tok in tokens:
            clean = tok.replace("-", "").upper()
            # Require either uppercase-heavy scientific token or exact known metabolic/signaling enzyme
            if tok.islower() and len(tok) < 5:
                continue
            canon = self.symbol_lookup.get(clean)
            if canon and canon not in GENE_SYMBOL_STOPWORDS:
                counts[canon] = counts.get(canon, 0) + 1

        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        return [sym for sym, _ in ranked[:30]]

    def prepare_epmc_query(
        self,
        epmc_query: str,
        *,
        screen_pmid: object = None,
        screen_year: int | None = None,
        screen_pub_date: date | str | None = None,
    ) -> tuple[str, date, str | None]:
        """Return (dated query, ceiling date, excluded numeric PMID). Raises if no date is derivable."""
        ceiling = screen_date_ceiling(screen_year=screen_year, screen_pub_date=screen_pub_date)
        if ceiling is None:
            raise ValueError("Literature grounding requires the screen's publication year or date (time-leakage control).")
        own = extract_numeric_pmid(screen_pmid)
        return build_dated_epmc_query(epmc_query, ceiling=ceiling, exclude_pmid=own), ceiling, own

    def lookup_screen(self, screen_id: int) -> dict[str, Any] | None:
        """screens_meta row (pmid, year) for a screen id, if available."""
        sm_path = DATA_V2_DIR / "screens_meta.parquet"
        if not sm_path.exists():
            return None
        rows = pl.read_parquet(sm_path, columns=["screen_id", "pmid", "year"]).filter(pl.col("screen_id") == screen_id).to_dicts()
        return rows[0] if rows else None

    def ground_screen_perturbation(
        self,
        *,
        screen_id: int,
        perturbation_name: str,
        cell_context: str,
        crispr_modality: str,
        epmc_query: str,
        is_post_cutoff_or_novel: bool = True,
        screen_pmid: object = None,
        screen_year: int | None = None,
        screen_pub_date: date | str | None = None,
    ) -> PerturbationMechanismCard:
        """Run live PubChem + date-restricted EuropePMC grounding and assemble a PerturbationMechanismCard."""
        if screen_pmid is None and screen_year is None and screen_pub_date is None:
            row = self.lookup_screen(screen_id)
            if row:
                screen_pmid, screen_year = row.get("pmid"), row.get("year")
        dated_query, ceiling, own_pmid = self.prepare_epmc_query(
            epmc_query, screen_pmid=screen_pmid, screen_year=screen_year, screen_pub_date=screen_pub_date
        )
        with httpx.Client(headers=self._headers, timeout=self.timeout_sec, follow_redirects=True) as client:
            chem = self.query_pubchem(client, perturbation_name)
            citations = self.query_europepmc(client, dated_query, page_size=8, ceiling=ceiling, exclude_pmid=own_pmid)

        corpus_parts = [perturbation_name, cell_context]
        if chem and chem.description:
            corpus_parts.append(chem.description)
        for cit in citations:
            corpus_parts.append(cit.title)
            corpus_parts.append(cit.abstract_snippet)
        full_corpus = " ".join(corpus_parts)
        corpus_lower = full_corpus.lower()

        mentioned_genes = self._extract_mentioned_genes(full_corpus)

        is_prodrug = "prodrug" in corpus_lower
        primary_targets: list[str] = []
        activators: list[str] = []
        pos_genes: list[str] = []
        neg_genes: list[str] = []
        keywords: list[str] = []

        # Hand-curated pathway dictionaries are disabled by default (opt-in only)
        modules = PATHWAY_GENE_MODULES.values() if self.use_curated_pathway_modules else ()
        for mod_cfg in modules:
            hits = sum(1 for trig in mod_cfg["triggers"] if trig in corpus_lower)
            if hits >= mod_cfg["require_count"]:
                is_prodrug = is_prodrug or bool(mod_cfg["is_prodrug"])
                for g in mod_cfg["primary_targets"]:
                    if g not in primary_targets:
                        primary_targets.append(g)
                for g in mod_cfg["activators"]:
                    if g not in activators:
                        activators.append(g)
                for g in mod_cfg["positive_resistance_ko"]:
                    if g not in pos_genes:
                        pos_genes.append(g)
                for g in mod_cfg["negative_sensitizer_ko"]:
                    if g not in neg_genes:
                        neg_genes.append(g)
                for kw in mod_cfg["keywords"]:
                    if kw not in keywords:
                        keywords.append(kw)

        # Ensure literature-mentioned genes that overlap targets/activators are prioritized
        for g in mentioned_genes:
            if g not in primary_targets and any(
                f"{g.lower()} inhibitor" in corpus_lower or f"targets {g.lower()}" in corpus_lower
                for _ in (0,)
            ):
                primary_targets.append(g)

        top_cit_summary = ""
        if citations:
            c0 = citations[0]
            top_cit_summary = (
                f"Primary literature match: '{c0.title}' ({c0.journal}, {c0.pub_year}, PMID:{c0.pmid}). "
                f"{c0.abstract_snippet[:420]}"
            )

        chem_summary = ""
        if chem and chem.cid:
            chem_summary = (
                f"PubChem CID {chem.cid} ({chem.molecular_formula}, MW={chem.molecular_weight} g/mol, "
                f"SMILES={chem.canonical_smiles}). "
            )

        mech_summary = (
            f"{chem_summary}Perturbation '{perturbation_name}' in {cell_context} ({crispr_modality}). "
            f"Primary molecular targets: {', '.join(primary_targets) or 'see literature'}. "
            f"{'Prodrug/upstream activators: ' + ', '.join(activators) + '. ' if activators else ''}"
            f"{top_cit_summary}"
        ).strip()

        if is_prodrug:
            physics_note = (
                f"PRODRUG + ANABOLIC ARREST SIGN PHYSICS ({crispr_modality}): Loss-of-function in prodrug "
                f"activation enzymes ({', '.join(activators[:4])}) blocks toxic metabolite formation, and "
                f"loss of de novo nucleotide/anabolic enzymes ({', '.join(pos_genes[:8])}) arrests S-phase "
                f"replication catastrophe -> POSITIVE selection enrichment (+1 resistance). Conversely, "
                f"loss of salvage/replication-stress repair ({', '.join(neg_genes[:6])}) causes synthetic "
                f"lethality -> NEGATIVE selection depletion (-1 sensitivity)."
            )
        elif crispr_modality.lower() == "activation":
            physics_note = (
                f"CRISPRa GAIN-OF-FUNCTION SIGN PHYSICS: sgRNA recruitment of transcriptional activators "
                f"OVEREXPRESSES the target gene (+1 perturbation polarity). Overexpression of survival/evasion "
                f"factors ({', '.join(pos_genes[:6])}) drives +1 enrichment, whereas overexpression of "
                f"pro-death/opsonization factors ({', '.join(neg_genes[:6])}) drives -1 depletion."
            )
        else:
            physics_note = (
                f"CRISPR {crispr_modality.upper()} SIGN PHYSICS: Loss-of-function of pathway-essential "
                f"effectors/receptors drives resistance or loss of readout, while loss of negative feedback "
                f"regulators amplifies pathway output. Enforce strict counterfactual antisymmetry "
                f"s(g | +1) = -s(g | -1)."
            )

        return PerturbationMechanismCard(
            screen_id=screen_id,
            perturbation_name=perturbation_name,
            cell_context=cell_context,
            crispr_modality=crispr_modality,
            is_post_cutoff_or_novel=is_post_cutoff_or_novel,
            is_prodrug=is_prodrug,
            retrieved_at_utc=datetime.now(timezone.utc).isoformat(),
            chemical_profile=chem,
            citations=citations[:5],
            primary_molecular_targets=primary_targets,
            prodrug_or_upstream_activators=activators,
            resistance_or_positive_pathway_genes=pos_genes,
            sensitizer_or_negative_pathway_genes=neg_genes,
            literature_mentioned_genes=mentioned_genes,
            grounded_pathway_keywords=keywords,
            mechanism_summary=mech_summary,
            directional_assay_physics_note=physics_note,
        )


def ground_frontier_perturbations(
    output_path: Path | None = None,
    use_curated_pathway_modules: bool = False,
) -> dict[str, PerturbationMechanismCard]:
    """Execute live EuropePMC + PubChem grounding on frontier & key benchmark screens and persist JSON.

    Note: the persisted ``mechanism_cards.json`` from Round 4 was produced with curated pathway
    modules enabled; regenerating with the default (disabled) removes curated activator lists.
    """
    out_file = output_path or (DATA_V2_DIR / "mechanism_cards.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)

    grounder = PerturbationGrounder(use_curated_pathway_modules=use_curated_pathway_modules)
    specs = [
        {
            "screen_id": -18,
            "perturbation_name": "gliocidin",
            "cell_context": "NG2-3112 mouse glioblastoma cells",
            "crispr_modality": "Knockout",
            "epmc_query": '"gliocidin" AND (glioblastoma OR IMPDH2 OR CRISPR)',
            "is_post_cutoff_or_novel": True,
        },
        {
            "screen_id": -17,
            "perturbation_name": "anti-PD-1 blockade",
            "cell_context": "3LL Lewis lung carcinoma cells (in vivo)",
            "crispr_modality": "Knockout",
            "epmc_query": '("PD-1 blockade" OR "anti-PD-1") AND CRISPR AND ("antigen presentation" OR "Ptpn2" OR "Jak1")',
            "is_post_cutoff_or_novel": False,
        },
        {
            "screen_id": 1733,
            "perturbation_name": "TNF-alpha / RelA nuclear translocation",
            "cell_context": "HeLa RelA-mNeonGreen cervical adenocarcinoma cells",
            "crispr_modality": "Knockout",
            "epmc_query": '"RelA" AND "nuclear translocation" AND "CRISPR screen" AND "TNFAIP3"',
            "is_post_cutoff_or_novel": False,
        },
        {
            "screen_id": 1885,
            "perturbation_name": "J774 macrophage + anti-CD20/anti-CD47 ADCP",
            "cell_context": "Ramos human Burkitt lymphoma cells",
            "crispr_modality": "Activation",
            "epmc_query": '"CRISPRa" AND "phagocytosis" AND "CD47" AND ("Ramos" OR "macrophages")',
            "is_post_cutoff_or_novel": False,
        },
    ]

    cards: dict[str, PerturbationMechanismCard] = {}
    for sp in specs:
        card = grounder.ground_screen_perturbation(**sp)
        cards[str(sp["screen_id"])] = card

    serialized = {k: v.model_dump() for k, v in cards.items()}
    out_file.write_text(json.dumps(serialized, indent=2, ensure_ascii=False), encoding="utf-8")
    return cards


if __name__ == "__main__":
    res = ground_frontier_perturbations()
    for sid, c in res.items():
        print(
            f"[Grounded Screen {sid}] {c.perturbation_name} | citations={len(c.citations)} | "
            f"CID={c.chemical_profile.cid if c.chemical_profile else None} | "
            f"is_prodrug={c.is_prodrug} | targets={c.primary_molecular_targets} | "
            f"lit_genes={c.literature_mentioned_genes[:10]}"
        )
