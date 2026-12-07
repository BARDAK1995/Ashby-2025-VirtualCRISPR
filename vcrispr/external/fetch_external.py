"""Download external gene-level resources from their official public release locations.

Every file is recorded in ``data_external/manifest.json`` with URL, release name, release date,
size and sha256. Release dates of DepMap and STRING are required to be <= 2021-12-31 (enforced
here and by ``tests/test_external_features.py``). UniProt proteomes and the NCBI ortholog table
are current snapshots; they carry sequence / orthology information only (no screen outcomes),
which is recorded with ``date_constrained = False``.

Usage:
    python -m vcrispr.external.fetch_external [--only uniprot,depmap,string,orthologs]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from vcrispr.external import EXTERNAL_DIR, MANIFEST_PATH, RAW_DIR, RELEASE_DATE_CEILING

USER_AGENT = "vcrispr-benchmark/2.0 (academic research; public data download)"

UNIPROT_BASE = "https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/reference_proteomes/Eukaryota"
UNIPROT_RELNOTES = "https://ftp.uniprot.org/pub/databases/uniprot/current_release/relnotes.txt"
UNIPROT_PROTEOMES = {9606: "UP000005640", 10090: "UP000000589"}

# DepMap Public 21Q4 official figshare release (article 16924132, published 2021-11-03).
DEPMAP_FIGSHARE_ARTICLE = 16924132
DEPMAP_FILES = ("CRISPR_gene_effect.csv", "sample_info.csv", "README.txt")

# STRING v11.5 (released 2021-08-12); official static download host.
STRING_BASE = "https://stringdb-static.org/download"
STRING_VERSION = "v11.5"
STRING_RELEASE_DATE = "2021-08-12"
STRING_KINDS = ("protein.links.detailed", "protein.info", "protein.aliases")

NCBI_ORTHOLOGS_URL = "https://ftp.ncbi.nlm.nih.gov/gene/DATA/gene_orthologs.gz"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(path: Path = MANIFEST_PATH) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"created_utc": datetime.now(timezone.utc).isoformat(), "release_date_ceiling": RELEASE_DATE_CEILING, "files": {}}


def save_manifest(man: dict[str, Any], path: Path = MANIFEST_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    man["updated_utc"] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(man, indent=2), encoding="utf-8")


def _download(client: httpx.Client, url: str, dest: Path, expected_size: int | None = None) -> dict[str, Any]:
    """Stream ``url`` to ``dest`` (skips if an existing file has the expected size). Returns header info."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    head_info: dict[str, Any] = {}
    if dest.exists() and expected_size is not None and dest.stat().st_size == expected_size:
        print(f"  [skip] {dest.name} already present ({expected_size:,} B)")
        return head_info
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(3):
        try:
            t0 = time.time()
            with client.stream("GET", url) as resp:
                if resp.status_code in (401, 403):
                    raise PermissionError(f"Access denied ({resp.status_code}) for {url}; not retrying.")
                resp.raise_for_status()
                head_info = {"last_modified": resp.headers.get("last-modified"), "content_length": resp.headers.get("content-length")}
                with tmp.open("wb") as fh:
                    for chunk in resp.iter_bytes(1 << 20):
                        fh.write(chunk)
            tmp.replace(dest)
            print(f"  [ok] {dest.name} {dest.stat().st_size:,} B in {time.time() - t0:.0f}s")
            return head_info
        except PermissionError:
            raise
        except (httpx.HTTPError, OSError) as exc:  # transient network error
            print(f"  [retry {attempt + 1}] {url}: {exc}")
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"Failed to download {url}")


def _record(man: dict[str, Any], key: str, *, url: str, path: Path, source: str, release: str,
            release_date: str, date_constrained: bool, extra: dict[str, Any] | None = None) -> None:
    entry = {
        "source": source,
        "url": url,
        "path": str(path.relative_to(EXTERNAL_DIR)).replace("\\", "/"),
        "release": release,
        "release_date": release_date,
        "date_constrained": date_constrained,
        "size_bytes": path.stat().st_size,
        "sha256": _sha256(path),
        "downloaded_utc": datetime.now(timezone.utc).isoformat(),
    }
    if extra:
        entry.update(extra)
    if date_constrained and release_date > RELEASE_DATE_CEILING:
        raise ValueError(f"{key}: release date {release_date} exceeds ceiling {RELEASE_DATE_CEILING}")
    man["files"][key] = entry


def fetch_uniprot(client: httpx.Client, man: dict[str, Any]) -> None:
    print("[UniProt] reference proteomes")
    rel = client.get(UNIPROT_RELNOTES).text
    m = re.search(r"UniProt Release\s+(\S+)", rel)
    release = m.group(1) if m else "current_release"
    md = re.search(r"Release\s+\S+\s*\n?.*?(\d{1,2}-[A-Za-z]{3}-\d{4})", rel, flags=re.S)
    rdate = datetime.strptime(md.group(1), "%d-%b-%Y").date().isoformat() if md else "unknown"
    for taxid, up in UNIPROT_PROTEOMES.items():
        for suffix in ("fasta.gz", "idmapping.gz"):
            fname = f"{up}_{taxid}.{suffix}"
            url = f"{UNIPROT_BASE}/{up}/{fname}"
            dest = RAW_DIR / "uniprot" / fname
            hi = _download(client, url, dest)
            _record(man, f"uniprot/{fname}", url=url, path=dest, source="UniProt reference proteome",
                    release=f"UniProt {release}", release_date=rdate, date_constrained=False,
                    extra={"species_taxid": taxid, "proteome_id": up, "http": hi,
                           "note": "Sequence / ID cross-reference only; no screen outcomes."})


def fetch_depmap(client: httpx.Client, man: dict[str, Any]) -> None:
    print("[DepMap] 21Q4 public figshare release")
    meta = client.get(f"https://api.figshare.com/v2/articles/{DEPMAP_FIGSHARE_ARTICLE}").json()
    title = str(meta.get("title"))
    pub_date = str(meta.get("published_date", ""))[:10]
    if "21Q4" not in title:
        raise ValueError(f"Unexpected figshare article title: {title}")
    files = {f["name"]: f for f in meta.get("files", [])}
    for name in DEPMAP_FILES:
        f = files[name]
        dest = RAW_DIR / "depmap_21q4" / name
        hi = _download(client, f["download_url"], dest, expected_size=int(f["size"]))
        if dest.stat().st_size != int(f["size"]):
            raise ValueError(f"Size mismatch for {name}")
        _record(man, f"depmap_21q4/{name}", url=f["download_url"], path=dest, source="DepMap Public (figshare)",
                release=title, release_date=pub_date, date_constrained=True,
                extra={"figshare_article": DEPMAP_FIGSHARE_ARTICLE, "figshare_md5": f.get("supplied_md5") or f.get("computed_md5"), "http": hi})


def fetch_string(client: httpx.Client, man: dict[str, Any]) -> None:
    print("[STRING] v11.5")
    for taxid in (9606, 10090):
        for kind in STRING_KINDS:
            fname = f"{taxid}.{kind}.{STRING_VERSION}.txt.gz"
            url = f"{STRING_BASE}/{kind}.{STRING_VERSION}/{fname}"
            dest = RAW_DIR / "string_v11.5" / fname
            hi = _download(client, url, dest)
            lm = hi.get("last_modified")
            file_date = None
            if lm:
                file_date = datetime.strptime(lm, "%a, %d %b %Y %H:%M:%S %Z").date().isoformat()
                if file_date > RELEASE_DATE_CEILING:
                    raise ValueError(f"STRING file {fname} last-modified {file_date} exceeds ceiling")
            _record(man, f"string_v11.5/{fname}", url=url, path=dest, source="STRING",
                    release=f"STRING {STRING_VERSION}", release_date=STRING_RELEASE_DATE, date_constrained=True,
                    extra={"species_taxid": taxid, "file_last_modified": file_date, "http": hi})


def fetch_orthologs(client: httpx.Client, man: dict[str, Any]) -> None:
    print("[NCBI] gene_orthologs")
    dest = RAW_DIR / "ncbi" / "gene_orthologs.gz"
    hi = _download(client, NCBI_ORTHOLOGS_URL, dest)
    _record(man, "ncbi/gene_orthologs.gz", url=NCBI_ORTHOLOGS_URL, path=dest, source="NCBI Gene orthologs",
            release="NCBI Gene current", release_date=(hi.get("last_modified") or "unknown"), date_constrained=False,
            extra={"http": hi, "note": "Human-mouse ortholog map used only to transfer human DepMap summaries to mouse genes."})


FETCHERS = {"uniprot": fetch_uniprot, "depmap": fetch_depmap, "string": fetch_string, "orthologs": fetch_orthologs}


def main(only: list[str] | None = None) -> dict[str, Any]:
    EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)
    gi = EXTERNAL_DIR / ".gitignore"
    if not gi.exists():
        gi.write_text("*\n", encoding="utf-8")
    man = load_manifest()
    with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=httpx.Timeout(60.0, read=300.0), follow_redirects=True) as client:
        for name in only or list(FETCHERS):
            FETCHERS[name](client, man)
            save_manifest(man)
    return man


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma-separated subset of: " + ",".join(FETCHERS))
    a = ap.parse_args()
    main([s for s in a.only.split(",") if s] or None)
