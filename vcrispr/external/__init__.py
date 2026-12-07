"""External gene-level feature sources (UniProt/ESM-2, DepMap 21Q4, STRING v11.5).

All downloads land in ``vcrispr/data_external/`` (git-ignored) with a checksum manifest.
Time-leakage rules: DepMap and STRING releases must be dated on or before 2021-12-31;
DepMap summaries exclude every cell line used by held-out (cal_2022 / test_ood) screens;
STRING features use only the experimental and curated-database channels.
"""

from __future__ import annotations

from pathlib import Path

EXTERNAL_DIR = Path(__file__).resolve().parent.parent / "data_external"
RAW_DIR = EXTERNAL_DIR / "raw"
MANIFEST_PATH = EXTERNAL_DIR / "manifest.json"
RELEASE_DATE_CEILING = "2021-12-31"

__all__ = ["EXTERNAL_DIR", "RAW_DIR", "MANIFEST_PATH", "RELEASE_DATE_CEILING"]
