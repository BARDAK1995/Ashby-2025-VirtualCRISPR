"""VirtualCRISPR v2: a benchmark and model suite for ranking genes in CRISPR screens."""

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = PACKAGE_DIR.parent
# Folder that holds the raw inputs (README, "Raw inputs and what cannot be rerun").
# The environment variable VCRISPR_ACL_DIR overrides the default; it is read once, at import.
_ACL_DIR_ENV = os.environ.get("VCRISPR_ACL_DIR")
ARCHIVE_ACL_DIR = (
    Path(_ACL_DIR_ENV).expanduser()
    if _ACL_DIR_ENV
    else WORKSPACE_ROOT / "Ashby-Competition-2025-Team-14" / "immune-llm-acl"
)
DATA_V2_DIR = PACKAGE_DIR / "data_v2"

__version__ = "2.0.0"
