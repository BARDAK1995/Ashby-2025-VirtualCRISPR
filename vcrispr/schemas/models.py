"""Canonical PyArrow schemas and Pydantic v2 validation contracts for VirtualCRISPR v2."""

from __future__ import annotations

from typing import Literal

import polars as pl
import pyarrow as pa
from pydantic import BaseModel, ConfigDict, Field, field_validator

# ---------------------------------------------------------------------------
# Canonical PyArrow Schemas
# ---------------------------------------------------------------------------

GENE_CATALOG_SCHEMA = pa.schema(
    [
        pa.field("gene_idx", pa.uint16(), nullable=False),
        pa.field("entrez_id", pa.int32(), nullable=False),
        pa.field("species_taxid", pa.int32(), nullable=False),
        pa.field("organism_official", pa.string(), nullable=False),
        pa.field("official_symbol", pa.string(), nullable=False),
        pa.field("aliases", pa.list_(pa.string()), nullable=False),
        pa.field("pre2022_screen_count", pa.int32(), nullable=False),
        pa.field("pre2022_hit_count", pa.int32(), nullable=False),
        pa.field("fame_score", pa.float32(), nullable=False),
        pa.field("fame_quartile", pa.uint8(), nullable=False),
    ]
)

SCREENS_META_SCHEMA = pa.schema(
    [
        pa.field("screen_id", pa.int32(), nullable=False),
        pa.field("pmid", pa.string(), nullable=False),
        pa.field("year", pa.int16(), nullable=False),
        pa.field("species_taxid", pa.int32(), nullable=False),
        pa.field("organism_official", pa.string(), nullable=False),
        pa.field("cell_line", pa.string(), nullable=False),
        pa.field("cell_type", pa.string(), nullable=False),
        pa.field("crispr_modality", pa.string(), nullable=False),
        pa.field("enzyme", pa.string(), nullable=False),
        pa.field("screen_type", pa.string(), nullable=False),
        pa.field("phenotype", pa.string(), nullable=False),
        pa.field("notes", pa.string(), nullable=False),
        pa.field("phenotype_notes", pa.string(), nullable=False),
        pa.field("condition_name", pa.string(), nullable=False),
        pa.field("condition_dosage", pa.string(), nullable=False),
        pa.field("duration", pa.string(), nullable=False),
        pa.field("significance_criteria", pa.string(), nullable=False),
        pa.field("has_or_criteria", pa.bool_(), nullable=False),
        pa.field("full_size_available", pa.bool_(), nullable=False),
        pa.field("scores_size", pa.int32(), nullable=False),
        pa.field("score1_type", pa.string(), nullable=False),
        pa.field("score2_type", pa.string(), nullable=False),
        pa.field("score3_type", pa.string(), nullable=False),
        pa.field("score4_type", pa.string(), nullable=False),
        pa.field("score5_type", pa.string(), nullable=False),
        pa.field("split", pa.string(), nullable=False),
        pa.field("primary_regime", pa.string(), nullable=False),
        pa.field("eval_regimes", pa.list_(pa.string()), nullable=False),
        pa.field("eval_directions", pa.list_(pa.int8()), nullable=False),
        pa.field("is_bidirectional", pa.bool_(), nullable=False),
    ]
)

GROUND_TRUTH_SCHEMA = pa.schema(
    [
        pa.field("screen_id", pa.int32(), nullable=False),
        pa.field("direction", pa.int8(), nullable=False),
        pa.field("entrez_id", pa.int32(), nullable=False),
        pa.field("regime", pa.string(), nullable=False),
        pa.field("regimes", pa.list_(pa.string()), nullable=False),
        pa.field("is_hit", pa.uint8(), nullable=False),
        pa.field("z_signed", pa.float32(), nullable=False),
        pa.field("target_z", pa.float32(), nullable=False),
        pa.field("abs_effect", pa.float32(), nullable=False),
        pa.field("fame_quartile", pa.uint8(), nullable=False),
        pa.field("in_simple_v2", pa.bool_(), nullable=False),
        pa.field("in_difficult_task_b", pa.bool_(), nullable=False),
        pa.field("in_legacy_exact_filter", pa.bool_(), nullable=False),
    ]
)

PREDICTIONS_SCHEMA = pa.schema(
    [
        pa.field("screen_id", pa.int32(), nullable=False),
        pa.field("direction", pa.int8(), nullable=False),
        pa.field("entrez_id", pa.int32(), nullable=False),
        pa.field("score", pa.float32(), nullable=False),
    ]
)

STAGE1_TOP200_SCHEMA = pa.schema(
    [
        pa.field("screen_id", pa.int32(), nullable=False),
        pa.field("direction", pa.int8(), nullable=False),
        pa.field("entrez_id", pa.int32(), nullable=False),
        pa.field("rank", pa.uint16(), nullable=False),
        pa.field("score", pa.float32(), nullable=False),
        pa.field("epistemic_std", pa.float32(), nullable=False),
        pa.field("conformal_pval", pa.float32(), nullable=False),
    ]
)

LEGACY_PREDICTIONS_SCHEMA = pa.schema(
    [
        pa.field("run_id", pa.string(), nullable=False),
        pa.field("branch", pa.string(), nullable=False),
        pa.field("provider", pa.string(), nullable=False),
        pa.field("model_family", pa.string(), nullable=False),
        pa.field("prompt_name", pa.string(), nullable=False),
        pa.field("benchmark_scope", pa.string(), nullable=False),
        pa.field("screen_id", pa.int32(), nullable=False),
        pa.field("direction", pa.int8(), nullable=False),
        pa.field("entrez_id", pa.int32(), nullable=False),
        pa.field("gene_symbol", pa.string(), nullable=False),
        pa.field("raw_answer", pa.string(), nullable=False),
        pa.field("score", pa.float32(), nullable=False),
        pa.field("pred_hit", pa.uint8(), nullable=False),
        pa.field("is_missing", pa.uint8(), nullable=False),
    ]
)


# ---------------------------------------------------------------------------
# Pydantic v2 Config & Record Models
# ---------------------------------------------------------------------------


class PromptSpec(BaseModel):
    """Typed specification for prefix-cached de-biased LLM/RAG inference."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    template_id: str = Field(..., min_length=1)
    positive_token: str = Field(default="Valid")
    negative_token: str = Field(default="Invalid")
    use_label_swap_debiasing: bool = Field(default=True)
    use_counterfactual_sign_flip: bool = Field(default=True)
    summer_top_k_screens: int = Field(default=15, ge=0, le=100)


class ExperimentConfig(BaseModel):
    """Typed experiment configuration preventing untracked shell scripts."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(..., min_length=1)
    model_family: str = Field(..., min_length=1)
    train_split: Literal["train"] = "train"
    calibration_split: Literal["cal_2022"] = "cal_2022"
    fdr_alpha: float = Field(default=0.10, gt=0.0, lt=1.0)
    seed: int = Field(default=42, ge=0)
    prompt_spec: PromptSpec | None = None


class ScreenMetadataRecord(BaseModel):
    """Validated metadata row for a CRISPR screen."""

    model_config = ConfigDict(extra="forbid")

    screen_id: int
    pmid: str
    year: int
    species_taxid: int
    cell_line: str
    crispr_modality: str
    split: Literal["train", "train_aux_species", "cal_2022", "test_ood"]


class PredictionRecord(BaseModel):
    """Single validated prediction tuple."""

    model_config = ConfigDict(extra="forbid")

    screen_id: int
    direction: int
    entrez_id: int
    score: float

    @field_validator("direction")
    @classmethod
    def _check_direction(cls, v: int) -> int:
        if v not in (-1, 1):
            raise ValueError(f"direction must be -1 or +1, got {v}")
        return v


# ---------------------------------------------------------------------------
# Fast Vectorized Table Validators
# ---------------------------------------------------------------------------


def _to_polars(data: pl.DataFrame | pa.Table) -> pl.DataFrame:
    if isinstance(data, pl.DataFrame):
        return data
    if isinstance(data, pa.Table):
        return pl.from_arrow(data)
    return pl.DataFrame(data)


def validate_predictions_table(
    data: pl.DataFrame | pa.Table,
    *,
    require_run_id: bool = False,
) -> pl.DataFrame:
    """Validate prediction schema, finite scores, direction in {-1, +1}, and unique PK."""
    df = _to_polars(data)
    required = {"screen_id", "direction", "entrez_id", "score"}
    if require_run_id:
        required.add("run_id")
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Prediction table missing required columns: {sorted(missing)}")

    df = df.with_columns(
        pl.col("screen_id").cast(pl.Int32),
        pl.col("direction").cast(pl.Int8),
        pl.col("entrez_id").cast(pl.Int32),
        pl.col("score").cast(pl.Float32),
    )

    bad_dir = df.filter(~pl.col("direction").is_in([-1, 1])).height
    if bad_dir > 0:
        raise ValueError(f"Found {bad_dir} rows with direction not in {{-1, +1}}")

    bad_score = df.filter(pl.col("score").is_null() | pl.col("score").is_nan()).height
    if bad_score > 0:
        raise ValueError(f"Found {bad_score} null/NaN scores in prediction table")

    pk_cols = ["run_id", "screen_id", "direction", "entrez_id"] if "run_id" in df.columns else [
        "screen_id",
        "direction",
        "entrez_id",
    ]
    n_dups = df.height - df.select(pk_cols).n_unique()
    if n_dups > 0:
        raise ValueError(f"Found {n_dups} duplicate primary keys on {pk_cols}")

    return df


def validate_ground_truth_table(data: pl.DataFrame | pa.Table) -> pl.DataFrame:
    """Validate ground-truth primary-key uniqueness and label integrity."""
    df = _to_polars(data)
    required = {
        "screen_id",
        "direction",
        "entrez_id",
        "regime",
        "is_hit",
        "z_signed",
        "abs_effect",
        "fame_quartile",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Ground-truth table missing required columns: {sorted(missing)}")

    pk_cols = ["screen_id", "direction", "entrez_id"]
    n_dups = df.height - df.select(pk_cols).n_unique()
    if n_dups > 0:
        raise ValueError(f"Ground-truth table has {n_dups} duplicate keys on {pk_cols}")

    bad_dir = df.filter(~pl.col("direction").is_in([-1, 1])).height
    if bad_dir > 0:
        raise ValueError(f"Ground-truth table has {bad_dir} invalid direction values")

    bad_hit = df.filter(~pl.col("is_hit").is_in([0, 1])).height
    if bad_hit > 0:
        raise ValueError(f"Ground-truth table has {bad_hit} non-binary is_hit values")

    return df
