"""Memory-mapped pre-tensorized CSR data engine and VRAM-pinned multimodal feature store."""

from vcrispr.engine.tensor_store import (
    FLAG_AUX_SPECIES,
    FLAG_BIDIR_OR,
    FLAG_HIT_YES,
    FLAG_MAPPED_GENE,
    FLAG_NEG_HIT,
    FLAG_POS_HIT,
    FLAG_PU_HIT_ONLY,
    UNMAPPED_GENE_SENTINEL,
    VRAMTensorStore,
    build_tensor_store,
    load_vram_tensor_store,
)

__all__ = [
    "FLAG_HIT_YES",
    "FLAG_POS_HIT",
    "FLAG_NEG_HIT",
    "FLAG_BIDIR_OR",
    "FLAG_PU_HIT_ONLY",
    "FLAG_MAPPED_GENE",
    "FLAG_AUX_SPECIES",
    "UNMAPPED_GENE_SENTINEL",
    "VRAMTensorStore",
    "build_tensor_store",
    "load_vram_tensor_store",
]
