"""ESM-2 650M mean-pooled per-gene protein embeddings (sequence only; no time leakage).

For each Entrez gene in ``gene_catalog.parquet`` one protein is selected from the UniProt
reference proteome: Swiss-Prot canonical entries are preferred over TrEMBL, then the longest
sequence. Proteins longer than 1022 residues are split into ceil(L/1022) near-equal chunks;
the per-chunk residue means are averaged weighted by chunk length.

Outputs (``vcrispr/data_external/``):
  * ``esm2_gene_emb.npy``   float16 [N, 1280]
  * ``esm2_gene.parquet``   index: row, entrez_id, species_taxid, uniprot_acc, reviewed, seq_len, n_chunks
  * ``esm2_coverage.json``  coverage vs gene_catalog per species, runtime, model info

Usage:
    python -m vcrispr.external.esm_embed [--tokens-per-batch 6000]
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl

from vcrispr import DATA_V2_DIR
from vcrispr.external import EXTERNAL_DIR, RAW_DIR
from vcrispr.external.fetch_external import UNIPROT_PROTEOMES

MAX_RES = 1022
EMB_DIM = 1280
MODEL_NAME = "esm2_t33_650M_UR50D"


def read_fasta_gz(path: Path) -> dict[str, tuple[str, bool]]:
    """Return {accession: (sequence, reviewed)} from a UniProt FASTA (``>sp|ACC|...`` / ``>tr|ACC|...``)."""
    out: dict[str, tuple[str, bool]] = {}
    acc, reviewed, buf = None, False, []
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if line.startswith(">"):
                if acc is not None:
                    out[acc] = ("".join(buf), reviewed)
                parts = line[1:].split("|")
                reviewed = parts[0] == "sp"
                acc = parts[1]
                buf = []
            else:
                buf.append(line.strip())
    if acc is not None:
        out[acc] = ("".join(buf), reviewed)
    return out


def read_geneid_map(path: Path) -> dict[str, list[int]]:
    """UniProt ``*.idmapping.gz`` -> {accession: [Entrez GeneIDs]} (isoform suffixes stripped)."""
    m: dict[str, list[int]] = defaultdict(list)
    with gzip.open(path, "rt") as fh:
        for line in fh:
            acc, db, val = line.rstrip("\n").split("\t")
            if db == "GeneID" and val.isdigit():
                m[acc.split("-")[0]].append(int(val))
    return m


def select_gene_proteins(taxid: int, catalog_ids: set[int]) -> pl.DataFrame:
    up = UNIPROT_PROTEOMES[taxid]
    seqs = read_fasta_gz(RAW_DIR / "uniprot" / f"{up}_{taxid}.fasta.gz")
    gmap = read_geneid_map(RAW_DIR / "uniprot" / f"{up}_{taxid}.idmapping.gz")
    best: dict[int, tuple[str, str, bool]] = {}
    for acc, (seq, rev) in seqs.items():
        for gid in gmap.get(acc, []):
            if gid not in catalog_ids:
                continue
            cur = best.get(gid)
            # Prefer reviewed (Swiss-Prot canonical), then longest sequence, then accession for determinism
            key = (rev, len(seq), acc)
            if cur is None or key > (cur[2], len(cur[1]), cur[0]):
                best[gid] = (acc, seq, rev)
    rows = [
        {"entrez_id": g, "species_taxid": taxid, "uniprot_acc": a, "reviewed": r, "seq_len": len(s), "sequence": s}
        for g, (a, s, r) in best.items()
    ]
    return pl.DataFrame(rows)


def _chunks(seq: str) -> list[str]:
    n = max(1, math.ceil(len(seq) / MAX_RES))
    size = math.ceil(len(seq) / n)
    return [seq[i : i + size] for i in range(0, len(seq), size)]


def load_model(device: str = "cuda", max_vram_gib: float = 4.5):
    import esm
    import torch

    # Shared GPU: hard-cap this process's allocator (cached + allocated) below max_vram_gib
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, max_vram_gib * 2**30 / total), 0)
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    return model.eval().half().to(device), alphabet


def embed(df: pl.DataFrame, model, alphabet, tokens_per_batch: int = 6000, device: str = "cuda",
          ckpt_path: Path | None = None) -> tuple[np.ndarray, list[int]]:
    import torch

    conv = alphabet.get_batch_converter()

    # Expand to chunk-level work items
    items: list[tuple[int, int, str]] = []  # (protein_row, chunk_len, chunk_seq)
    n_chunks: list[int] = []
    for i, seq in enumerate(df["sequence"].to_list()):
        seq = "".join(c if c in "ACDEFGHIKLMNPQRSTVWYXBZUO" else "X" for c in seq.upper())
        ch = _chunks(seq)
        n_chunks.append(len(ch))
        items.extend((i, len(c), c) for c in ch)
    order = sorted(range(len(items)), key=lambda k: (items[k][1], k))

    acc = np.zeros((df.height, EMB_DIM), dtype=np.float64)
    wsum = np.zeros(df.height, dtype=np.float64)
    start = 0
    # Resume from checkpoint (work order is deterministic given the same input frame)
    if ckpt_path is not None and ckpt_path.exists():
        ck = np.load(ckpt_path)
        if int(ck["n_items"]) == len(items) and ck["acc"].shape == acc.shape:
            acc, wsum, start = ck["acc"], ck["wsum"], int(ck["pos"])
            print(f"    resumed from checkpoint at {start}/{len(items)} chunks", flush=True)
    t0 = time.time()
    t_last = t0
    batch: list[int] = []
    pos = start

    def flush(b: list[int]) -> None:
        data = [(str(k), items[k][2]) for k in b]
        _, _, toks = conv(data)
        try:
            toks = toks.to(device)
            with torch.inference_mode():
                rep = model(toks, repr_layers=[33], return_contacts=False)["representations"][33]
        except torch.OutOfMemoryError:
            # GPU is shared: free cache, split the batch, retry after a short wait
            del toks
            torch.cuda.empty_cache()
            time.sleep(5)
            if len(b) > 1:
                flush(b[: len(b) // 2])
                flush(b[len(b) // 2 :])
                return
            flush(b)
            return
        rep = rep.float().cpu().numpy()
        for j, k in enumerate(b):
            prow, L, _ = items[k]
            v = rep[j, 1 : L + 1].mean(axis=0)  # skip BOS; exclude EOS / padding
            acc[prow] += v * L
            wsum[prow] += L

    for k in order[start:]:
        L = items[k][1] + 2
        if batch and (len(batch) + 1) * L > tokens_per_batch:
            flush(batch)
            pos += len(batch)
            batch = []
            if time.time() - t_last > 60:
                t_last = time.time()
                print(f"    {pos}/{len(items)} chunks, {time.time() - t0:.0f}s, maxmem={torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, "
                      f"reserved={torch.cuda.memory_reserved() / 2**30:.2f} GiB", flush=True)
                torch.cuda.empty_cache()
                if ckpt_path is not None:
                    np.savez(ckpt_path, acc=acc, wsum=wsum, pos=pos, n_items=len(items))
        batch.append(k)
    if batch:
        flush(batch)
    emb = (acc / np.maximum(wsum, 1)[:, None]).astype(np.float16)
    return emb, n_chunks


def main(tokens_per_batch: int = 6000) -> dict:
    t0 = time.time()
    gc = pl.read_parquet(DATA_V2_DIR / "gene_catalog.parquet")
    frames, embs = [], []
    coverage: dict[str, dict] = {}
    model, alphabet = load_model()
    ck_dir = EXTERNAL_DIR / "esm_ckpt"
    ck_dir.mkdir(exist_ok=True)
    for taxid in (9606, 10090):
        cat = set(gc.filter(pl.col("species_taxid") == taxid)["entrez_id"].to_list())
        df = select_gene_proteins(taxid, cat).sort("entrez_id")
        print(f"[ESM-2] taxid={taxid}: {df.height}/{len(cat)} catalog genes have a reference-proteome sequence", flush=True)
        done_path = ck_dir / f"emb_{taxid}.npz"
        if done_path.exists() and np.load(done_path)["emb"].shape[0] == df.height:
            d = np.load(done_path)
            emb, nch = d["emb"], d["n_chunks"].tolist()
            print("    species already embedded (checkpoint)", flush=True)
        else:
            emb, nch = embed(df, model, alphabet, tokens_per_batch=tokens_per_batch, ckpt_path=ck_dir / f"partial_{taxid}.npz")
            np.savez(done_path, emb=emb, n_chunks=np.array(nch))
        frames.append(df.drop("sequence").with_columns(pl.Series("n_chunks", nch, dtype=pl.Int16)))
        embs.append(emb)
        coverage[str(taxid)] = {
            "catalog_genes": len(cat),
            "embedded_genes": df.height,
            "coverage": round(df.height / max(len(cat), 1), 4),
            "reviewed_fraction": round(float(df["reviewed"].mean()), 4),
            "chunked_proteins": int(sum(1 for n in nch if n > 1)),
        }
    idx = pl.concat(frames).with_row_index("row").with_columns(pl.col("entrez_id").cast(pl.Int32), pl.col("species_taxid").cast(pl.Int32))
    E = np.concatenate(embs, axis=0)
    np.save(EXTERNAL_DIR / "esm2_gene_emb.npy", E)
    idx.write_parquet(EXTERNAL_DIR / "esm2_gene.parquet")
    stats = {
        "model": MODEL_NAME,
        "pooling": "mean over residues (BOS/EOS excluded); length-weighted mean over <=1022-residue chunks",
        "dtype": "float16",
        "dim": EMB_DIM,
        "selection": "Swiss-Prot canonical preferred, then longest sequence per Entrez GeneID",
        "coverage": coverage,
        "runtime_sec": round(time.time() - t0, 1),
    }
    (EXTERNAL_DIR / "esm2_coverage.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return stats


def load_esm_gene_embeddings() -> tuple[pl.DataFrame, np.ndarray]:
    """Return (index frame, float16 matrix) aligned by ``row``."""
    return pl.read_parquet(EXTERNAL_DIR / "esm2_gene.parquet"), np.load(EXTERNAL_DIR / "esm2_gene_emb.npy")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens-per-batch", type=int, default=6000)
    main(ap.parse_args().tokens_per_batch)
