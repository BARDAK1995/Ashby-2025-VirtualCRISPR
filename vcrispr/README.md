# VirtualCRISPR v2 (`vcrispr`)

VirtualCRISPR is a benchmark and model suite for ranking genes in CRISPR screens.
Given a screen's metadata (organism, cell type, perturbation modality, phenotype), the models
rank candidate genes so that true hits appear near the top. The splits keep test screens and the
papers they come from out of training and tuning. The section [Leakage rules](#leakage-rules)
lists the rules and the tests that check them.

The package has these parts:

- **Benchmark builder** (`benchmark/build_v2.py`) builds temporal and out-of-distribution splits
  with PMID-level de-duplication, plus a calibration set split into `cal_fit` and `cal_conf`.
- **Tensor store** (`engine/tensor_store.py`) keeps the gene and screen feature tensors on the GPU.
- **Baselines** (`models/baselines.py`) fit Ridge and LightGBM on the same features as the neural models.
- **Set ranker** (`models/set_ranker.py`) is a neural set-ranking ensemble with modality dropout (ModDrop).
- **SUMMER retriever** (`rag/summer_retriever.py`) does kNN retrieval over training screens and BioGRID.
- **Hybrid meta-judge** (`agents/falsification_swarm.py`) does stacking, Platt scaling and conformal
  p-values, with optional LLM stage 2 re-ranking (`agents/run_llm_stage2.py`).
- **Reporting** (`reporting/`) holds the leaderboards, the Round 4 and Round 5 orchestrators and the
  diagnostics.

The full write-up is [docs/VIRTUALCRISPR_COMPLETE_REPORT.pdf](docs/VIRTUALCRISPR_COMPLETE_REPORT.pdf)
(a Markdown version is [docs/VIRTUALCRISPR_COMPLETE_REPORT.md](docs/VIRTUALCRISPR_COMPLETE_REPORT.md)).
The slides are [docs/VIRTUALCRISPR_V2_PRESENTATION.pdf](docs/VIRTUALCRISPR_V2_PRESENTATION.pdf).
The Round 5 diagnostics tables are in [docs/ROUND5_DIAGNOSTICS.md](docs/ROUND5_DIAGNOSTICS.md).

## Install

The package requires Python 3.12 or later. The set ranker and the ESM stage also need a CUDA GPU.
Run these commands from the repository root (the folder that contains `vcrispr/`):

```bash
python -m venv .venv                  # Python 3.12 or later
source .venv/bin/activate             # on Windows, run .venv\Scripts\activate
python -m pip install -e ./vcrispr
```

If the default `torch` wheel is CPU-only, install a CUDA build of `torch` first, for example from
https://download.pytorch.org/whl/cu126.

The editable install provides the `vcrispr-round5` and `vcrispr-llm-stage2` console scripts.
A non-editable install is not supported, because data paths are resolved relative to the package
directory (`vcrispr/data_v2/`). Another option is to install the dependencies listed in
[pyproject.toml](pyproject.toml) and to add a `.pth` file to `site-packages` that contains the path
of the repository root. Use one of the two options in a venv, not both.

Optional extras:

| Extra   | Adds        | Needed for                                    |
|---------|-------------|-----------------------------------------------|
| `[esm]` | `fair-esm`  | ESM-2 protein embeddings (`--with-external`)  |
| `[llm]` | (`httpx`)   | LLM stage 2 (`--llm-backend ...`)             |

To install both extras, run `python -m pip install -e "./vcrispr[esm,llm]"` with the venv active.

## Raw inputs and what cannot be rerun

The repository holds the code, the leaderboard (`data_v2/master_leaderboard.csv`), the report, the
slides and the figures. It does not hold the raw inputs, and no pipeline stage runs without them.
The offline tests run on a fresh clone (see [Tests](#tests)).

The raw inputs take about 5 GiB. They are these:

- the BioGRID-ORCS screen tables,
- the upstream Virtual CRISPR benchmark files and genome tables,
- the precomputed OpenAI embeddings and gene summaries,
- the 2025 LLM outputs of the Team 14 hackathon (the legacy runs).

The code reads them from one folder. The default folder is
`<repository root>/Ashby-Competition-2025-Team-14/immune-llm-acl/`, which git ignores
(`ARCHIVE_ACL_DIR` in [`__init__.py`](__init__.py)). The environment variable `VCRISPR_ACL_DIR`
replaces the default. The variable is read when `vcrispr` is imported.

```bash
export VCRISPR_ACL_DIR=/path/to/immune-llm-acl
# in Windows PowerShell, run $env:VCRISPR_ACL_DIR = "C:\path\to\immune-llm-acl"
```

The code expects this layout in the folder:

```
data/screens/                    BioGRID-ORCS per-screen tables and index_*.tsv
data/embeddings/                 precomputed embeddings (.npy)
data/summaries/                  gene, cell, method and phenotype summaries (.csv)
embedding/genomes/               genome_homo_sapiens.tsv, genome_mus_musculus.tsv
benchmarks/benchmark-simple/
benchmarks/benchmark-difficult/
prompting/outputs/               2025 LLM outputs (legacy runs)
```

Two facts limit what others can rebuild:

1. **The public upstream data has a different layout.** The README of the upstream repository
   [Biohub/immune-llm-acl](https://github.com/Biohub/immune-llm-acl) links a UChicago Box archive
   with the source data and the precomputed embeddings. The archive unpacks under `embedding/data/`,
   but the code reads `data/`. The upstream genome tables are `genomes/genome_homo_sapien.tsv` and
   `genomes/genome_mus_musculus.tsv`, but `benchmark/build_v2.py` reads
   `embedding/genomes/genome_homo_sapiens.tsv` and `embedding/genomes/genome_mus_musculus.tsv`.
   The files must be moved or renamed to match the layout above.
2. **The legacy runs are in a private repository.** `benchmark/build_v2.py` reads the 2025 LLM
   outputs from `prompting/outputs/` in a checkout of the Team 14 hackathon repository and from the
   git branches `origin/Hrishi` and `origin/main` of that repository. It runs `git` in the parent
   folder of the raw-input folder. The Team 14 repository is private. Others therefore cannot rebuild
   the legacy predictions or the 137 legacy rows of `master_leaderboard.csv`. `build_v2` builds
   these tables in the same run as the gene catalog, the screen metadata and the ground truth.
   Without the private repository it stops before it builds anything, so the later stages cannot
   be rerun from raw inputs either.

`build_v2` checks its inputs before it starts. If any are missing, it stops with one error that
names each missing folder, file or git branch.

Generated artifacts go to `vcrispr/data_v2/` (about 2 GB, git-ignored except
`master_leaderboard.csv`). External downloads for Round 5 (UniProt, DepMap 21Q4, STRING v11.5) go
to `vcrispr/data_external/` (git-ignored), with checksums and release dates in
`data_external/manifest.json`.

## Reproduction

Run these commands from the repository root with the venv active:

```bash
source .venv/bin/activate             # on Windows, run .venv\Scripts\activate

# Round 4 (frozen reference results)
python -m vcrispr.reporting.run_round4

# Round 5 core pipeline: build_v2, tensor_store, baselines, set_ranker, retriever, hybrid, diagnostics
python -m vcrispr.reporting.run_round5

# Round 5 with external gene features and an LLM stage 2 pilot
python -m vcrispr.reporting.run_round5 --with-external --llm-backend openai --llm-preset pilot

# Print the plan only, run a single stage, or skip stages
python -m vcrispr.reporting.run_round5 --dry-run
python -m vcrispr.reporting.run_round5 --only diagnostics
python -m vcrispr.reporting.run_round5 --skip-build-v2 --skip-tensor-store
```

`run_round5` always sets `VCRISPR_USE_CURATED_CARDS=0` and appends timed logs to
`vcrispr/round5_run.log`. `--help` lists all flags. The LLM backends read API keys from
environment variables only (for example `OPENAI_API_KEY` and `GEMINI_API_KEY`). Do not write keys
to files.

## Tests

```bash
source .venv/bin/activate             # on Windows, run .venv\Scripts\activate
python -m pytest vcrispr/tests -q
```

`pytest` is installed with the package. On a fresh clone the raw inputs and the generated data in
`vcrispr/data_v2/` are absent. The tests that need them skip, and the other tests run offline.

## Leakage rules

- **Calibration split.** `cal_2022` is split deterministically **by PMID** into `cal_fit`
  (early stopping, Ridge β, LightGBM blend, hybrid stacking, Platt scaling) and `cal_conf`
  (conformal null scores only, and nothing is fit on it). The two halves are PMID-disjoint, and
  held-out regimes are never used for tuning. Tests check both properties.
- **External data cutoff.** Outcome-bearing external datasets must have a release date on or
  before **2021-12-31** (DepMap 21Q4 Public `2021-11-03`, STRING v11.5 `2021-08-12`). The cutoff
  is enforced in `fetch_external.py` and checked by tests. UniProt reference proteomes (`2026_04`)
  and NCBI `gene_orthologs.gz` carry sequence and cross-reference mappings only (no screen
  outcomes) and are recorded with `date_constrained = False` in `data_external/manifest.json`.
  DepMap summaries are computed after removing all cell lines that appear in `cal_2022` or
  `test_ood`. STRING uses only the experimental and curated-database channels (no text-mining).
  ESM-2 embeddings are sequence-only.
- **Literature filter.** Literature lookups only return publications dated before the
  screen's own paper, and the screen's own PMID is excluded. Hand-curated gene cards stay
  disabled (`VCRISPR_USE_CURATED_CARDS=0`).
- **LLM contamination.** Hosted LLMs may have seen the papers behind test screens during
  training. Each regime carries a contamination flag. Regimes whose screens were published
  before the model's training cutoff are reported as "possibly contaminated (upper bound)".
  Only screens published after the cutoff count as a clean test.
- **Evaluation.** Each Round 5 change is compared against the frozen Round 4 results on the
  same held-out tasks (per-task mean ± SEM, paired Wilcoxon across tasks).

## Method details

The values below come from the code and from [docs/ROUND5_DIAGNOSTICS.md](docs/ROUND5_DIAGNOSTICS.md).

- **Calibration folds.** The 106 `cal_2022` screens are split by PMID into 61 `cal_fit` screens,
  which are used for all tuning and fitting, and 45 `cal_conf` screens, which supply only the
  conformal null scores (`assign_cal_folds` in `benchmark/metrics.py`).
- **ModDrop set ranker.** During training, modality dropout removes a gene's text embeddings (raw
  text and summary) with a base probability of 0.40. The probability is raised to 0.52 for genes
  in fame quartiles 1 and 2 (the half of the genes with the highest fame score) and lowered to
  0.28 for the other genes. The ensemble averages three seeds (42, 1337 and 2026). The
  `no_moddrop` ablation uses the same seeds with a dropout probability of 0
  (`run_set_ranker_suite` in `models/set_ranker.py`).
- **Stacked hybrid.** The meta-judge fits bounded least-squares stacking weights over the
  base-ranker features. It then fits Platt scaling (a logistic regression) on the stacked score, a
  global anchor score and a screen prior. Both fits use only the 61 `cal_fit` screens
  (`StatisticalJudge` in `agents/falsification_swarm.py`).
- **Simple hybrid.** The score is 0.60 times the within-task z-score of the ModDrop ensemble plus
  0.40 times the within-task z-score of the SUMMER kNN score. The weight is chosen from the grid
  0, 0.05, ..., 1 by the mean per-task average precision on `cal_fit`
  (`fit_simple_hybrid_weight` in `agents/falsification_swarm.py`). The values 0.60 and 0.40 are
  the Round 5-B fit.
- **Conformal calls.** Each score gets a split-conformal p-value
  p = (1 + number of null scores at or above the score) / (1 + number of null scores).
  The null scores are the scores of the non-hit genes in the 45 `cal_conf` screens.
  Benjamini-Hochberg then selects the hits at a target FDR of 0.10 within each screen and
  direction (`conformal_pvalues_from_cal_conf` and `compute_split_conformal_bh` in
  `benchmark/metrics.py`).
