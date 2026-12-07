# VirtualCRISPR

VirtualCRISPR is a hackathon project. It began as Team 14's entry in the 2025 Ashby Prize in Computational Science Hackathon, and I continued it in 2026 as version 2. Our team was Mert Senkardesler, Hrishi Shah, Emine Senkardesler and Kavya Malika Puranam. We received an honorable mention ([event page](https://odsr.illinois.edu/2025-ashby-prize-in-computational-science-hackathon-winners-streamline-crispr-screening-with-ai/)).

A CRISPR screen switches off, switches on or turns down each gene in a pool of cells and measures which genes change a trait such as cell growth. The genes that the authors of a screen report as significant are its hits. Song et al. ([BioNLP at ACL 2025](https://aclanthology.org/2025.bionlp-1.30/), [code](https://github.com/Biohub/immune-llm-acl)) posed Virtual CRISPR as a test of whether a model can predict, gene by gene, whether a gene is a hit in a given screen.

## What we believed

We came to the hackathon with one belief. General foundation models increasingly handle specialized biological tasks without task-specific training, and both model intelligence and the biological knowledge we can put into a prompt will keep growing and getting cheaper. So we asked whether a large language model, with the right prompt and in-context knowledge, could act as a CRISPR screen classifier. We prompted GPT-4o-mini, GPT-4.1-nano, GPT-4.1-mini, GPT-5-nano, GPT-5-mini and Grok-4-fast one gene at a time, and we measured their answers against the true hits rather than by one summary score.

## What we found

With these models and prompts the answer was no, and the way the models failed is what the hackathon project shows. After the hackathon I re-scored all our runs on a new ground truth built from BioGRID-ORCS, a public database of published CRISPR screens. Three results stand out (Figure 1).

1. **The models said "Yes" to almost every gene or to almost none.** On simple_v2, the simple task set of Song et al., about 39 percent of the genes are hits. Of our 60 runs on it, 19 said "Yes" to 90.5 percent or more of the genes, and 31 GPT-5 and GPT-4.1 runs said "Yes" to only 5.0 to 18.7 percent. No run reached a Matthews correlation coefficient (MCC) of 0.3 (Figure 1A), where 0 is chance and 1 is perfect, and the best score on a single screen was 0.24. Neutral answer words helped a little. With "Valid" and "Invalid" in place of "Yes" and "No", gpt-4o-mini moved from an MCC of -0.025 to +0.136.
2. **The answers followed how well known a gene is, not the screen.** Entrez gene IDs are given in order of registration, so older genes have lower IDs and more literature. The true hit rate stays near 39 percent from the oldest quarter of genes to the newest. The three zero-shot runs that said "Yes" to few genes said it less often to the newest quarter of genes than to the oldest (Figure 1B). For GPT-4.1-mini the rate fell from 22.2 percent for the oldest quarter to 3.7 percent for the newest.
3. **The models contradicted themselves.** difficult_task_b asks about each gene twice, once for an increase of the trait and once for a decrease. A gene cannot both raise and lower the same trait in one screen. Yet gpt-4o-mini called 93.1 percent of the genes a hit in both directions, and one grok-4-fast run 96.2 percent.

A model asked one gene at a time seems to answer from what it knows about the gene, not from the screen. We tested only small, low-cost models, and larger models released since then may do better.

![2025 single-gene LLM runs re-scored on the v2 ground truth](vcrispr/docs/figures/fig1_legacy_audit_and_fame_bias.png)

*Figure 1. The 2025 models answered from the gene, not from the screen.* Subfigure A plots each run's true positive rate against its false positive rate on simple_v2. The dashed diagonal is chance, and the dotted curves mark an MCC of 0.1, 0.2 and 0.3. Red dots are runs that said "Yes" to almost every gene, blue dots are runs that said "Yes" to few genes, and the green arrow shows gpt-4o-mini with neutral answer words. Subfigure B gives the share of "Yes" answers in each quarter of Entrez gene IDs, from the oldest genes (Q1) to the newest (Q4), against the true hit rate (black dashed line). Subfigure C gives the share of genes called a hit in both directions on difficult_task_b, which the x-axis calls ATR. CSFC in the row labels is a consistency score from the report and can be ignored here.

## What we did next: version 2

That is why version 2 asks a different question. Instead of one gene at a time, a model receives the description of a screen it has not seen and ranks all genes of that screen at once, so that the hits come first. The learned models see text embeddings of the screen's phenotype, cell line and modality, and for each gene a text embedding of its summary. I later added ESM-2 protein embeddings and DepMap and STRING gene features. We still believe that models will get better at this as they and the knowledge bases behind them grow. Version 2 (`vcrispr`) is a Python package and a benchmark to measure that.

I built it from 1,984 screens over 46,846 human and mouse protein-coding genes: the 1,982 BioGRID-ORCS screens and the 2 screens of Song et al. I train every model on screens published up to 2021 and test it on screens it has never seen, held out by publication year (2023), by cell line and by CRISPR modality. Screens from the same paper never appear in two splits. A task is one screen read in one direction of effect.

I score each ranking by EF@50, which says how many times more hits than a random ranking a model places among its 50 top-ranked genes. A random ranking scores 1.

![Median EF@50 of 7 models on 3 held-out regimes](vcrispr/docs/figures/fig7_v2_summary_median_ef50.png)

*Figure 2. On a typical held-out screen the best model finds up to 2.46 times as many hits as chance, and on activation and interference screens every model is near chance.* Each dot is a model's median EF@50 over the tasks of one regime. The dashed line at 1 is a random ranking. The best typical result is the simple hybrid on the 2023 screens, 2.46 times random. On activation and interference screens (gray diamonds), which switch genes on or turn them down, every model lies between 0.75 and 1.03. Ridge is a linear model fit on the same features as the neural models, LightGBM is a tree ranker, SUMMER kNN scores genes from the most similar training screens, and the set rankers and hybrids are neural models. The report defines each. The eighth model, the hit prior, is left out because the diagnostics give no median for it. On the 2023 screens, Ridge and LightGBM lie below the random line.

The result so far is modest. The learned rankers beat Ridge on average, but only one gain survives the Holm correction for the 164 paired tests I ran. It is the simple hybrid on knockout screens, which switch genes off, with a mean EF@50 of 5.44 against 3.65 for Ridge on the 92 knockout tasks of all held-out regimes (adjusted p = 0.0496). These means are far above the medians of Figure 2 because a few tasks with many hits in the top 50 pull them up. When the models call hits at a target false discovery rate of 0.10, most of their calls on the 2023 screens are not hits (pooled false discovery proportion of 0.86 to 0.96). The [report (PDF)](vcrispr/docs/VIRTUALCRISPR_COMPLETE_REPORT.pdf) gives the full analysis, also as [Markdown](vcrispr/docs/VIRTUALCRISPR_COMPLETE_REPORT.md). The [slides](vcrispr/docs/VIRTUALCRISPR_V2_PRESENTATION.pdf) summarize it, and every table is in [ROUND5_DIAGNOSTICS.md](vcrispr/docs/ROUND5_DIAGNOSTICS.md).

## What is in this repository

| Path | Contents |
|---|---|
| `vcrispr/benchmark/` | Corpus build, splits and metrics (`build_v2.py`, `metrics.py`) |
| `vcrispr/external/` | Downloads of DepMap 21Q4, STRING v11.5, UniProt and NCBI orthologs, and ESM-2 protein embeddings |
| `vcrispr/engine/` | GPU tensor store for gene and screen features |
| `vcrispr/models/` | Hit prior, Ridge and LightGBM baselines (`baselines.py`) and the set ranker (`set_ranker.py`) |
| `vcrispr/rag/` | SUMMER kNN retriever and a literature lookup restricted to papers older than each screen |
| `vcrispr/agents/` | Stacked hybrid with Platt scaling and conformal p-values, and an optional LLM re-ranking stage |
| `vcrispr/reporting/` | Pipeline runners (`run_round4.py`, `run_round5.py`), the diagnostics generator (`diagnostics_r5.py`) and the figure scripts |
| `vcrispr/tests/` | Tests for splits, leakage rules, calibration, the Holm adjustment, models and packaging |
| `vcrispr/data_v2/master_leaderboard.csv` | 193 rows, namely 56 Round 5-B rows (8 models in 7 regimes) and 137 rows from the 2025 LLM runs |
| `vcrispr/docs/` | The report, the slides, the figures and the diagnostics |
| `vcrispr/README.md` | Install options, pipeline commands and leakage rules |

## Run the tests

The package needs Python 3.12 or later. PyTorch is a core dependency, so the first install downloads a large wheel.

```bash
git clone <repository-url>
cd <repository-folder>
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -e ./vcrispr
python -m pytest vcrispr/tests
python -m vcrispr.reporting.run_round5 --dry-run
```

The install must be editable, because the code resolves data paths relative to the package folder. On a fresh clone, the tests that need the raw inputs or the generated data skip, and the other tests run offline. The dry run prints the stage plan and runs nothing.

```
Round 5 stage plan: build_v2 -> tensor_store -> baselines -> set_ranker -> retriever -> hybrid -> diagnostics
```

## What you cannot rerun

The pipeline cannot be rerun from this repository and public sources alone. The results are in the leaderboard CSV and the diagnostics file, which are generated from per-task outputs that are not in the repository. The section [Raw inputs and what cannot be rerun](vcrispr/README.md#raw-inputs-and-what-cannot-be-rerun) of the package README gives the details. Two inputs limit what others can rebuild.

1. **Upstream screen tables, gene embeddings and gene summaries.** The code reads them from one git-ignored folder, by default `Ashby-Competition-2025-Team-14/immune-llm-acl/` next to `vcrispr/`, or from the folder named by `VCRISPR_ACL_DIR`. The raw inputs take about 5 GiB. They include precomputed OpenAI `text-embedding-3-large` embeddings and LLM-generated gene summaries. The upstream README links an archive of these files, but the archive unpacks to a different layout from the one the code reads.
2. **The 2025 LLM outputs.** The corpus build reads them from a checkout of the Team 14 hackathon repository and from its git branches `origin/Hrishi` and `origin/main`. Our hackathon repository is private. The corpus build makes these tables in the same run as the gene catalog, the screen metadata and the ground truth, so without the private repository it stops before it builds anything.

The generated data under `vcrispr/data_v2/` (about 2 GB) is git-ignored. The external gene features (DepMap 21Q4, STRING v11.5, UniProt and NCBI orthologs) are public, and `vcrispr/external/fetch_external.py` downloads them.

## Credits

Hrishi Shah set up the 2025 LLM baseline runs and wrote their prompts. His runs make up 10 rows of the leaderboard, the run IDs that start with `origin/Hrishi` or `origin/main`. Mert Senkardesler built version 2.

The benchmark task and the two upstream screens come from Virtual CRISPR by Steven Song and seven co-authors ([BioNLP at ACL 2025](https://aclanthology.org/2025.bionlp-1.30/), [code](https://github.com/Biohub/immune-llm-acl)). The screen data come from BioGRID-ORCS, and the external gene features come from DepMap, STRING, UniProt, NCBI and ESM-2. [NOTICE.md](NOTICE.md) lists each source with its reference and license.

## License

- The code is under the MIT License ([LICENSE](LICENSE)).
- The documentation and the figures are under CC BY 4.0 ([LICENSE-docs](LICENSE-docs)).
- Third-party data stay under their upstream terms, as listed in [NOTICE.md](NOTICE.md).
