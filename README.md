# VirtualCRISPR v2

VirtualCRISPR is a hackathon project. It began as Team 14's entry in the 2025 Ashby Prize in Computational Science Hackathon, and I continued it in 2026 as version 2. Our team was Mert Senkardesler, Hrishi Shah, Emine Senkardesler and Kavya Malika Puranam.

A CRISPR screen switches off, switches on or turns down each gene in a pool of cells and measures which genes change a trait such as cell growth. The genes that the authors of a screen report as significant are its hits. Song et al. ([BioNLP at ACL 2025](https://aclanthology.org/2025.bionlp-1.30/), [code](https://github.com/Biohub/immune-llm-acl)) posed Virtual CRISPR as a test of whether a model can predict, gene by gene, whether a gene is a hit in a given screen.

## What we believed, and what we found

We came to the hackathon with one belief. General foundation models increasingly handle specialized biological tasks without task-specific training, and both model intelligence and the biological knowledge we can put into a prompt will keep growing and getting cheaper. So we asked whether a large language model, with the right prompt and in-context knowledge, could act as a CRISPR screen classifier. We prompted GPT-4o-mini, GPT-4.1-nano, GPT-4.1-mini, GPT-5-nano, GPT-5-mini and Grok-4-fast one gene at a time, and we measured their answers against the true hits rather than by one summary score.

The answers told us more about the models than about the screens. Most runs said "Yes" for almost every gene or for very few genes. Neutral answer words helped a little: with "Valid" and "Invalid" in place of "Yes" and "No", gpt-4o-mini moved from an MCC of -0.025 to +0.136 on the simple task set. After the hackathon I re-scored our runs on a new ground truth built from BioGRID-ORCS. On the simple task set, where about 39 percent of genes are hits in every quartile of Entrez gene IDs, four zero-shot runs answered "Yes" less and less often for genes registered more recently. For GPT-4.1-mini the rate fell from 22.2 percent for the oldest quartile to 3.7 percent for the newest ([report, Figure 1](vcrispr/docs/VIRTUALCRISPR_COMPLETE_REPORT.pdf)). A model asked one gene at a time seems to answer from how well known a gene is, not from the screen.

That is why version 2 asks a different question. Instead of one gene at a time, a model receives the description of a screen it has not seen and ranks all genes of that screen at once, so that the hits come first. We still believe that models will get better at this as they and the knowledge bases behind them grow. Version 2 is a benchmark to measure that.

![2025 single-gene LLM runs re-scored on the v2 ground truth](vcrispr/docs/figures/fig1_legacy_audit_and_fame_bias.png)

*Figure 1. Re-scored 2025 single-gene LLM runs: bimodal TPR vs. FPR behavior on `simple_v2`, declining `"Yes"` rates for newer Entrez IDs despite flat hit rates, and simultaneous `"Yes"` calls in both directions on `difficult_task_b`.*

## Version 2

Version 2 (`vcrispr`) is a Python package and that benchmark. I built it from 1,984 screens over 46,846 human and mouse protein-coding genes: the 1,982 BioGRID-ORCS screens and the 2 screens of Song et al. I hold out screens by publication year (ood_temporal_2023), by cell line (ood_cell) and by CRISPR modality (ood_modality), plus a fourth regime with the 2 screens of Song et al. (ood_frontier). Screens from the same paper never appear in two splits. In the year, cell-line and modality regimes, hits are 1.8 to 3.3 percent of the genes. The final round compares 8 models on 123 held-out tasks in these four regimes and on two small task sets from Song et al.

The result so far is modest. On the 2023 screens every learned ranker has a higher mean EF@50 than a Ridge baseline (4.68 to 7.30 against 4.16), but no model has a median above 2.46 in the three main regimes, and only 2 of 164 paired tests stay below 0.05 after a Holm correction.

The full write-up is the [report (PDF)](vcrispr/docs/VIRTUALCRISPR_COMPLETE_REPORT.pdf), also available as [Markdown](vcrispr/docs/VIRTUALCRISPR_COMPLETE_REPORT.md). The [slides](vcrispr/docs/VIRTUALCRISPR_V2_PRESENTATION.pdf) summarize it. All tables behind the findings below are in [ROUND5_DIAGNOSTICS.md](vcrispr/docs/ROUND5_DIAGNOSTICS.md), and install and pipeline details are in [vcrispr/README.md](vcrispr/README.md).

## Findings

Of the 2 paired tests in the diagnostics that stay below 0.05 after the Holm correction, one is the knockout result of Finding 2. The other is a drop of the stacked hybrid on ood_cell (screens in cell lines unseen in training) from Round 4 to Round 5-A, from a mean EF@50 of 12.58 to 11.64 (Holm p = 0.0182, [§2C](vcrispr/docs/ROUND5_DIAGNOSTICS.md#2c-paired-comparison-r5-a-vs-r4-calibration-split--stability-ef50)).


- **Task**: one screen in one direction of effect. One screen can give two tasks.
- **EF@50** (enrichment factor at 50): the hit rate in a model's top 50 genes divided by the screen's base hit rate. A random ranking scores 1 on average.
- **FDP** (false discovery proportion): the fraction of genes called as hits that are not hits.
- **Regimes**: ood_temporal_2023 holds the screens from 2023. ood_cell holds screens from 2022 on in cell lines that no training screen uses. ood_modality holds CRISPR activation and interference screens from 2022 on, plus 2 upstream screens. ood_frontier holds the 2 upstream screens. simple_v2 and difficult_task_b are the two small upstream task sets.
- **ModDrop** (modality dropout): in training, the set ranker hides a gene's text embeddings at random, with a base probability of 0.40.
- **p-values**: paired two-sided Wilcoxon signed-rank tests across tasks. The diagnostics file gives each nominal p and a Holm-adjusted p over all 164 paired tests in the file. It counts a difference only when the Holm-adjusted p is below 0.05, and so does this README.

I train every model on screens published up to 2021. I split a calibration set of 106 screens from 2022 by paper into 61 screens for tuning and 45 screens for conformal calibration. No held-out result uses it. The table gives the final round (Round 5-B) as mean EF@50 ± standard error over tasks, with the median in parentheses.

| Model | ood_temporal_2023 (60 tasks) | ood_cell (55 tasks) | ood_modality (33 tasks) |
|---|---:|---:|---:|
| Hit prior | 2.66 | 1.32 | 1.66 |
| Ridge | 4.16 ± 1.48 (0.36) | 1.93 ± 0.45 (1.07) | 1.55 ± 0.37 (0.88) |
| LightGBM | 4.68 ± 2.08 (0.61) | 3.65 ± 1.57 (1.32) | 1.49 ± 0.34 (0.98) |
| SUMMER kNN | 4.95 ± 1.45 (1.90) | 2.19 ± 0.37 (1.36) | 2.35 ± 0.71 (1.02) |
| Set ranker, ModDrop | 6.85 ± 2.16 (1.67) | 3.02 ± 0.50 (1.64) | 4.32 ± 2.31 (0.75) |
| Set ranker, no ModDrop | 7.30 ± 2.42 (1.40) | 11.15 ± 6.52 (1.64) | 4.41 ± 2.31 (0.98) |
| Stacked hybrid | 5.76 ± 2.13 (1.55) | 3.66 ± 1.56 (1.63) | 1.48 ± 0.35 (0.98) |
| Simple hybrid | 6.27 ± 1.79 (2.46) | 2.93 ± 0.48 (1.80) | 1.34 ± 0.32 (1.03) |

The numbers come from [§1 of the diagnostics](vcrispr/docs/ROUND5_DIAGNOSTICS.md#1-3-way-leaderboard-r4---r5-a---r5-b) and from [vcrispr/data_v2/master_leaderboard.csv](vcrispr/data_v2/master_leaderboard.csv). The diagnostics file does not list the hit prior, so its row gives the mean from the CSV only.

![Round 5-B enrichment of 8 models across 5 evaluation regimes](vcrispr/docs/figures/fig4_round5_ood_benchmark.png)

*Figure 4. Round 5-B enrichment of all 8 models across the held-out evaluation regimes: Top-K mean EF@K curves (A to C) and EF@50 mean ± SEM with per-task medians marked as stars (D to F).*

### 1. On 2023 screens the learned rankers beat Ridge on mean EF@50, but no paired comparison survives the Holm correction

On the 60 tasks from 2023, Ridge has a mean EF@50 of 4.16 and a median of 0.36. The set ranker without ModDrop has the highest mean, 7.30, and the simple hybrid has the highest median, 2.46. Against Ridge, the simple hybrid wins on 28 tasks, ties on 22 and loses on 10. None of the 47 paired model comparisons of [§3](vcrispr/docs/ROUND5_DIAGNOSTICS.md#3-paired-between-model-comparisons-in-r5-b-ef50) stays below 0.05 after the Holm correction. The smallest adjusted p is 0.468, for the simple hybrid against Ridge on 2023.

### 2. The only gain over Ridge that survives the Holm correction is on knockout screens, and the next smallest adjusted p are on screens unlike the training screens

[§5 of the diagnostics](vcrispr/docs/ROUND5_DIAGNOSTICS.md#5-ridge-vs-neural-ef50-gap-by-stratum-r5-b) splits the 123 unique tasks of the four held-out regimes (including ood_frontier) by modality and by similarity to the nearest training screen. Some tasks belong to more than one regime, and the 123 tasks include the 55 ood_cell tasks, on which the Ridge mean fell between rounds (Finding 3). On the 92 knockout tasks, the simple hybrid has a mean EF@50 of 5.44 against 3.65 for Ridge, with 43 wins, 34 ties and 15 losses. This is the only comparison of §5 that stays below 0.05 after the Holm correction (adjusted p = 0.0496). On the 41 tasks least similar to any training screen, the ModDrop set ranker has 2.97 and the simple hybrid has 3.06, against 1.21 for Ridge. Their adjusted p are 0.0795 and 0.0866. On the 41 tasks most similar to a training screen, Ridge has 5.39, and the stacked hybrid, the two set rankers and the simple hybrid have 6.29 to 8.18, with an adjusted p of 1 for each.

### 3. The best mean on ood_cell comes from one screen, and the Ridge baseline there is weaker than in Round 5-A

On ood_cell, the set ranker without ModDrop has a mean EF@50 of 11.15. One of the 55 tasks has a single hit, and placing that hit in the top 50 gives an EF@50 of about 350. Without that task the mean falls to 4.85, and the median is 1.61. The Ridge mean on ood_cell fell from 11.76 in Round 5-A to 1.93 in Round 5-B, and from 5.48 to 1.96 without the single-hit task. That 5.48 is higher than the mean of every Round 5-B model without the task, the highest of which is 4.85. In Round 5-B I added external gene features to the Ridge inputs but kept the Ridge penalty fixed (`l2_reg` of 2200 and 3000 in `vcrispr/models/baselines.py`). The wins over Ridge on ood_cell are therefore wins over a baseline whose penalty was not retuned for the new features. The numbers are in [§2A](vcrispr/docs/ROUND5_DIAGNOSTICS.md#2a-paired-comparison-r5-b-external-priors--task-ap-ckpt-vs-r5-a-ef50) and [§4](vcrispr/docs/ROUND5_DIAGNOSTICS.md#4-ood_cell-single-hit-n_pos--1-sensitivity-ef50).

### 4. No model is clearly better than chance on activation and interference screens

Of the 33 ood_modality tasks, 31 come from activation or interference screens. The medians on ood_modality lie between 0.75 and 1.03 for all models with a median. The set rankers have means of 4.32 and 4.41, far above their medians of 0.75 and 0.98. Three models score below Ridge (1.55), namely LightGBM (1.49), the stacked hybrid (1.48) and the simple hybrid (1.34). The hit prior scores 1.66. The four tests against Ridge all have an adjusted p of 1. On simple_v2 (5 tasks) the eight models have means from 0.85 to 1.14, and four of them score below Ridge (1.06), namely LightGBM (1.04), the two set rankers (0.85 and 0.99) and the simple hybrid (0.93). On difficult_task_b (4 tasks) the means range from 0.70 to 1.28. On ood_frontier, the two upstream screens read in both directions (4 tasks), the means range from 0.52 to 3.73.

### 5. Mean FDP met the 0.10 target for four of seven models, and pooled FDP did not

I turn each model's scores into split-conformal p-values against the non-hit scores of the 45 calibration screens. The Benjamini-Hochberg procedure then calls hits in each screen at a target false discovery rate of 0.10. A task with no calls counts as an FDP of 0. On the 2023 and ood_cell tasks, the mean FDP over tasks stays at or below 0.10 for four of the seven models in the diagnostics. They are Ridge and LightGBM (no calls on 2023, and 0.037 and 0.043 on ood_cell), the stacked hybrid (0.077 and 0.032) and the set ranker without ModDrop (0.096 and 0.064). The mean FDP exceeds 0.10 for the ModDrop set ranker (0.208 and 0.166), SUMMER kNN (0.290 and 0.277) and the simple hybrid (0.406 and 0.399).

Pooled over all calls on the 2023 tasks, the FDP is 0.864 to 0.963 for every model that made calls. About 4,400 of the ModDrop set ranker's 5,093 calls there are not hits. On ood_cell the pooled FDP ranges from 0.282 to 0.911. The non-hit scores of held-out screens can reach higher values than those of the calibration screens. For the simple hybrid, the 99.99th percentile of non-hit scores is 4.87 on the calibration screens, 6.11 on 2023 and 7.40 on ood_cell. For the ModDrop set ranker it is 6.61 on the calibration screens and 7.13 on 2023. It is lower than on the calibration screens for the stacked hybrid in both regimes and for Ridge on 2023. The numbers are in [§6](vcrispr/docs/ROUND5_DIAGNOSTICS.md#6-conformal-fdp-power--non-hit-extreme-tail-comparison-α--010).

### 6. Pooled AUPRC kept epoch 1 in all six runs, and within-task AUPRC kept epochs 2 to 11

AUPRC is the area under the precision-recall curve, computed as average precision. The set ranker trains for 28 epochs per seed, in two variants (with and without ModDrop) of 3 seeds each. In Round 5-A I chose checkpoints by AUPRC pooled over all genes of all tuning screens, and all six runs selected epoch 1. In Round 5-B I chose checkpoints by AUPRC computed within each task and averaged over tasks, and the runs selected epochs 2 to 11. I added the external gene features in the same round, so I cannot separate the effects of the two changes on held-out screens. The numbers are in [§7](vcrispr/docs/ROUND5_DIAGNOSTICS.md#7-set-ranker-seed--epoch-checkpointing-r4---r5-a---r5-b).

![Round 5 diagnostics: external gene features, checkpoint criterion, temporal OOD by round, and conformal FDP](vcrispr/docs/figures/fig6_round5_diagnostics_and_ablation.png)

*Figure 6. Round 5 diagnostics: external gene feature coverage (A), pooled vs. per-task validation AUPRC checkpointing (B), temporal OOD median EF@50 across rounds (C), and macro vs. pooled conformal FDP at target $\alpha = 0.10$ (D).*

### Earlier rounds

The diagnostics file also gives Round 4 and Round 5-A results. Round 5-A split the calibration set into the tuning and conformal screens described above. An earlier round (Round 3) reached a mean EF@50 of 9.78 for the stacked hybrid on ood_frontier with hand-written gene lists that were written after viewing the labels of the evaluation screens, and without them the result fell to 3.09 in Round 4. I disabled those lists in every stage (`VCRISPR_USE_CURATED_CARDS=0`).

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

Team 14 of the 2025 Ashby Prize hackathon was Mert Senkardesler, Hrishi Shah, Emine Senkardesler and Kavya Malika Puranam. Hrishi Shah set up the 2025 LLM baseline runs and wrote their prompts. His runs make up 10 rows of the leaderboard, the run IDs that start with `origin/Hrishi` or `origin/main`. Mert Senkardesler built version 2.

The benchmark task and the two upstream screens come from Virtual CRISPR by Steven Song and seven co-authors ([BioNLP at ACL 2025](https://aclanthology.org/2025.bionlp-1.30/), [code](https://github.com/Biohub/immune-llm-acl)). The screen data come from BioGRID-ORCS, and the external gene features come from DepMap, STRING, UniProt, NCBI and ESM-2. [NOTICE.md](NOTICE.md) lists each source with its reference and license.

## License

- The code is under the MIT License ([LICENSE](LICENSE)).
- The documentation and the figures are under CC BY 4.0 ([LICENSE-docs](LICENSE-docs)).
- Third-party data stay under their upstream terms, as listed in [NOTICE.md](NOTICE.md).
