# VirtualCRISPR v2

VirtualCRISPR is a hackathon project. It began as Team 14's entry in the 2025 Ashby Prize in Computational Science Hackathon, and I continued it in 2026 as version 2. Our team was Mert Senkardesler, Hrishi Shah, Emine Senkardesler and Kavya Malika Puranam.

A CRISPR screen switches off, switches on or turns down each gene in a pool of cells and measures which genes change a trait such as cell growth. The genes that the authors of a screen report as significant are its hits. Song et al. ([BioNLP at ACL 2025](https://aclanthology.org/2025.bionlp-1.30/), [code](https://github.com/Biohub/immune-llm-acl)) posed Virtual CRISPR as a test of whether a model can predict, gene by gene, whether a gene is a hit in a given screen.

## What we believed, and what we found

We came to the hackathon with one belief. General foundation models increasingly handle specialized biological tasks without task-specific training, and both model intelligence and the biological knowledge we can put into a prompt will keep growing and getting cheaper. So we asked whether a large language model, with the right prompt and in-context knowledge, could act as a CRISPR screen classifier. We prompted GPT-4o-mini, GPT-4.1-nano, GPT-4.1-mini, GPT-5-nano, GPT-5-mini and Grok-4-fast one gene at a time, and we measured their answers against the true hits rather than by one summary score.

The answers told us more about the models than about the screens. Most runs said "Yes" for almost every gene or for very few genes. Neutral answer words helped a little: with "Valid" and "Invalid" in place of "Yes" and "No", gpt-4o-mini moved from a Matthews correlation coefficient (MCC) of -0.025 to +0.136 on the simple task set. After the hackathon I re-scored our runs on a new ground truth built from BioGRID-ORCS. On the simple task set, where about 39 percent of genes are hits in every quartile of Entrez gene IDs, three of four zero-shot runs answered "Yes" less and less often for genes registered more recently. For GPT-4.1-mini the rate fell from 22.2 percent for the oldest quartile to 3.7 percent for the newest (Figure 1B). A model asked one gene at a time seems to answer from how well known a gene is, not from the screen.

That is why version 2 asks a different question. Instead of one gene at a time, a model receives the description of a screen it has not seen and ranks all genes of that screen at once, so that the hits come first. The learned models see text embeddings of the screen's phenotype, cell line and modality, and for each gene a text embedding of its summary. In the final round I added ESM-2 protein embeddings and DepMap and STRING gene features. We still believe that models will get better at this as they and the knowledge bases behind them grow. Version 2 is a benchmark to measure that.

![2025 single-gene LLM runs re-scored on the v2 ground truth](vcrispr/docs/figures/fig1_legacy_audit_and_fame_bias.png)

*Figure 1. The 2025 models, asked one gene at a time, said "Yes" to almost every gene or to very few, and they said "Yes" less often to newer genes although the true hit rate stays flat.* Subfigure A plots each run's true positive rate against its false positive rate on simple_v2, the simple task set of Song et al. The legend's 60 legacy rows are the 2025 runs on simple_v2. The dashed diagonal is chance (MCC of 0), and the dotted curves mark an MCC of 0.1, 0.2 and 0.3. Red dots at the top right are runs that said "Yes" to almost every gene, blue dots at the bottom left are GPT-5 and GPT-4.1 runs that said "Yes" to few genes, and the two green diamonds are the runs with neutral answer words. The green arrow shows gpt-4o-mini moving from the top right toward the curves of higher MCC when "Valid" and "Invalid" replace "Yes" and "No". Subfigure B gives the share of "Yes" answers in each quartile of Entrez gene IDs, from the oldest genes (Q1) to the newest (Q4), for four zero-shot runs. The black dashed line is the true hit rate. The three lower lines fall toward Q4, and gpt-4o-mini, at the top, says "Yes" to nearly every gene in every quartile. Subfigure C shows that the runs also contradict themselves. On difficult_task_b, which asks about each gene in both directions of effect, up to 96 percent of genes were called a hit for both an increase and a decrease of the same trait. The x-axis label ATR is this share. CSFC in the row labels is a consistency score from the report and can be ignored here. The version 2 models score the two directions as exact opposites, so their share is zero by construction.

## Version 2

Version 2 (`vcrispr`) is a Python package and that benchmark. I built it from 1,984 screens over 46,846 human and mouse protein-coding genes: the 1,982 BioGRID-ORCS screens and the 2 screens of Song et al., which I call the upstream screens. I hold out screens by publication year (ood_temporal_2023), by cell line (ood_cell) and by CRISPR modality (ood_modality), plus a fourth regime with the 2 screens of Song et al. (ood_frontier). Screens from the same paper never appear in two splits. In the year, cell-line and modality regimes, hits are 1.8 to 3.3 percent of the genes. The final round compares 8 models on 123 held-out tasks in these four regimes and on two small task sets from Song et al.

The result so far is modest. I score each ranking by EF@50, which says how many times more hits than a random ranking a model places among its 50 top-ranked genes. On the 2023 screens every learned ranker has a higher mean EF@50 than a Ridge baseline, a linear model fit on the same features as the neural models (4.68 to 7.30 against 4.16). But no model has a median above 2.46 in the three main regimes, and only 2 of 164 paired tests stay below 0.05 after a Holm correction, which adjusts each p-value for the number of tests run together. One of these two is a model beating Ridge, on knockout screens, which switch genes off. The other compares one model between two rounds. On activation and interference screens, which switch genes on or turn them down, no model is clearly better than chance.

The full write-up is the [report (PDF)](vcrispr/docs/VIRTUALCRISPR_COMPLETE_REPORT.pdf), also available as [Markdown](vcrispr/docs/VIRTUALCRISPR_COMPLETE_REPORT.md). The [slides](vcrispr/docs/VIRTUALCRISPR_V2_PRESENTATION.pdf) summarize it. All tables behind the findings below are in [ROUND5_DIAGNOSTICS.md](vcrispr/docs/ROUND5_DIAGNOSTICS.md), and install and pipeline details are in [vcrispr/README.md](vcrispr/README.md).

## Findings

All findings use the final round of version 2. The terms below are used throughout.

- **Task**: one screen in one direction of effect, that is, the hits with a positive effect on the measured trait or those with a negative effect. One screen can give two tasks.
- **EF@50** (enrichment factor at 50): the hit rate in a model's top 50 genes divided by the screen's base hit rate. A random ranking scores 1 on average.
- **Modalities**: knockout screens switch a gene off, activation screens switch it on, and interference screens turn it down.
- **Regimes**: the prefix ood means out of distribution. ood_temporal_2023 holds the screens from 2023. ood_cell holds screens from 2022 on in cell lines that no training screen uses. ood_modality holds CRISPR activation and interference screens from 2022 on, plus the 2 upstream screens. ood_frontier holds the 2 upstream screens. simple_v2 and difficult_task_b are the two small task sets of Song et al.
- **Models**: the **hit prior** scores each gene by its hit record in the training screens of the same modality. **Ridge** is the linear baseline described above. **LightGBM** is a gradient-boosted tree ranker. **SUMMER kNN** scores genes from the training screens nearest to the new screen. The **set ranker** is a neural network that scores all genes of a screen together, and it comes with and without ModDrop. The **stacked hybrid** combines the scores of the other models with fitted weights and then applies Platt scaling, a logistic regression that turns the combined score into a probability. The **simple hybrid** is a weighted sum of the ModDrop set ranker and SUMMER kNN scores, each standardized within the task.
- **ModDrop** (modality dropout): in training, the set ranker hides a gene's text embeddings at random, with a base probability of 0.40.
- **FDP** (false discovery proportion): the fraction of genes called as hits that are not hits.
- **p-values**: paired two-sided Wilcoxon signed-rank tests across tasks. The diagnostics file gives each nominal p and a Holm-adjusted p over all 164 paired tests in the file. It counts a difference only when the Holm-adjusted p is below 0.05, and so does this README.

I train every model on screens published up to 2021. I split a calibration set of 106 screens from 2022 by paper into 61 screens for tuning and 45 screens for conformal calibration. No held-out result is computed on these screens. The table gives the final round (Round 5-B) as mean EF@50 ± standard error over tasks, with the median in parentheses.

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

*Figure 2. The learned rankers have higher mean EF@50 than Ridge on the 2023 screens, but their medians stay low in every regime and sit near 1 on the modality shift.* The subfigure titles use plain names for the regimes. Temporal OOD is ood_temporal_2023, unseen cell lines is ood_cell, modality shift is ood_modality and frontier is ood_frontier. Subfigures A to C repeat the comparison at every cutoff K up to 250 top-ranked genes, and show that on the 2023 screens (A) every learned ranker stays above Ridge from K = 50 (vertical dashed line) to K = 250. The gray dashed curve is the hit prior, and the dotted horizontal line marks 1, the score of a random ranking. The spike in B at K = 20 is the single-hit task of Finding 3. Subfigures D to F give EF@50 itself. Each bar is a model's mean, the error bar is one standard error, and the star is the median over tasks. Subfigure D shows the 2023 screens and the modality shift, subfigure E shows the unseen cell lines with each mean and median shown above its bar, and subfigure F shows the frontier screens and simple_v2. In the legend, Kronecker ridge is Ridge and Hybrid fusion is the stacked hybrid.

### 1. On 2023 screens the learned rankers beat Ridge on average, but no single comparison is reliable

Every learned ranker has a higher mean EF@50 than Ridge on the 2023 screens, but no paired test between two models survives the Holm correction (Figure 2A and 2D). On the 60 tasks from 2023, Ridge has a mean EF@50 of 4.16 and a median of 0.36. The set ranker without ModDrop has the highest mean, 7.30, and the simple hybrid has the highest median, 2.46. Against Ridge, the simple hybrid wins on 28 tasks, ties on 22 and loses on 10. None of the 47 paired model comparisons of [§3](vcrispr/docs/ROUND5_DIAGNOSTICS.md#3-paired-between-model-comparisons-in-r5-b-ef50) stays below 0.05 after the Holm correction. The smallest adjusted p is 0.468, for the simple hybrid against Ridge on 2023.

### 2. The one gain over Ridge that survives the Holm correction is on knockout screens

The simple hybrid beats Ridge on knockout screens, and this is the only comparison with Ridge that survives the Holm correction. [§5 of the diagnostics](vcrispr/docs/ROUND5_DIAGNOSTICS.md#5-ridge-vs-neural-ef50-gap-by-stratum-r5-b) splits the 123 unique tasks of the four held-out regimes by modality and by similarity to the nearest training screen. Part of this set is ood_cell, where Ridge was not retuned (Finding 3).

On the 92 knockout tasks, the simple hybrid has a mean EF@50 of 5.44 against 3.65 for Ridge, with 43 wins, 34 ties and 15 losses (adjusted p = 0.0496). The learned rankers come closest to a second reliable gain on the screens least like any training screen. On those 41 tasks the ModDrop set ranker has 2.97 and the simple hybrid has 3.06, against 1.21 for Ridge, with adjusted p of 0.0795 and 0.0866.

### 3. On ood_cell, the best mean comes from one task, and Ridge is weaker than in Round 5-A

The high ood_cell mean of the set ranker without ModDrop rests on a single task, and the Ridge it is compared with lost most of its score between Round 5-A and Round 5-B (Figure 2E and Figure 3). On ood_cell, the set ranker without ModDrop has a mean EF@50 of 11.15. One of the 55 tasks has a single hit, and placing that hit in the top 50 gives an EF@50 of about 350. Without that task the mean falls to 4.85, and the median is 1.61.

The Ridge mean on ood_cell fell from 11.76 in Round 5-A to 1.93 in Round 5-B, and from 5.48 to 1.96 without the single-hit task. That Round 5-A value of 5.48 is higher than the mean of every Round 5-B model without the task, the highest of which is 4.85. In Round 5-B I added external gene features to the Ridge inputs but kept the Ridge penalty fixed (`l2_reg` of 2200 and 3000 in `vcrispr/models/baselines.py`). The wins over Ridge on ood_cell are therefore wins over a baseline whose penalty was not retuned for the new features. The numbers are in [§2A](vcrispr/docs/ROUND5_DIAGNOSTICS.md#2a-paired-comparison-r5-b-external-priors--task-ap-ckpt-vs-r5-a-ef50) and [§4](vcrispr/docs/ROUND5_DIAGNOSTICS.md#4-ood_cell-single-hit-n_pos--1-sensitivity-ef50).

![Round 3 to Round 4 corrections and unseen-cell EF@50 by round](vcrispr/docs/figures/fig5_integrity_audit_and_moddrop.png)

*Figure 3. On ood_cell, one single-hit task sets the high mean of the set ranker without ModDrop, and the Ridge mean falls sharply from Round 5-A to Round 5-B.* Subfigure B gives the mean EF@50 on the unseen cell lines (ood_cell) in each round. Each group of bars is one round, and its three bars are the ModDrop set ranker, the set ranker without ModDrop and Ridge, which the legend calls Kronecker ridge. The last group repeats Round 5-B without the single-hit task, and there the bar of the set ranker without ModDrop falls from 11.1 to 4.9. The earlier groups still include that task. The box lists which bars it lifts, among them both Ridge bars of 11.8; without the task the Round 5-A Ridge mean is 5.48. Subfigure A shows the corrections between Round 3 and Round 4, described under "Earlier rounds". Its top row is the removal of the hand-written gene lists, where hybrid fusion is the stacked hybrid.

### 4. No model is clearly better than chance on activation and interference screens

On screens that switch genes on or turn them down, the median EF@50 lies close to 1 for every model, the score of a random ranking (Figure 2D, right group). Of the 33 ood_modality tasks, 31 come from activation or interference screens. The medians on ood_modality lie between 0.75 and 1.03 for all models with a median. The set rankers have means of 4.32 and 4.41, far above their medians of 0.75 and 0.98, so a few tasks carry their means. The four tests against Ridge all have an adjusted p of 1.

The small task sets of Song et al. give a similar picture (Figure 2F). On simple_v2 (5 tasks) the means lie between 0.85 and 1.14, and on difficult_task_b (4 tasks) between 0.70 and 1.28. On ood_frontier, the two upstream screens read in both directions (4 tasks), they lie between 0.52 and 3.73.

### 5. Most hits called on the 2023 screens are not hits

When the models call hits at a target false discovery rate of 0.10, most calls pooled over the 2023 tasks are not hits, although the FDP averaged over tasks looks acceptable for some models (Figure 4D). The mean FDP averages the FDP of each task, and the pooled FDP counts all calls of all tasks together.

I turn each model's scores into split-conformal p-values against the non-hit scores of the 45 calibration screens. The Benjamini-Hochberg procedure then calls hits in each screen at a target false discovery rate of 0.10. A task with no calls counts as an FDP of 0. On the 2023 and ood_cell tasks, the mean FDP over tasks stays at or below 0.10 for four of the seven models in the diagnostics, two of which made no calls on the 2023 screens. They are Ridge and LightGBM (no calls on 2023, and 0.037 and 0.043 on ood_cell), the stacked hybrid (0.077 and 0.032) and the set ranker without ModDrop (0.096 and 0.064). The mean FDP exceeds 0.10 for the ModDrop set ranker (0.208 and 0.166), SUMMER kNN (0.290 and 0.277) and the simple hybrid (0.406 and 0.399).

Pooled over all calls on the 2023 tasks, the FDP is 0.864 to 0.963 for every model that made calls. About 4,400 of the ModDrop set ranker's 5,093 calls there are not hits. On ood_cell the pooled FDP ranges from 0.282 to 0.911. The numbers are in [§6](vcrispr/docs/ROUND5_DIAGNOSTICS.md#6-conformal-fdp-power--non-hit-extreme-tail-comparison-α--010).

![Round 5 diagnostics: external gene features, checkpoint criterion, temporal OOD by round, and conformal FDP](vcrispr/docs/figures/fig6_round5_diagnostics_and_ablation.png)

*Figure 4. Most hits called on the 2023 screens are not hits (D). Subfigures A to C document changes between rounds.* Subfigure D gives the FDP of each model's calls on the 2023 screens. The blue bar is the mean FDP over tasks (the legend's macro FDP), the red bar is the pooled FDP over all calls, and the dashed line is the 0.10 target. Ridge and LightGBM made no calls there, and LightGBM is not drawn. The box can be skipped. Subfigure A gives the share of genes that each external feature source covers. Subfigure B shows how the checkpoint of the set ranker was chosen, described under "Earlier rounds". Subfigure C shows that the median EF@50 on the 2023 screens stayed below 2.5 in every round. In the legends, Kronecker ridge is Ridge and Hybrid fusion is the stacked hybrid.

### Earlier rounds

In Round 3, the stacked hybrid reached a mean EF@50 of 9.78 on ood_frontier with hand-written gene lists that were written after viewing the labels of the evaluation screens. Without these lists the result fell to 3.09 in Round 4 (Figure 3A, top row). I disabled the lists in every stage (`VCRISPR_USE_CURATED_CARDS=0`).

The set ranker trains for 28 epochs, and I keep the epoch with the best AUPRC (area under the precision-recall curve) on the tuning screens. In Round 5-A I pooled all genes of all tuning screens, and all six runs kept epoch 1. In Round 5-B I computed AUPRC within each task, and the runs kept epochs 2 to 11 (Figure 4B). I added the external gene features in the same round, so I cannot separate the effects of the two changes ([§7](vcrispr/docs/ROUND5_DIAGNOSTICS.md#7-set-ranker-seed--epoch-checkpointing-r4---r5-a---r5-b)).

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
