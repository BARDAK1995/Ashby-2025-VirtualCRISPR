# VirtualCRISPR v2: Re-Scoring the 2025 Single-Gene LLM Runs and a Round 5 Benchmark of Gene Ranking Models

**Corpus splits, GPU-resident data store, and Round 5 evaluation in `VirtualCRISPR v2`**

> **Mert Senkardesler, Hrishi Shah, Emine Senkardesler, and Kavya Malika Puranam (Ashby-CRISPR-2025 Team 14)** · **Round 5 Report** · **November 2026**
>
> *Compiled PDF:* [`VIRTUALCRISPR_COMPLETE_REPORT.pdf`](VIRTUALCRISPR_COMPLETE_REPORT.pdf) · *LaTeX source:* [`VIRTUALCRISPR_COMPLETE_REPORT.tex`](VIRTUALCRISPR_COMPLETE_REPORT.tex) · *Round 5 diagnostics:* [`ROUND5_DIAGNOSTICS.md`](ROUND5_DIAGNOSTICS.md)

---

## Summary

Functional genetic perturbation screens measure how knocking out, activating or inhibiting each of about 20,000 genes changes a cellular phenotype. Predicting the gene ranking of a screen *in silico* could help choose wet-lab libraries before an assay is run. Evaluations of such predictions are sensitive to three problems. Screens from one study can fall into both training and test data. Scoring code can have bugs. Single-gene prompts give an LLM no genome-wide context.

This report covers the work through **Round 5**. Round 5-A changed the calibration split, added `Simple Hybrid` and changed checkpoint selection. Round 5-B added external gene features. The Stage-2 LLM reranker was tested offline only.

1. **The 2025 runs.** Our 2025 hackathon pipeline had three bugs of its own (Section 1 table). Re-scored on the v2 ground truth, the 2025 single-gene LLM runs show three patterns (Figure 1). Most runs answered `"Yes"` for almost every gene or for few genes. For four 0-shot runs, the `"Yes"` rate falls from the oldest to the newest Entrez-ID quartile while the true hit rate stays near 39%. For `gpt-4.1-mini` it falls from 22.2% to 3.7%, about 6 times. On `difficult_task_b`, `gpt-4o-mini` (0-shot, 4 tasks) answered `"Yes"` for both directions on 93.1% of genes.
2. **The v2 corpus and data store.** We organize **1,984 BioGRID-ORCS screens** into PMID-separated splits with 26.25M training observations. The ground-truth file holds 3,319,206 unique gene-screen pairs in 236 tasks. Of these, 1,772,041 pairs and 111 tasks belong to the `cal_2022` calibration block, and the rest feed six evaluation regimes. The observations fit in a CSR store of **225 MiB**. In Round 5-B the store with the external gene features occupies **1,053.9 MiB** of GPU memory, and training peaks at 3,457 MiB (3.38 GiB) on one RTX 4070 Ti. One ModDrop epoch takes **5.18 s**, scoring all 3.32M pairs takes **6.22 s**, and the whole Round 5-B run takes 1,419.4 s (23.7 min).
3. **Round 5-A and Round 5-B changes and results.** We split `cal_2022` into PMID-disjoint `cal_fit` (61 screens) and `cal_conf` (45 screens). We added `Simple Hybrid`, a non-negative rank blend of the ModDrop set ranker and `SUMMER kNN`. We changed checkpoint selection from pooled AUPRC to the mean AUPRC within tasks. We added **ESM-2** (38,719 genes), **DepMap** (33,413, OOD lines excluded) and **STRING v11.5** (30,197, ≤ 2021-12-31) gene features. In Round 5-B the set rankers and `Simple Hybrid` have higher EF@50 than Kronecker Ridge on most held-out regimes. On temporal shift, for example, the median EF@50 is 2.46 for `Simple Hybrid` and 0.36 for Ridge. Most of these differences are not significant. We adjust all 164 paired Wilcoxon tests in `ROUND5_DIAGNOSTICS.md` by Holm's method. After this adjustment, one model-versus-Ridge difference stays below 0.05, `Simple Hybrid` on the 92 knockout tasks (Holm-adjusted `p = 0.0496`). On `ood_cell` the Ridge baseline fell from 11.76 in Round 5-A to 1.93 in Round 5-B because its ℓ2 penalty was left fixed when the external features were added. Gains over Ridge on `ood_cell` therefore partly reflect a weaker baseline.
4. **Stage-2 LLM reranker (offline test).** An offline mock run of [`run_llm_stage2.py`](../agents/run_llm_stage2.py) over 13,724 Top-200 pilot rows (54,248 calls) gave exactly antisymmetric scores (`max_abs_sum = 0.0`) at no API cost. The CLI estimates cost and flags possible contamination before a live run. No live API run has been made.

---

## 1. The 2025 Pipeline and Its Single-Gene LLM Runs

During our 2025 hackathon, Team 14 ran LLM evaluations of the *Virtual CRISPR* task (Song et al., ACL BioNLP 2025) with `gpt-4o-mini`, `gpt-4.1`, `gpt-5` and `grok-4-fast`, and neural MLP runs. Our own 2025 pipeline had three bugs. These are the 2025 team's own bugs.

| Bug | Finding and consequence |
|---|---|
| **1. Hit-only evaluation files** | Scripts of 26 October evaluated files that held only hits (`n_neg = 0`). This gave `FPR = 0` and `F1 = 0.985` by construction. A script of 29 October computed an F1 value from TPR and 1 − FPR, which is not F1. |
| **2. Unmerged branches** | The branches `Mert` (13 commits) and `origin/Hrishi` (33 commits) were never merged, so their prompt sets and evaluation fixes stayed separate. |
| **3. Python-dictionary loader** | Loading the BioGRID screens as nested Python dictionaries used **22,442 MB** (21,402 MiB) of host memory (Figure 3A). |

We re-scored the 2025 LLM runs on the v2 ground truth. Figure 1 shows three patterns of single-gene prompting.

- **Most runs answer `"Yes"` almost always or rarely.** Figure 1A shows the 60 legacy leaderboard rows of `simple_v2`. Nineteen rows have FPR ≥ 0.70 and answer `"Yes"` for 90.5% to 100.0% of genes. Thirty-one `gpt-5` and `gpt-4.1` rows have FPR < 0.25 and answer `"Yes"` for 5.0% to 18.7% of genes. Two rows replace `"Yes"/"No"` with neutral answer words (`"Valid"/"Invalid"` and `"Apple"/"Banana"`) on `gpt-4o-mini`. With `"Valid"/"Invalid"`, FPR falls from 0.97 to 0.36 and MCC rises from −0.02 to +0.14.
- **The `"Yes"` rate falls with Entrez ID.** We split the `simple_v2` genes into Entrez-ID quartiles, from Q1 (oldest IDs) to Q4 (newest IDs). Entrez Gene IDs are assigned in order of registration, so the quartile is a proxy for when a gene was registered. The true hit rate is nearly flat (39.5% in Q1, 37.8% in Q4). For four 0-shot runs from one harness and one prompt, the `"Yes"` rate falls from Q1 to Q4. It falls from 22.2% to 3.7% for `gpt-4.1-mini`, from 11.8% to 2.0% for `gpt-5-mini` and from 13.5% to 4.0% for `gpt-5-nano`. It stays near 95% for `gpt-4o-mini` (98.0% to 94.9%).
- **`"Yes"` in both directions.** `difficult_task_b` pairs each screen with its inverse direction. On it, `gpt-4o-mini` (0-shot, 4 tasks) answered `"Yes"` for both +1 and −1 on **93.1%** of genes (`CSFC = −0.39`), and `grok-4-fast` (0-shot, 4 tasks) did so on 76.9%. The rate is 7.7% for `gpt-5-mini` and 1.9% for `gpt-5-nano`. The v2 models score both directions antisymmetrically, so their rate (ATR) is zero by construction.

![Figure 1. 2025 single-gene LLM runs, re-scored on the v2 ground truth](figures/fig1_legacy_audit_and_fame_bias.png)

---

## 2. `VirtualCRISPR v2`: Corpus, Set Ranking and GPU Data Store

### 2.1 Corpus Splits, Calibration Split and Continuous Targets

The corpus holds **1,984 BioGRID-ORCS screens** (1,890 knockout, 55 CRISPRa, 28 CRISPRi, 11 other perturbations). They were published from 2014 to 2024, and one screen carries the year 1970.
- **PMID separation.** Screens that share a PMID with any `cal_2022` or held-out OOD screen move into `quarantined_sibling` (70 screens) or `quarantined_aux` (23 screens). This leaves **1,664** primary training screens. With 33 auxiliary-species screens they give **1,908** directional training tasks and 26,248,192 observations, of which 25,457,546 are mapped. It also leaves **106** `cal_2022` screens (111 tasks) and **88** held-out OOD test screens.
- **PMID-disjoint calibration split (Round 5-A).** Round 4 used the full `cal_2022` block (1,772,041 rows) both to tune stacking and Platt calibration and to draw the conformal non-hit nulls. Round 5 splits `cal_2022` into two PMID-disjoint subsets. `cal_fit` (61 screens, 55 tasks, 880,678 rows) fits hyperparameters and ensemble weights. `cal_conf` (45 screens, 56 tasks, 891,363 rows, 847,812 of them non-hits) is used only for conformal null calibration.
- **Base-name cell deduplication.** Cell-line names are reduced to a base name by stripping clone and treatment suffixes (for example `-KO` and `-Cas9`). `ood_cell` (55 tasks, 727,771 rows) therefore holds only cell lines whose base name does not occur in training.
- **Signed rank-Gauss target and scale.** Raw readouts are transformed into a within-screen signed rank-Gauss target $z_{s,g}$. Over all splits, `ground_truth.parquet` holds **3,319,206 unique gene-screen pairs** in **236 unique tasks**. These include the 1,772,041 pairs and 111 tasks of `cal_2022`. Because a task can belong to more than one regime, the six evaluation regimes together count **1,950,146 pairs**.

![Figure 2. VirtualCRISPR-Bench v2 corpus splits and evaluation regimes](figures/fig2_corpus_and_split_hygiene.png)

### 2.2 Changes Across Round 4, Round 5-A, Round 5-B and the Offline Stage-2 Test

Kronecker Ridge (`b1`) keeps its ℓ2 penalty fixed at 2,200 for the effect head and 3,000 for the activity head in all rounds. Only its activity weight β is selected on `cal_fit`. `Simple Hybrid` is a non-negative rank blend of ModDrop and `SUMMER kNN`, fitted on `cal_fit` (R5-A weights 0.90 / 0.10, mean task AP 0.0515; R5-B weights 0.60 / 0.40, mean task AP 0.0664). Modality dropout in the set ranker uses a base rate of 0.40, which becomes 0.52 for genes in quartiles 1 and 2 of the gene catalog column `fame_quartile` and 0.28 for quartiles 3 and 4 (`models/set_ranker.py`).

| Component | Round 5 status | Detail |
|---|---|---|
| GPU CSR data store | **In use (R4 to R5-B)** | **225 MiB** of CSR observations; **1,053.9 MiB** store in GPU memory with the R5-B external tables, on an RTX 4070 Ti. |
| Set ranker (3+3 seeds) | **In use (R5-B)** | **8.75M** parameters, antisymmetric gate (`CSFC = 1.000, ATR = 0.000`), EMA and top-3 checkpoint averaging, AMP, **28 epochs per seed** (`42, 1337, 2026`). |
| Calibration split | **Changed (R5-A)** | PMID-disjoint `cal_fit` (61 screens) and `cal_conf` (45 screens); `Simple Hybrid` added, fitted on `cal_fit`. |
| Checkpoint criterion | **Changed (R5-B)** | Pooled `cal_fit` AUPRC (best epoch 1 in all six R5-A runs) replaced by the mean AUPRC within tasks. |
| External gene features | **In use (R5-B)** | **ESM-2** (38,719 genes; 94% of human and 74% of mouse catalog genes), **DepMap** (33,413, 32 OOD lines excluded), **STRING v11.5** (30,197, ≤ 2021-12-31). |
| Stage-2 LLM reranker | **Offline only** | `run_llm_stage2.py` mock run (54,248 calls, `max_abs_sum = 0.0`, no API cost); no live API run. |

### 2.3 GPU-Resident Data Store and Round 5-B Run Time

All 1,984 screens are packed into contiguous CSR buffers of 225 MiB. The 2025 loader used 21,402 MiB of host memory. That loader came from other code with other data and is a reference, not a like-for-like comparison. In Round 5-B the store with the external features occupies 1,053.9 MiB of GPU memory and is copied to the GPU in 0.59 s. Training peaks at 3,457 MiB of the 12,288 MiB on the RTX 4070 Ti. One ModDrop epoch takes 5.18 s, and scoring all 3.32M pairs takes 6.22 s. The whole Round 5-B run takes 1,419.4 s (23.7 min) on this one GPU.

![Figure 3. Round 5-B memory and run time on an RTX 4070 Ti](figures/fig3_systems_speed_and_memory.png)

*Figure 3.* Hatched bars come from the 2025 code, with another model, other data and other hardware. They are references, not like-for-like comparisons. The 2025 loader memory, 22,442 MB (21,402 MiB), was measured in 2025 with the 2025 loader and is stored as a constant in `vcrispr/engine/tensor_store.py`. The 2025 values of 143.4 s (B) and 468 s (C) come from the 2025 team's run log and cannot be reproduced from this repository. The 12,288 MiB limit is the NVIDIA specification of the RTX 4070 Ti.

---

## 3. Corrections From Round 3 to Round 5

1. **Round 3 to Round 4 corrections.** The Round 3 `ood_frontier` models used curated gene lists. These lists were written after the labels had been viewed, so they carried label information into the predictions, and the Round 3 frontier numbers were inflated. Removing them dropped EF@50 of hybrid fusion from 9.78 to 3.09 and of `SUMMER kNN` from 6.94 to 0.63. Base-name cell deduplication reduced `ood_cell` from 78 to 55 tasks, and EF@50 of hybrid fusion fell from 20.68 to 12.58. With 200 boosting rounds in place of one, LightGBM (`b2`) rose from 2.89 to 4.79 on temporal OOD. ModDrop and No-ModDrop were each run as 3-seed ensembles in place of single-seed ablations.
2. **Checkpoint selection by pooled AUPRC (R5-A to R5-B).** In Round 5-A the best epoch was epoch 1 in all six neural runs. Pooled AUPRC on `cal_fit` falls from about 0.10 at epoch 1 to about 0.005 by epoch 3, while the mean AUPRC within tasks keeps rising until epoch 4 to 11 (Figure 6B). A likely cause is that the score offsets of different screens drift apart during training. That harms a ranking pooled across screens, but not the ranking within a screen. Round 5-B selects checkpoints by the mean AUPRC within tasks, and the ModDrop best epochs became 11, 4 and 5. The R5-B seed spreads are 0.031 (ModDrop) and 0.025 (No-ModDrop). They are measured on a different metric than the Round 4 spread of 0.241 (pooled `cal_2022` AUPRC), so the two cannot be compared directly.
3. **One single-hit task on `ood_cell`.** One of the 55 tasks has a single hit (`n_pos == 1`). Excluding it lowers the R5-A Ridge mean EF@50 from 11.76 to 5.48 and the R5-B `No-ModDrop` mean from 11.15 to 4.85. The medians change little (`Simple Hybrid` **1.80**, `ModDrop` **1.64**, Ridge **1.07**). Separately, Ridge on `ood_cell` fell from 11.76 in R5-A to 1.93 in R5-B (nominal `p = 0.048`, Holm-adjusted `p = 1`). Its ℓ2 penalty was left fixed when the external features were added, which most likely explains the fall.

![Figure 4. Round 3 to Round 4 corrections and unseen-cell EF@50 by round](figures/fig5_integrity_audit_and_moddrop.png)

---

## 4. Round 5-B Results and Diagnostics

### 4.1 Round 5-B Results on the Six Evaluation Regimes

The best EF@50 per regime is in bold. FDR target α = 0.10. n.d. means no discoveries, so the FDP is undefined. n.a. means not reported.

| Regime (Tasks) | Model | EF@50 Mean±SEM | Med | EF@100 | AUPRC-Lift | Macro FDP | Pooled FDP | CSFC | ATR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ood_temporal_2023` (60) | Set Ranker No-ModDrop | **7.30 ± 2.42** | 1.40 | **6.70** | 7.42 | 0.096 | 0.869 | 1.000 | 0.000 |
| `ood_temporal_2023` (60) | Set Ranker ModDrop 0.4 | 6.85 ± 2.16 | 1.67 | 5.27 | 5.09 | 0.208 | 0.864 | 1.000 | 0.000 |
| `ood_temporal_2023` (60) | Simple Hybrid (ModDrop+kNN) | 6.27 ± 1.79 | **2.46** | 5.70 | **8.63** | 0.406 | 0.963 | 1.000 | 0.000 |
| `ood_temporal_2023` (60) | Platt Hybrid Fusion | 5.76 ± 2.13 | 1.55 | 4.18 | 4.21 | 0.077 | 0.875 | 1.000 | 0.000 |
| `ood_temporal_2023` (60) | SUMMER kNN Retrieval | 4.95 ± 1.45 | 1.90 | 3.55 | 5.93 | 0.290 | 0.880 | 1.000 | 0.000 |
| `ood_temporal_2023` (60) | LightGBM Ranker (`b2`) | 4.68 ± 2.08 | 0.61 | 3.62 | 3.63 | n.d. | n.d. | 1.000 | 0.000 |
| `ood_temporal_2023` (60) | Kronecker Ridge (`b1`) | 4.16 ± 1.48 | 0.36 | 3.07 | 2.82 | n.d. | n.d. | 1.000 | 0.000 |
| `ood_temporal_2023` (60) | Empirical Hit Prior (`b0`) | 2.66 ± 0.86 | 0.00 | 2.08 | 2.40 | 0.017 | n.d. | 1.000 | 0.000 |
| `ood_cell` (55) | Set Ranker No-ModDrop | **11.15 ± 6.52** | 1.64 | **6.79** | **29.70** | 0.064 | 0.282 | 1.000 | 0.000 |
| `ood_cell` (55) | Platt Hybrid Fusion | 3.66 ± 1.56 | 1.63 | 3.24 | 5.86 | 0.032 | 0.385 | 1.000 | 0.000 |
| `ood_cell` (55) | LightGBM Ranker (`b2`) | 3.65 ± 1.57 | 1.32 | 6.42 | 9.13 | 0.043 | 0.676 | 1.000 | 0.000 |
| `ood_cell` (55) | Set Ranker ModDrop 0.4 | 3.02 ± 0.50 | 1.64 | 2.46 | 2.78 | 0.166 | 0.822 | 1.000 | 0.000 |
| `ood_cell` (55) | Simple Hybrid (ModDrop+kNN) | 2.93 ± 0.48 | **1.80** | 2.58 | 2.77 | 0.399 | 0.889 | 1.000 | 0.000 |
| `ood_cell` (55) | SUMMER kNN Retrieval | 2.19 ± 0.37 | 1.36 | 1.87 | 2.13 | 0.277 | 0.911 | 1.000 | 0.000 |
| `ood_cell` (55) | Kronecker Ridge (`b1`) | 1.93 ± 0.45 | 1.07 | 2.47 | 3.40 | 0.037 | 0.690 | 1.000 | 0.000 |
| `ood_cell` (55) | Empirical Hit Prior (`b0`) | 1.32 ± 0.24 | 0.61 | 1.03 | 2.48 | 0.018 | n.d. | 1.000 | 0.000 |
| `ood_modality` (33) | Set Ranker No-ModDrop | **4.41 ± 2.31** | 0.98 | 3.03 | **43.50** | n.d. | n.d. | 1.000 | 0.000 |
| `ood_modality` (33) | Set Ranker ModDrop 0.4 | 4.32 ± 2.31 | 0.75 | **3.04** | 5.27 | n.d. | n.d. | 1.000 | 0.000 |
| `ood_modality` (33) | SUMMER kNN Retrieval | 2.35 ± 0.71 | 1.02 | 1.70 | 1.52 | 0.295 | 0.918 | 1.000 | 0.000 |
| `ood_modality` (33) | Empirical Hit Prior (`b0`) | 1.66 ± 0.37 | **1.09** | 1.27 | 1.66 | n.d. | n.d. | 1.000 | 0.000 |
| `ood_modality` (33) | Kronecker Ridge (`b1`) | 1.55 ± 0.37 | 0.88 | 1.40 | 1.85 | n.d. | n.d. | 1.000 | 0.000 |
| `ood_modality` (33) | LightGBM Ranker (`b2`) | 1.49 ± 0.34 | 0.98 | 1.18 | 1.92 | 0.060 | 0.999 | 1.000 | 0.000 |
| `ood_modality` (33) | Platt Hybrid Fusion | 1.48 ± 0.35 | 0.98 | 1.58 | 1.36 | 0.030 | 1.000 | 1.000 | 0.000 |
| `ood_modality` (33) | Simple Hybrid (ModDrop+kNN) | 1.34 ± 0.32 | 1.03 | 2.97 | 2.78 | 0.152 | 1.000 | 1.000 | 0.000 |
| `ood_frontier` (4) | Set Ranker No-ModDrop | **3.73 ± 1.86** | 1.97 | **2.83** | 2.37 | 0.188 | 0.750 | 1.000 | 0.000 |
| `ood_frontier` (4) | Set Ranker ModDrop 0.4 | 2.83 ± 0.70 | **2.63** | 2.62 | **2.53** | n.d. | n.d. | 1.000 | 0.000 |
| `ood_frontier` (4) | Empirical Hit Prior (`b0`) | 1.71 ± 1.01 | 1.10 | 2.43 | 2.02 | n.d. | n.d. | 1.000 | 0.000 |
| `ood_frontier` (4) | Simple Hybrid (ModDrop+kNN) | 1.60 ± 0.67 | 1.64 | 1.42 | 1.57 | n.d. | n.d. | 1.000 | 0.000 |
| `ood_frontier` (4) | Ridge (`b1`) / LGBM (`b2`) | 0.70 ± 0.24 | 0.87 | 1.38/1.91 | 2.50/2.57 | 0.244 | 0.977/0.974 | 1.000 | 0.000 |
| `difficult_task_b` (4) | Set Ranker ModDrop 0.4 | **1.28 ± 0.34** | 1.00 | **1.13** | **2.06** | n.d. | n.d. | 1.000 | 0.000 |
| `simple_v2` (5) | All R5-B Models | 0.85 to 1.14 | 0.84 to 1.07 | 0.98 to 1.05 | 1.02 to 1.14 | n.a. | n.a. | 1.000 | 0.000 |
| `cal_2022` *(Ref, 106 sc)* | Simple / Platt / ModDrop | 25.36 / 19.67 / 17.39 | 7.49/7.30/5.67 | 16.1/15.1/11.8 | 100.3/15.3/91.6 | 0.054/0.042/0.088 | 0.786/0.322/0.665 | 1.000 | 0.000 |

![Figure 5. Round 5-B enrichment of eight models on five evaluation regimes](figures/fig4_round5_ood_benchmark.png)

### 4.2 Paired Tests, Gap Strata and Conformal Tail Diagnostics

Every p-value here is the two-sided Wilcoxon signed-rank p from `ROUND5_DIAGNOSTICS.md`. We give it with its Holm-adjusted value over the 164 paired tests in that file, and we call a difference significant only when the Holm-adjusted p is below 0.05.

- **Set rankers and `Simple Hybrid` against Ridge.** On `ood_temporal_2023`, `Simple Hybrid` (`W/T/L = 28/22/10`, nominal `p = 0.003`, Holm-adjusted `p = 0.468`), `ModDrop 0.4` (27/19/14, nominal `p = 0.021`, Holm-adjusted `p = 1`) and `No-ModDrop` (22/24/14, nominal `p = 0.028`, Holm-adjusted `p = 1`) have higher EF@50 than Kronecker Ridge, but none of these differences is significant after adjustment. Across the 123 unique OOD tasks, the differences are largest on low-similarity screens (`sim_T1_low`, `n = 41`; median `ModDrop` 2.97 and `Simple Hybrid` 3.06 against 1.21; Holm-adjusted `p = 0.0795` and `0.0866`) and on the knockout screens (`n = 92`; `Simple Hybrid` median 5.44 against 3.65; Holm-adjusted `p = 0.0496`). The knockout comparison is the only model-versus-Ridge difference that is significant after adjustment. ModDrop beats Ridge on all 4 `ood_frontier` tasks, but 4 tasks are too few for a test (Holm-adjusted `p = 1`). The one cross-round change that is significant after adjustment is a fall of Platt hybrid fusion on `ood_cell` from R4 to R5-A (12.58 to 11.64, `W/T/L = 5/19/31`, Holm-adjusted `p = 0.0182`).
- **External gene features help the set rankers but hurt Ridge with a fixed penalty.** With ESM-2, DepMap and STRING, the mean task AP of `Simple Hybrid` on `cal_fit` rose from 0.0515 to 0.0664. The `cal_2022` AUPRC-lift rose from 43.73 to 91.62 for ModDrop and from 45.09 to 100.25 for `Simple Hybrid`. Ridge kept its fixed ℓ2 penalty, and its `ood_cell` EF@50 fell from 11.76 to 1.93 (nominal `p = 0.048`, Holm-adjusted `p = 1`).
- **Conformal tail drift (`q99.99`).** Benjamini-Hochberg selection over about 17,000 non-hits per screen depends on the extreme upper tail of the null scores. For `Simple Hybrid` the non-hit `q99.99` rises from 4.869 (`cal_conf`) to 6.113 (`ood_temporal_2023`) and 7.399 (`ood_cell`). Its macro FDP is **0.406** (20 of 26 discovery tasks with zero precision) and **0.399**. `Platt Hybrid` lowers the tail (4.211 to 3.908), and its macro FDP is **0.077** and **0.032**. On temporal OOD the pooled FDP is 0.864 to 0.963 for every model with discoveries, so split conformal calibration on `cal_conf` does not control the pooled FDP under this shift.
- **Regimes near chance.** On `simple_v2` (5 tasks) and `difficult_task_b` (4 tasks), the corpus-trained models have EF@50 from 0.85 to 1.28, close to chance.

![Figure 6. Round 5 diagnostics](figures/fig6_round5_diagnostics_and_ablation.png)

---

## 5. Stage-2 LLM Reranking (Offline Test) and Next Steps

[`run_llm_stage2.py`](../agents/run_llm_stage2.py) has been tested offline only. It scores only the Stage-1 **Top-200** per task. It queries +1 and −1 separately and combines them antisymmetrically ($\hat{s}_{\text{LLM}} = \frac{1}{2}(s_{+1} - s_{-1})$) with neutral framing. It caches responses on disk under SHA-256 keys, enforces a hard `--max-cost-usd` budget, and flags screens published before the model's knowledge cutoff as possibly contaminated. No live API run has been made.

| Scope / Backend | Preset Scale | Queries | Input Tokens | Uncached / Prefix-Cached Cost | Contamination Status |
|---|---|---:|---:|---:|---|
| `mock` *(run)* | `pilot` (69 tasks, 13,724 rows) | 54,248 | Offline Mock | **$0.0000** (`max_abs_sum=0.0`) | Exact antisymmetry |
| `gpt-4.1-nano` | `pilot` (13,562 uniq pairs) | 54,248 | 142,408,318 | $14.26 / $4.43 | `possible` (cutoff `2024-06-01`) |
| `gemini-2.0-flash` | `pilot` (57 screens) | 54,248 | 142,408,318 | $14.26 / $14.26 | `possible` (cutoff `2024-08-01`) |
| `gpt-4o-mini` | `pilot` | 54,248 | 142,408,318 | $21.39 / $11.56 | `possible` (cutoff `2023-10-01`) |
| `gemini-2.5-flash` | `pilot` | 54,248 | 142,408,318 | $42.86 / $13.37 | `possible` (cutoff `2025-01-01`) |
| `gpt-4.1-mini` | `pilot` | 54,248 | 142,408,318 | $57.05 / $17.73 | `possible` (cutoff `2024-06-01`) |
| `llama3.1:8b` *(Local)* | `pilot` | 54,248 | 142,408,318 | **$0.00** | `possible` (cutoff `2023-12-01`) |
| `gpt-4.1-nano` / `gemini-2.5-flash` | `full` (236 tasks, 47,124 rows) | 187,848 | 530,585,394 | $53.13 ($16.23) / $159.65 ($48.92) | 178 screens (45 cal, 10 temp, 2 front.) |
| `gpt-4.1-mini` / `gpt-4.1` | `full` (46,962 uniq pairs) | 187,848 | 530,585,394 | $212.53 ($64.90) / $1,062.67 ($324.50) | Hard `--max-cost-usd` enforced |

*Table 5.* Stage-2 LLM reranker offline mock run and pre-flight cost and contamination estimates for Round 5 (`stage1_top200.parquet`). No live API run has been made. The costs are pre-flight estimates from `vcrispr/agents/run_llm_stage2.py --estimate-only` at assumed list prices.

**Next steps that need confirmation.**
1. Weighted conformal calibration or tail damping, to control both macro and pooled FDR.
2. A separate ℓ2 penalty for each feature block in Kronecker Ridge, re-tuned on `cal_fit`.
3. A choice of backend and budget cap, to authorize a live Stage-2 LLM reranker pilot on `ood_frontier`, `simple_v2` and `difficult_task_b`.
