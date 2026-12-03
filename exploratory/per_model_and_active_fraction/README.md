# Per-model performance and active fraction: exploratory summary

Two exploratory analyses on the final MFP models (12 configurations: ORIG GP-RBF, GP-M, RF, RF-W, BRF, BRF-W; UNDER
and SMOTE GP-RBF, GP-M, RF) across the six NEK datasets, on the random holdout set and the external NanoBRET data
(4 datasets: NEK2, NEK3, NEK5, NEK9 binding targets). Both read `paper_results/`. Nothing here is in the paper yet.

> **Updated 2026-11-19** after merging main with the retrained NEK2 and NEK9 inhibition models (main `1cd31ac`): the
> three scripts were rerun and every number below is from the new `paper_results/`.

Scripts live in this folder (`exploratory/per_model_and_active_fraction/`, moved from `plots/external_metric_profiles/`), are run from here, and read `../../paper_results/`.

## 1. Is any model type best on ROC-AUC?

**Question.** Amanda wanted to see the spread of ROC-AUC across model types and assumed one model would stand out
as best.

**What was made.**

- `plot_external_metric_profiles.py [external|holdout]` draws `final_model_metric_profiles_external.png` and
  `final_model_metric_profiles_holdout.png`: 12 panels laid out like the Fig 4 legend (sampling strategy across,
  model type down), eight metrics on the x-axis and one line per NEK dataset (binding solid, inhibition dashed).
  Recall, precision, F1, balanced accuracy, specificity and MCC are at the default 0.5 probability cutoff.
- `plot_metric_by_model.py` draws `roc_auc_by_model.png` (ROC-AUC only, external and holdout) and
  `metrics_by_model.png` (one row per metric, models on the x-axis, one dot per dataset with the dataset mean as a
  bar). It also prints the mean ROC-AUC, mean rank and Friedman test per set.

**What was found.** No model type is clearly best on ROC-AUC.

| | Range of model means | Friedman test over the 6 datasets |
| --- | --- | --- |
| External | 0.74 (UNDER RF, ORIG BRF-W) to 0.82 (ORIG GP-RBF) | χ² = 22.8, p = 0.019 |
| Holdout | 0.91 to 0.94 | χ² = 6.1, p = 0.86 |

- External: ORIG GP-RBF has the highest mean (0.82) and best mean rank (3.2 of 12), followed by ORIG GP-M (0.81), SMOTE RF
  (0.80) and ORIG RF-W (0.79). The Friedman test finds some difference. The largest mean-rank gap (ORIG GP-RBF 3.2 vs
  ORIG BRF-W 10.3, 7.2) is just above the Nemenyi critical difference (6.8, computed by hand: 12 models, 6 datasets,
  α = 0.05), and no other pair reaches it, so only that one pair differs significantly (before the retrain, none did).
- Holdout: all 12 models sit between 0.91 and 0.94.
- The dataset matters far more than the model. NEK9 inhibition and NEK5 binding are always near the top and NEK2
  binding is always near the bottom.
- The models differ on recall, precision and F1, but that reflects where each one sits at the 0.5 cutoff, not how
  well it ranks compounds. ORIG GP-RBF and GP-M call almost everything negative (recall, precision and F1 near 0 despite
  external ROC-AUC of 0.75 to 0.85). The UNDER models and BRF/BRF-W push recall close to 1, so precision falls to
  about 0.1 to 0.4.

**Caveats.**

- Six datasets are related (shared compounds, one kinase family), so they are not independent replicates.
- NEK5's external prevalence is 0.23 against 0.07 to 0.08 for the others, so external PR-AUC, precision and MCC mostly
  track prevalence. ROC-AUC is the metric to compare on.
- Holdout ROC-AUC for NEK9 inhibition (0.99) comes from near-duplicate actives.

## 2. Does the training active fraction track performance?

**Question.** Amanda noticed that datasets with more actives did better, even after rebalancing, and asked whether
the paper says so. It does not: Section 2 says only that the datasets were chosen to cover a range of imbalances.

**What was made.** `plot_active_fraction_vs_auc.py` draws `active_fraction_vs_roc_auc.png`, three panels
(cross-validation, holdout, external) with one point per dataset and sampling strategy at the dataset's training
active percentage, error bars from the lowest to highest ROC-AUC among that strategy's models, and Spearman ρ in each
panel. It writes `active_fraction_vs_roc_auc.csv` (gitignored) and prints every ρ.
`active_fraction_vs_roc_auc.md` holds the numbers table, suggested paper text for Sections 4.2, 5.1 and 5.4, a
figure caption and the caveats.

**What was found.** ROC-AUC rises with the fraction of actives in the original training data on every evaluation set,
for ORIG, UNDER and SMOTE models alike. The number of training actives shows no relationship.

| Spearman ρ (n = 6) | All 12 models | ORIG | UNDER | SMOTE | Number of actives |
| --- | --- | --- | --- | --- | --- |
| Cross-validation | 0.77 | 0.77 | 0.77 | 0.89 | −0.03 |
| Holdout | 0.89 | 0.94 | 0.89 | 0.89 | 0.09 |
| External | 0.77 | 0.83 | 0.83 | 0.77 | −0.26 |

- Order of external ROC-AUC: NEK2 binding (4.1% actives, 0.69) < NEK3 and NEK9 binding < NEK5 binding (7.8%, 0.82) <
  NEK9 inhibition (10.2%, 0.87).
- NEK2 inhibition has the most training actives (111) and a lower-middle external ROC-AUC (0.74). NEK9 inhibition has
  the fewest (32) and the highest (0.87).
- Rebalancing changed recall and specificity but not which datasets were hardest to rank.

**Caveats.**

- With n = 6 this is a descriptive trend, not a test; ρ = 0.77 on six points is not significant at conventional
  levels.
- Binding vs inhibition assay type overlaps with active fraction.
- NEK9 inhibition's holdout ROC-AUC of 0.99 is inflated by near-duplicates, so the argument rests on external ROC-AUC.
- Within the four binding datasets, NEK3 and NEK9 swap places.
- The ORIG dataset files are not committed, so training counts come from the ORIG train results in `paper_results/`.

## 3. K-fold ROC plots and an early model-selection view (`kfold_model_selection_plots.ipynb`)

Moved here from `plots/roc_type_plots.ipynb`. It plots the repeated k-fold results per dataset (false-positive rate
against recall, one marker per model and sampling strategy), then has a "Prod Model Selection" section that ranks the
k-fold configurations per dataset by balanced accuracy and recall, and plots the production holdout results for the
selected models. **This is not how the final models were chosen**: the production configurations were selected
differently, so this is an early exploratory view. Outputs are stripped and the notebook has not been rerun since the
move; it reads `../../paper_results/` and the `table_2_NEK_ratios_*.csv` written by `plots/paper_plots/table_2.ipynb`.

## Regenerating the figures
The PNGs are not committed (the scripts write them). From this folder, with `../../paper_results/` present:

```
python plot_active_fraction_vs_auc.py           # active_fraction_vs_roc_auc.png (+ csv, prints the correlations)
python plot_metric_by_model.py                  # roc_auc_by_model.png, metrics_by_model.png (+ prints Friedman test)
python plot_external_metric_profiles.py external # final_model_metric_profiles_external.png
python plot_external_metric_profiles.py holdout  # final_model_metric_profiles_holdout.png
```

## Status

- Suggested text is only in `active_fraction_vs_roc_auc.md` and a Claude Doc; the paper is unchanged.
- Rerun `plot_active_fraction_vs_auc.py`, `plot_metric_by_model.py` and `plot_external_metric_profiles.py`
  (external and holdout) whenever `paper_results/` changes, then update the numbers and text above.

## Outputs

Scripts write to `outputs/` in this folder (gitignored).
