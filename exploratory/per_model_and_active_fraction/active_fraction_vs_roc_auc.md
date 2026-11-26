# Training active fraction vs ROC-AUC

Datasets with a higher fraction of actives in the training data gave higher ROC-AUC on every evaluation set. The
trend is the same for ORIG, UNDER and SMOTE models, so rebalancing the training set did not remove it. The number of
training actives shows no such trend. With six related datasets this is a descriptive trend, not a test.

(Figure not committed: run `python plot_active_fraction_vs_auc.py` to generate `outputs/active_fraction_vs_roc_auc.png`.)

Run `python plot_active_fraction_vs_auc.py` from this folder. It reads `../../paper_results/`, writes the figure and
`outputs/active_fraction_vs_roc_auc.csv` (gitignored, one row per evaluation set, strategy and NEK dataset) and prints the
Spearman correlations. The figure is 6.5" wide with the shared paper font sizes.

> **Updated 2026-11-19** on the retrained NEK2 and NEK9 inhibition models (main `1cd31ac`). The inhibition rows and the
> correlations were recomputed; the suggested text below uses the new numbers.

## Numbers

ROC-AUC is the mean of the 12 final MFP models (ORIG GP-RBF, GP-M, RF, RF-W, BRF, BRF-W; UNDER and SMOTE GP-RBF,
GP-M, RF). CV is the mean over 10 repeats of 5-fold cross-validation.

| NEK dataset | Training actives (%) | Training actives (n) | ROC-AUC CV | ROC-AUC holdout | ROC-AUC external |
| --- | --- | --- | --- | --- | --- |
| NEK2 binding | 4.1 | 46 | 0.77 | 0.85 | 0.69 |
| NEK9 binding | 4.4 | 49 | 0.80 | 0.92 | 0.77 |
| NEK3 binding | 5.8 | 65 | 0.73 | 0.87 | 0.76 |
| NEK2 inhibition | 6.9 | 111 | 0.93 | 0.96 | 0.74 |
| NEK5 binding | 7.8 | 77 | 0.85 | 0.96 | 0.82 |
| NEK9 inhibition | 10.2 | 32 | 0.98 | 0.99 | 0.87 |

Spearman ρ between training active fraction and mean ROC-AUC (n = 6 datasets):

| | All 12 models | ORIG | UNDER | SMOTE | ρ with number of actives (all 12) |
| --- | --- | --- | --- | --- | --- |
| Cross-validation | 0.77 | 0.77 | 0.77 | 0.89 | −0.03 |
| Holdout | 0.89 | 0.94 | 0.89 | 0.89 | 0.09 |
| External | 0.77 | 0.83 | 0.83 | 0.77 | −0.26 |

## Suggested paper text

Not yet in the paper. The text is a suggestion for Section 4.2, Section 5.1 and Section 5.4.

**Section 4.2**, new paragraph after the first paragraph (the holdout and external numbers could move to Section 4.3):

> Differences among datasets followed the proportion of actives in the training data more closely than the number of
> actives (Table 2). Averaged over the 12 MFP model configurations, cross-validation ROC-AUC was 0.73–0.80 for the
> three binding datasets with 4.1–5.8% actives and 0.98 for NEK9 inhibition, the dataset with the largest active
> fraction (10.2%). The final models showed the same association on the random holdout sets and on the four external
> NanoBRET datasets (Spearman ρ = 0.89 and 0.77, respectively; Fig. X), and it held for ORIG, UNDER and SMOTE models
> considered separately. The absolute number of training actives, by contrast, was unrelated to ROC-AUC (ρ = 0.09 on
> holdout and −0.26 on external data). NEK2 inhibition had the most training actives (111) but a lower-middle
> external ROC-AUC of 0.74, whereas NEK9 inhibition had the fewest (32) and the highest external ROC-AUC (0.87).
> Because only six related datasets are compared, we report this association as a descriptive trend (Section 5.4).

**Section 5.1**, new paragraph after the Dal Pozzolo paragraph:

> Rebalancing changed how the models traded active-class recall for specificity, but it did not change which datasets
> were hardest to rank. ROC-AUC rose with the fraction of actives in the original training data on both the holdout
> and external sets, and the ordering was the same for ORIG, UNDER and SMOTE models (Fig. X). Neither balancing
> approach adds information about active chemistry: random undersampling removes inactive compounds, and SMOTE
> interpolates between existing actives. The ability of a model to rank unseen actives above inactives may therefore
> depend on how well the active class is represented in the original data, which resampling cannot increase. The
> number of training actives did not show this relationship, so the share of actives appears more relevant than their
> count in these datasets, although the two cannot be fully separated with six datasets.

**Section 5.4**, added to the first paragraph after "…a particular sampling strategy will perform similarly across
unrelated drug-discovery datasets.":

> The same caution applies to the association between training active fraction and ROC-AUC. It is partly confounded
> with assay type, because the two inhibition datasets are among the three with the highest active fractions (10.2%
> and 6.9%, with NEK5 binding at 7.8%). Holdout ROC-AUC for NEK9 inhibition (0.99) is likely inflated because most of
> its seven holdout actives are near-duplicates of training compounds, so the association is better supported by the
> external ROC-AUC, which ranged from 0.69 for NEK2 binding to 0.87 for NEK9 inhibition. We did not use PR-AUC or MCC
> for this comparison because the external prevalence of NEK5 actives (0.23) is about three times that of the other
> targets (0.07–0.08). Within the four binding datasets, NEK2 had the lowest and NEK5 the highest ROC-AUC, consistent
> with their active fractions, while NEK3 and NEK9 were out of order.

**Figure caption**

> **Figure X.** ROC-AUC increases with the fraction of actives in the training data for all three sampling
> strategies. Each point is one NEK dataset and sampling strategy, plotted at the dataset's training-set active
> percentage (ORIG data, before rebalancing) against ROC-AUC averaged over that strategy's MFP models (ORIG: GP-RBF,
> GP-M, RF, RF-W, BRF, BRF-W; UNDER and SMOTE: GP-RBF, GP-M, RF). Panels show repeated five-fold cross-validation
> (left), the random holdout set (middle) and the external NanoBRET data (right). Circles are binding datasets and
> squares are inhibition datasets; error bars span the lowest to highest ROC-AUC among that strategy's models.
> Spearman ρ is computed over the six dataset means, for each strategy and for all 12 models together.

## Caveats

- With n = 6, ρ = 0.77 (external, all models) is a trend. The text does not use p-values.
- NEK9 inhibition's holdout ROC-AUC of 0.99 comes from near-duplicate actives, so the argument leans on external
  ROC-AUC.
- Binding vs inhibition assay type overlaps with active fraction.
- ROC-AUC is the metric for this comparison. External PR-AUC and MCC mostly track NEK5's external prevalence of 0.23.
