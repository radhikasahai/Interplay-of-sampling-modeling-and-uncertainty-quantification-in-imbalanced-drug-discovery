# ADI / UQ reframe: summary of the thread and rebuilt scripts

Branch: `akp_exploratory_scripts`. Run from `adi_uq_reframe/code/` with the repo `.venv`
(`../../../.venv/bin/python <script>.py`). Outputs are written to `outputs/` (not committed; run the scripts to regenerate them). Scripts read
`paper_results/all_{RF,GP}_prod_{holdout,external}_preds.csv` and the `datasets/` CSVs, so they need the
data that is git-ignored and not in the repo.

> **Pre-retrain caveat:** every table here reads the tracked `paper_results` predictions on main, which still hold
> the OLD NEK2/NEK9 inhibition split. The NEK2_inhibition and NEK9_inhibition rows (and the pooled six-dataset
> numbers, which include them) are pre-retrain. The four binding datasets are unaffected. Rerun the scripts after
> the retrained predictions land.

## What the thread did (already on main / core, not repeated here)
- Worked out how the ADI is computed. It is the z-score of the mean distance to the k=7 nearest training
  compounds, standardized against the training compounds' own k-NN distances. Bug found: the self distance
  (0) was included in the k+1 average (divided by 8 rather than 7). AMPL divides by k. The bug was present on
  all branches since April.
- Fixed it: self excluded, Tanimoto (Jaccard) for MFP and Euclidean for scaled MOE, no 1e-6 floor, each model
  scored against its own (resampled) training set. Recomputed `ADdist` and regenerated the paper-quality
  figures and notebooks (Fig 3 ADI histograms, Fig 6 scatters, Fig 8 / S4 / S5 / S9 / S10).
- The 1e-6 floor clipped about 53% of ORIG holdout compounds, about 33% of UNDER holdout and about 1% of SMOTE.
- ED-AUROC is now reported for All / Predicted positive (errors = FP) / Predicted negative (errors = FN).
  Splitting by true class mostly restates the model's call, so the deployable split is by predicted class.
- Reviewed Mathea 2016 (`notes/mathea_2016_review.md`) and drafted the reframing plan
  (`notes/uq_reframe_plan.md`): ADI is novelty detection, SD is confidence estimation, and they are
  complementary. Not yet done: the paper text and caption edits listed in the plan.

## Headline findings (pooled over six datasets)
- SD is nearly a function of P (SD about sqrt(p(1-p))), so SD vs P is an arc.
- ED-AUROC by predicted class, SD / ADI. Holdout predicted positive: SD 0.72 to 0.88, ADI 0.74 to 0.91. Holdout
  predicted negative: SD 0.71 to 0.94, ADI at or below chance. External predicted negative: SD 0.64 to 0.83,
  ADI at or below chance. External predicted positive: neither works (SD 0.42 to 0.66, ADI 0.38 to 0.51).
- The ADI sign depends on the group: false positives sit at low ADI and missed actives at high ADI, so the
  all-compound ADI ED-AUROC looks near or below chance.

## Rebuilt scripts
All five use the current unclipped, self-excluded ADI from `plots/distance_distributions.py`.

| Script | Output | Result |
|---|---|---|
| `nearest_active_similarity.py` | `outputs/nearest_active_similarity.csv` | AUROC of Tanimoto similarity to the nearest training active against the model's call, over 89 cells. Mean 0.91 external (0.76 to 1.0), 0.94 holdout. By strategy (external), ORIG 0.91, SMOTE 0.93, UNDER 0.90. TP vs FN among actives 0.83 external / 0.86 holdout. FP vs TN among inactives 0.91 / 0.90. So the models' calls largely reflect nearest-active similarity, which is why splitting ED-AUROC by true class is uninformative. |
| `sd_adi_combination.py` | `outputs/sd_adi_combination.csv` | Does a rank-average of SD and ADI beat SD alone? 188 cells with at least 10 errors and 10 correct. See the next section. |
| `adi_vs_nn_tanimoto.py` | `outputs/adi_vs_nn_tanimoto.csv` | Spearman of ADI vs 1-NN Tanimoto distance: holdout mean 0.78 (0.72 to 0.83), external mean 0.92 (0.88 to 0.95). ADI vs mean-7NN Tanimoto is 1.0 because the z-score is affine in it. 1-NN Euclidean vs Tanimoto: 0.94 holdout, 0.88 external. These differ from numbers quoted earlier in the thread, which compared ADI against a different baseline. |
| `reference_spread_by_strategy.py` | `outputs/reference_spread_by_strategy.csv` | Training-set k-NN distance (mean over six datasets). ORIG: n about 1050, mu 0.51, sigma 0.15, SD of holdout ADI 1.03 / external 0.72. SMOTE: n about 1972, mu 0.29, sigma 0.25, 0.64 / 0.50. UNDER: n about 127, mu 0.64, sigma 0.14, 0.76 / 0.70. SMOTE's wider reference spread (synthetic near-duplicates) compresses its ADI, so ADI is not comparable across strategies. |
| `sd_p_adi_correlations.py` | `outputs/sd_p_adi_correlations.csv` | Spearman SD vs P, SD vs ADI, P vs ADI per dataset x model x set (108 cells, mean by strategy). SD vs P: holdout ORIG 0.86, SMOTE 0.97, UNDER 0.62; external ORIG 0.60, SMOTE 0.91, UNDER -0.10 (UNDER spans both arms). SD vs ADI is weak: holdout 0.26 to 0.28; external -0.07 ORIG, -0.34 SMOTE, 0.24 UNDER. P vs ADI: external -0.27 ORIG, -0.45 SMOTE, -0.76 UNDER (closer to training data means higher P, i.e. more false positives). Mean of per-cell rhos, not pooled. |

## SD + ADI combination (corrects an earlier statement)
Earlier in the thread I said a rank-average of SD and ADI "does not beat SD alone (0 to 17% of cells)". That test
used only +ADI, so it was too strong. Because the useful ADI sign differs by group, the sign has to be chosen.
Mean ED-AUROC difference of the combination vs SD alone, and the fraction of cells where it wins:

| Variant | Mean diff | Cells where it beats SD |
|---|---|---|
| fixed +ADI | -0.133 | 13% |
| fixed -ADI | -0.009 | 39% |
| sign chosen by leave-one-dataset-out (unbiased) | -0.006 | 37% (of 182 cells) |
| per-cell best sign (chosen on the data it is scored on, optimistic) | +0.024 | 49% |

Sign-selection caveat: only the per-cell best-sign variant picks the sign on the same data used to score it,
so its gain is biased upward. With the leave-one-dataset-out sign, the combination helps only in the All
groups (external 0.684 to 0.734, holdout 0.796 to 0.810) and hurts in predicted negative (external 0.804 to
0.719, holdout 0.895 to 0.840) and predicted positive (external 0.547 to 0.534, holdout 0.837 to 0.811).
Within-group SD-ADI Spearman: predicted positive 0.45 holdout / 0.59 external, predicted negative external
-0.28, All external -0.06. Conclusion: no robust evidence that a combined score beats SD, which supports
reporting SD and ADI as separate, complementary diagnostics.

## Not rebuilt (thread-only, approximate, not reproduced here)
- SD vs P correlation tables per model and the 10-resample UNDER stability check.
- The local-density ADI variant (AMPL `calc_AD_kmean_local_density`). It was worse than the z-score for UNDER
  and unstable for SMOTE (synthetic zero distances give ratios in the millions).
- The Tanimoto-gap-at-0.5 check and the MOE scaling / leakage discussion.
Numbers for these appear in the thread only as quick checks; treat them as unverified until a script exists.

## Open items
- Paper text and captions (Section 3.8, 4.1, 4.4, 4.5 and Table 4, Abstract, 5.3, 5.4, Conclusion, SI captions
  S1/S3/S4/S5/S9/S10; ADI/SD terminology). No go-ahead yet.
- Rerun the figure notebooks after the NEK2/NEK9 inhibition retrain finishes.
- Eleven older exploratory notebooks in `plots/` still use the old ADI and were left alone on purpose.

`akp_uq_reframe_summary.md` is the summary saved from the deleted `akp_uq_reframe` branch.
