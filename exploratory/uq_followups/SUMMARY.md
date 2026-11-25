# Exploratory UQ follow-ups (NEK paper)

Status: exploratory. These analyses answer questions that came up while checking what the UQ results support.
They are not written up for the paper and nothing here is final. The abstract is being handled separately and
later, since more changes are happening in the paper elsewhere; nothing here feeds it yet.

Data: `paper_results/` as of main commit 5488adf (the old `akp_retrain_all` tip, 18 Nov 2026), MFP models, external set = 387 shared NanoBRET
compounds. Scripts read `paper_results/all_{RF,GP}_prod_{holdout,external}_preds.csv` by path from the repo root, so the numbers change if those files change (for example after the inhibition retrain). Numbers below are external-set values unless stated.

## Which numbers are pre-retrain (not rerun as of 2026-11-19)
Main now has the retrained NEK2 and NEK9 inhibition models (main `1cd31ac`). Nothing in this folder was rerun on them, and
the abstract thread flagged two further issues, so treat the numbers below as stale until Amanda decides on a rerun.
- **Q1, Q2 (ED-AUROC, pred pos/neg, pooled bootstraps):** computed from the old stored predictions (main `5488adf`). Every
  NEK2 and NEK9 inhibition number is pre-retrain, and so is every pooled number (pooled over all six datasets). The binding
  datasets' models were not retrained, so their per-dataset numbers should be unaffected.
- **Q3 (ADdist vs uncertainty):** pre-retrain for the inhibition datasets, and also computed before `paper_results/` ADdist was
  recomputed with the new ADI (`85d8a80`, 2026-11-03), so the ADdist columns are stale for every dataset. Regenerate before
  quoting.
- **Q4 (simulated active learning):** the NEK2 and NEK9 inhibition runs started from the old inhibition training split, so
  their rows and every pooled number are pre-retrain. The ADI arm uses Euclidean distance rather than the paper's Tanimoto
  (see Caveats), so it is not the paper's ADI. Random, uncertainty and exploit arms are unaffected by that, but not by the
  split. Binding-dataset rows should be unaffected by the retrain.
- **"Where it started":** the Sheet-based ranges (ROC-AUC 0.91-0.94 holdout, 0.73-0.81 external; ED-AUROC 0.79-0.84 and
  0.49-0.59) predate the retrain. The reruns elsewhere give external ROC-AUC up to 0.82 for the best model.
- **Not affected by the retrain:** the external pool/test split tables (they depend on external labels only).

## Where it started: what does the work actually show?
The question was whether the results amount to a contribution when "sampling strategy barely changes ROC-AUC" is
already known (GHOST, Esposito et al., JCIM 2021, doi 10.1021/acs.jcim.1c00160, tested resampling on classification
metrics only). The Sheet numbers gave a different angle: sampling leaves ranking alone (ROC-AUC holdout 0.91-0.94,
external 0.73-0.81) but changes how well uncertainty flags errors. Error-detection AUROC (ED-AUROC, prob. SD) was
0.79-0.84 for models trained on original or SMOTE data and 0.49-0.59 for undersampled and balanced RF models. Also
found: RF SD is exactly sqrt(p(1-p)); GP and RF tied (0.81 each); ADdist alone detects errors poorly (0.27-0.57).
Several earlier claims did not hold up and were dropped: SMOTE failing on external inhibition (ROC-AUC does not
show it) and a GP holdout error-detection lead (an artifact of ORIG GP-M predicting almost no actives, recall 0.01).

## Q1. Does the active-only ED-AUROC reversal hold beyond NEK5? (stepping stone, superseded by Q2)
Why: the Sheet only had active-only numbers for NEK5, but the pattern looked consistent in the other datasets, which
simply have fewer actives. Active-only means errors are missed actives.
Did: `per_dataset.py` (per dataset x model), `pooled_bootstrap.py`, then `cluster_bootstrap.py` (pooled, 2000
bootstrap resamples drawn by compound because NEK2/NEK9 binding and inhibition share the same external actives).
Found: the direction holds in every dataset (undersampled/balanced models above original/SMOTE by +0.29 to +0.58
externally), but per dataset it rests on 0-4 missed actives for the balanced models (NEK5 UNDER GP-M 0.92 = 4 of 89).
Pooled: UNDER RF 0.92 (0.86-0.97), BRF 0.84, BRF-W 0.79, UNDER GP-M 0.78 vs SMOTE RF 0.53, SMOTE GP-M 0.38,
ORIG RF-W 0.29, ORIG RF 0.24 (0.11-0.34); ORIG GP-M misses every external active and cannot be scored.
Limit that led to Q2: active-only scores need the true label, so they cannot be applied to new compounds.
Output: `ed_cluster_bootstrap.csv` (subset = active).

## Q2. Can uncertainty be used prospectively? ED-AUROC split by predicted positive / predicted negative (supersedes Q1)
Why: for use on new compounds the split has to depend only on what the model predicts. For RF the SD is also a
function of the probability, so it was unclear whether uncertainty adds anything beyond the call itself.
Did: the same cluster bootstrap with subsets pred_active and pred_inactive (columns in `ed_cluster_bootstrap.csv`).
Found: among predicted negatives uncertainty flags the missed actives about equally well for every model (ED-AUROC
0.64-0.83); among predicted positives it is weak for every model (0.42-0.66). For undersampled and balanced RF models
78-84% of predicted positives are false positives, which is where their all-compound error detection collapses, and
the inactives swamp the signal there. The active-only result is the predicted-negative side seen through the labels;
the predicted pos/neg split is the version to use.

Plots: the paper's Fig 8 already uses this split, not active-only -- `plots/paper_plots/fig_8_ED_bootstrap.py`
(groups All / Predicted positive / Predicted negative) and `fig_8_table_4.ipynb`, with outputs
`paper_figs/fig_8_*_ED_ROC_combined.png` and `fig_8_pooled_ED_AUROC_forest.png` (ADI variants of each), on
`akp_exploratory_scripts`. There is no active-only figure, so the figures need no change on this point.

## Q3. Is ADI (ADdist) related to GP uncertainty per compound, and is it complementary to model UQ?
Why: the idea was that ADI captures a different dimension of uncertainty and may track GP uncertainty, implying
something about how GPs learn and that ADI complements RF uncertainty.
Did: `addist_vs_uq.py` (rank correlation of ADdist with SD, error detection of SD, ADdist and a rank average) and
`gp_sd_vs_p_addist.py` (GP SD against sqrt(p(1-p)), then ADdist against the part of SD not explained by p).
Found: raw correlations look inconsistent (median rho from -0.5 to 0.6 across models), because GP SD is 0.96-1.00
rank-correlated with sqrt(p(1-p)). The part of GP SD beyond p does track ADdist in every GP model (median rho
0.24-0.58) and is about 0 for RF. So GP uncertainty carries a training-set-distance term that RF's lacks. It does not
help detect errors: adding ADdist to SD lowered ED-AUROC for 8 of 9 models, and among predicted actives GP SD ranks
false hits slightly worse than the probability alone (UNDER GP-M 0.53 vs 0.57).

## Q4. If UQ is not about calibration but about picking informative compounds, does uncertainty- or ADI-guided selection improve the model?
Why: ADI at least flags compounds far from the training set, and uncertainty is often used to choose where to measure
next.
Did: a simulated acquisition experiment (code, results and its own summary are in `active_learning/` next to this
file; it was re-run on 18 Nov and reproduced the 28 Oct numbers exactly). For each of the six
datasets the 387 external compounds were split 50/50 into pool and test, stratified on that NEK's own active
labels (5 seeds). Each of ORIG RF, UNDER RF and UNDER
GP-M picked 10 compounds per round for 5 rounds by random, uncertainty, ADI or top predicted probability ("exploit"),
retrained, and was scored on the test half (ROC-AUC, PR-AUC).
Found (paired vs random, mean +/- SD over 30 runs): ADI about -0.01 ROC-AUC, wins 9-16 of 30, a coin flip.
Uncertainty is worse than random for the undersampled models (UNDER GP-M -0.048 +/- 0.065 ROC-AUC, 3 of 30 wins; UNDER
RF -0.035) because their most uncertain compounds are ambiguous ones that turn out mostly inactive; for ORIG RF it
acts like exploit (imbalance pushes probabilities toward 0, so the most uncertain are the likeliest actives).
Exploit is the only consistent winner (+0.07 to +0.10 PR-AUC, 21-25 of 30 wins, about 14 actives per 50 vs 5 for
random). Even random picks add +0.10 to +0.14 ROC-AUC; the original holdout barely moves (+0.002 to +0.008).
Note: this would need more seeds or an independent pool before any strong statement carries; as it stands it is
a null result, not evidence that uncertainty- or ADI-guided selection cannot work.

Are the per-NEK differences real, or an artifact of which compounds were drawn? Not an artifact of prevalence. The
draw is stratified on each dataset's own labels, so the active counts are the same in every seed (min == max below)
and the subset prevalence matches the dataset's own to within one compound, 387 being odd; only *which* compounds
differ between seeds. `split_checks.py` reproduces all three tables from `al_rounds.csv`.

| dataset | pool | test | pool actives | test actives | dataset % | test % (all seeds) |
|---|---|---|---|---|---|---|
| NEK2 binding / inhibition | 193 | 194 | 15 | 16 | 8.0 | 8.2 |
| NEK3 binding | 193 | 194 | 13 | 14 | 7.0 | 7.2 |
| NEK5 binding | 193 | 194 | 44 | 45 | 23.0 | 23.2 |
| NEK9 binding / inhibition | 193 | 194 | 16 | 16 | 8.3 | 8.2 |

All six datasets score the same 387 compounds in the same order, but the splits differ between NEKs because the labels
do: pool overlap at seed 0 is 91-127 of 193, and is 193/193 only for NEK2 binding vs inhibition and NEK9 binding vs
inhibition, which share external labels. Delta vs random is in any case a paired within-dataset difference (same
split, same seed, same round-0 model), so dataset prevalence cancels out of it.

Across the six datasets delta vs random does not track the number of test actives, and the between-dataset spread is
smaller than the seed-to-seed noise within a single cell (every ratio below 1), so no individual cell -- including
UNDER GP-M uncertainty at -0.140 on NEK9 binding -- should be read as a real per-NEK effect:

| metric | strategy | within-cell seed SD | between-dataset SD | ratio | Spearman vs test actives |
|---|---|---|---|---|---|
| ROC-AUC | uncertainty | 0.041 | 0.031 | 0.75 | -0.17 |
| ROC-AUC | ADI | 0.043 | 0.026 | 0.59 | -0.34 |
| ROC-AUC | exploit | 0.046 | 0.010 | 0.22 | +0.34 |
| PR-AUC | uncertainty | 0.105 | 0.093 | 0.88 | -0.17 |
| PR-AUC | ADI | 0.123 | 0.068 | 0.56 | +0.17 |
| PR-AUC | exploit | 0.116 | 0.055 | 0.48 | +0.17 |

What the per-NEK raw gains do track is how much room the model had to improve, not prevalence:

| dataset | round-0 ROC-AUC | mean gain | test actives |
|---|---|---|---|
| NEK2 binding | 0.645 | +0.251 | 16 |
| NEK2 inhibition | 0.745 | +0.166 | 16 |
| NEK3 binding | 0.751 | +0.065 | 14 |
| NEK9 binding | 0.758 | +0.094 | 16 |
| NEK5 binding | 0.824 | +0.014 | 45 |
| NEK9 inhibition | 0.862 | +0.055 | 16 |

Spearman(round-0 ROC-AUC, gain) = -0.89 against -0.34 for test actives. The only quantity prevalence does drive is the
number of actives acquired (Spearman +0.85 for every strategy), which is trivial: a richer pool yields richer picks.
NEK5 is both the highest-prevalence and a high-starting set, so with four independent NEKs headroom and prevalence
cannot be fully separated, but headroom gives much the stronger ordering.

## Caveats that apply across all of this
- NanoBRET (cellular) pool/test labels vs biochemical training labels: gains mix new chemistry with assay adaptation.
- NEK2 and NEK9 binding and inhibition share the same external actives and splits, so there are effectively 4
  independent NEKs; pooled confidence intervals that ignore this are too narrow.
- Few actives per test half (about 13-45): seed-to-seed spread exceeds every difference in Q4.
- Raw PR-AUC is not comparable across NEKs: its baseline is the prevalence itself (23% for NEK5 against 7-8%
  elsewhere). Only the within-NEK delta vs random compares across datasets.
- The Q4 ADI arm ranks by *Euclidean* ADI: run_active_learning.py calls calc_AD_kmean_dist_new(X, poolX, k=7) and
  takes the dist_metric default. Since 27c71f2 the paper's ADI on MFP is Tanimoto (dist_metric='jaccard'), so the Q4
  ADI strategy is no longer the paper's ADI. Re-running just that arm under jaccard is 90 of the 360 runs, a few
  minutes; random, uncertainty and exploit are unaffected. Likewise the Q3 numbers above were computed before the
  ADdist in paper_results/ was recomputed with the new ADI (85d8a80), so regenerate them before quoting them.
- Q1-Q3 use the stored default predictions of the production models; nothing was retrained.
- Error detection in the paper already uses the predicted pos/neg split with compound-resampled 95% CIs, per-dataset
  numbers in the SI (plots/paper_plots/fig_8_ED_bootstrap.py writes table_S10_per_dataset_ED_bootstrap.csv, and the
  pooled Fig 8 outputs carry the compound-bootstrap bands). Active-only is no longer mentioned in the paper, so the
  Q1 numbers here are history: they explain how the question moved to Q2 and are not a result to cite.
- The NEK9 near-duplicate holdout series is not in the paper text yet.
- PKIS 0.1 uM conversion: no open paper item. Noted here only so the provenance of these numbers is traceable --
  everything in this folder was computed from the current labels, so nothing here mixes label versions.
