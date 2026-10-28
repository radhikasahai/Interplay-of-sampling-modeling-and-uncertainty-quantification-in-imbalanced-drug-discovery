# UQ under a tuned threshold (exploratory)

2026-10-28. Exploratory, not for the current draft. Question: when the ORIG (no resampling) models use the CV-tuned decision threshold instead of 0.5, do the UQ signals get better, worse, or just different, compared with ORIG at 0.5 and UNDER/SMOTE at 0.5?

## Bottom line

**Different, and for the active-focused metrics clearly worse if we keep using SD.** Moving the threshold changes which compounds are errors but not p, SD, entropy or ADdist. SD peaks at p = 0.5, while the tuned ORIG RF/GP thresholds sit at 0.02 to 0.12. After thresholding, the most uncertain compounds are no longer the ones near the decision boundary, and SD ranks errors backwards among actives and among predicted actives.

- **Active-only ED (misses vs hits) with SD collapses** to 0.02–0.10 on holdout and 0.03–0.16 on external for ORIG RF, RF-W, GP-M and GP-RBF at the tuned threshold. That is strongly inverted: missed actives have p near 0, hence the *lowest* SD, while caught actives sit between the threshold and 0.5, where SD is highest. UNDER at 0.5 gives 0.74–0.89 (holdout) and 0.57–0.91 (external). Paired differences vs UNDER are -0.4 to -0.9; every CI excludes zero.
- **Predicted-active ED (FP vs TP) with SD is also inverted**: 0.13–0.45 holdout, 0.33–0.44 external, vs 0.74–0.86 and 0.45–0.55 for UNDER.
- **All-compound ED with SD goes up**: holdout 0.84–0.92 vs 0.64–0.72 for UNDER (paired +0.15 to +0.23), external paired +0.31 to +0.41. This is not better UQ. At the tuned threshold most errors are FPs with p a little above the threshold and most correct calls are confident TNs at p ≈ 0, so SD is mostly re-detecting "p above threshold". It looks good because of the mix of error types.
- **Measuring uncertainty relative to the threshold actually used fixes the active-side metrics.** Margin = -|p - t| restores active-only ED to 0.89–0.95 holdout and 0.71–0.94 external, on par with UNDER's SD (paired difference mostly within noise; a few small wins, one small loss: MFP RF external -0.13 [-0.20, -0.06]). It also restores predicted-active ED (0.86–0.91 holdout). Its cost: all-compound ED drops to 0.57–0.65 holdout and 0.31–0.43 external, 0.04–0.11 below UNDER's SD.
- **ADdist is basically unchanged as a discriminator** (all-compound ED 0.45–0.71 everywhere). Its active-only ED falls from 0.7–0.95 at 0.5 to 0.54–0.72 at the tuned threshold: at 0.5 the few caught actives are close analogs of training actives; once the threshold catches most actives, distance stops separating hits from misses.
- **BRF and BRF-W are the control.** Their tuned thresholds are 0.35–0.64, close to 0.5, so SD and margin rank nearly the same and thresholding moves ED by at most about 0.2 either way.

Per-NEK check (point estimates, ed_threshold_per_nek.csv): ORIG at the tuned threshold has lower active-only SD-ED than UNDER in 35/35 holdout and 27/27 external NEK-model pairs, and higher all-compound SD-ED in 32/36 and 36/36.

## How SD lines up with the boundary (sd_boundary_alignment.csv)

Spearman of SD vs |p - 0.5| is -0.96 to -1.00 for every ORIG model. Against |p - t| at the tuned threshold it is about -0.3 to -0.55 on holdout and *positive* on external for RF/GP (mean +0.1 to +0.4), so on external compounds SD is, if anything, higher further from the boundary. For BRF/BRF-W it stays -0.55 to -0.9.

## Comparisons that are not meaningful

ORIG at 0.5 vs ORIG at the tuned threshold on actives: at 0.5, ORIG GP and MOE RF catch 0–5% of actives, so active-only ED at 0.5 rests on 0–3 hits and is undefined or noise (NaN or very wide CIs). The UNDER and SMOTE comparisons are the informative ones.

MOE UNDER GP-RBF still has the open 212 vs 263 stuck-fold question. It is in the tables but should be treated as flagged; its numbers line up with the other UNDER models, so no conclusion depends on it.

## Method

- Data: production holdout and external predictions (paper_results/all_{RF,GP}_prod_{holdout,external}_preds.csv), six NEK datasets pooled, MFP and MOE separately. Tuned threshold = threshold_cv (CV balanced-accuracy criterion); labels = prediction_cv.
- ED = AUROC of a score for separating errors from correct calls. Subsets: all, actives only (FN vs TP), predicted inactive (FN vs TN), predicted active (FP vs TP). Scores: per-tree / GP SD, entropy, ADdist, and margin = -|p - t|.
- CIs: 1000-draw bootstrap resampling compounds by base SMILES across datasets (same scheme as ed-active-only/cluster_bootstrap.py). Differences are paired: same draw for both models.
- Files here: uq_threshold.py, per_nek_signs.py; ed_threshold.csv, ed_threshold_paired_diffs.csv, ed_threshold_per_nek.csv, sd_boundary_alignment.csv.

## What this suggests for the discussion

If thresholding were ever presented as an alternative to resampling, the UQ story would have to change with it. SD-based UQ is tied to the 0.5 boundary; resampling moves the probabilities toward that boundary, while thresholding moves the boundary away from the SD peak. A threshold-aware uncertainty (margin, or similar) is needed to keep the active-focused UQ claims. Not tested here: the active-learning acquisition check.
