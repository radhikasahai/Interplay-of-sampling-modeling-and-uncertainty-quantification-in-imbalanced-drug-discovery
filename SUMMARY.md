# akp_threshold_analysis

Exploratory branch: what changes when each model's decision threshold is chosen from cross-validation instead of fixed at 0.5. It is a superset of `akp_retrain_all` (100-tree RF results). Per project decision, none of this is in the current paper draft.

## Contents

- `main/threshold_utils.py`: threshold selection on out-of-fold CV predictions only (never holdout or external), and scoring at any threshold. The run_*_kfold / run_*_prod / run_external scripts in `main/` write the threshold columns.
- `paper_results/`: per-model thresholds (`{GP,RF}_kfold_thresholds*.csv`), thresholded k-fold results (`all_*_kfold_val_results_thresholded.csv`), and `threshold_cv` / `prediction_cv` columns in the prod holdout/external prediction files.
- `plots/model_agreement/threshold_ci_*`: bootstrap CIs for metrics at the tuned threshold vs 0.5, and vs the best model.
- `plots/paper_plots/paper_figs/fig42_*`, `fig43_*`: k-fold ROC at thresholds, and thresholding as an alternative to resampling (MCC).
- `paper_results/active_learning/`: active-learning acquisition check scripts and outputs.
- `paper_results/uq_threshold/`: UQ metrics for ORIG models at the tuned threshold (see below).

## UQ under a tuned threshold (`paper_results/uq_threshold/`)

Question: do the UQ signals get better, worse, or just different when ORIG models use the CV-tuned threshold? Full write-up in `uq_threshold_findings.md`.

- A threshold change alters which compounds are errors, not p, SD, entropy or ADdist.
- SD peaks at p = 0.5; tuned ORIG RF/GP thresholds are 0.02-0.12, so missed actives get the lowest SD. Active-only error discrimination with SD falls to 0.02-0.16 (UNDER at 0.5: 0.57-0.91; paired CIs exclude zero).
- All-compound ED with SD rises, but this reflects error mix (mostly FPs just above the threshold), not better UQ.
- Using distance to the threshold actually used, -|p - t|, restores active-only ED to about UNDER's level. ADdist is mostly unchanged. BRF models (thresholds near 0.5) act as a control.
- Method: error discrimination = AUROC of a score for separating errors from correct calls; 1000-draw bootstrap resampling compounds by base SMILES, paired across models.
- Scripts: `uq_threshold.py`, `per_nek_signs.py` (run from the repo root; they write CSVs next to them, which are gitignored).
- MOE UNDER GP-RBF has an open 212 vs 263 stuck-fold count; treat it as flagged.
