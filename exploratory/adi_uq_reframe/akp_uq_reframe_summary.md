> Saved on 2026-11-25 from branch `akp_uq_reframe` (tip `e5e69a5`) before deleting it. It describes that branch, not this one:
> `fig_6_adi.py` now lives in `scatter_plots/`, and the figures it mentions are not committed here.

# akp_uq_reframe

UQ reframe branch: the applicability-domain index (ADI) is now a Tanimoto distance on the binary Morgan fingerprint (MFP) and a Euclidean distance on the scaled MOE descriptors, as a plain unclipped z-score. The branch contains `akp_threshold_analysis` (CV-tuned thresholds, see the last section), core `akp_retrain_all` plus `akp_uq_adi`, and `origin/main` as of 61d8fc7 (Fig 6 / Fig 3 / ED-AUROC by predicted class are already on main).

## What changed in the ADI

- `plots/distance_distributions.py`: `calc_AD_kmean_dist_new(..., dist_metric=)` and `ad_dist_metric(feat)` (MFP -> jaccard, MOE -> euclidean). k = 7, mean distance to the k nearest training compounds, z-scored against the same quantity for the training compounds (each excluding itself). The 1e-6 floor and all clipping are gone, so ADI can be negative. Jaccard asserts 0/1 matrices; a zero-variance reference raises.
- Each model is scored against its own (resampled) training set, except the novelty histogram of the external set (`fig_3_adi.py`), which uses the ORIG training set for every panel.
- The six runners in `main/`, `plots/recompute_adi.py`, `paper_results/active_learning/run_active_learning.py` and `tests/test_adi.py` pass or test the metric. CSV column names are unchanged (`ADdist`, `pred_prob_std_class1`); ADI and SD appear only in figure labels.
- `paper_results/all_{RF,GP}_prod_{train,holdout,external}_preds.csv` carry the recomputed ADdist (training mean 0 by construction; Spearman against the old Euclidean ADI about 0.8-0.93). `paper_results/adi_recompute_summary.csv` is the recompute log. The per-model files in `results/` are gitignored and were recomputed locally.

## Figures

- `plots/paper_plots/fig_6_adi.py` (reads `paper_results/all_*_prod_*_preds.csv`) writes `paper_figs/uq_adi/{MFP,MOE}/{P_vs_ADI,SD_vs_P,SD_vs_ADI}_{dataset}_{feat}.png` (and `fig_6_UQscatter_*` for MFP P vs ADI): 3 x 3 grids, RF / GP-M / GP-RBF by ORIG / UNDER / SMOTE, holdout and external together, 6.5 in wide. These are exploratory. The paper Fig 6 is `plots/paper_plots/fig_6.ipynb` on main (GP-M / RF / RF-W, BRF, BRF-W panel order).
- `plots/paper_plots/fig_3_adi.py`: ADI histograms (train-train, test-train, external-train) per dataset; MOE and medians in `paper_figs/uq_adi/`.

## What is stale

- The NEK2/NEK9 inhibition retrain (PR 38) is in this branch through the merge of origin/main (1cd31ac). `paper_results/all_*` are main's retrained aggregates (new ADI included). Main's versions replaced this branch's during the merge, so the `threshold_cv` / `prediction_cv` / `prediction_type_cv` columns are no longer in the prod preds files.
- Threshold-branch outputs for NEK2/NEK9 inhibition are pre-retrain and were not regenerated: `{GP,RF}_kfold_thresholds*.csv`, `all_*_kfold_val_results_thresholded.csv`, `paper_results/uq_threshold/`, `fig42_*` to `fig45_*`, `plots/model_agreement/`. Binding rows are unaffected.
- Active-learning outputs (`paper_results/active_learning/`): the ADI strategy was not re-run with the new ADI, and the run used the pre-retrain inhibition split.
- Local `results/` (gitignored) and `datasets/` on the machine that made this branch are pre-retrain for inhibition, so `fig_3_adi.py` and anything reading them must be run on the retrained data. `fig_6_adi.py` reads the tracked aggregates and is current.

## How to rerun

Use the repo `.venv` from the repo root.

```bash
.venv/bin/python -m pytest tests
.venv/bin/python plots/recompute_adi.py --inplace                         # per-model files in results/ (needs the retrained results/ and datasets/)
.venv/bin/python plots/recompute_adi.py --results paper_results --inplace # tracked aggregates
cd plots/paper_plots && ../../.venv/bin/python fig_6_adi.py && ../../.venv/bin/python fig_3_adi.py
```

Then re-run `fig_6.ipynb`, `fig_8_table_4.ipynb` and `fig_8_ED_bootstrap.py` (ED-AUROC by predicted class, Table S9).

## Threshold work (from akp_threshold_analysis)

Exploratory: what changes when each model's decision threshold is chosen from cross-validation instead of fixed at 0.5. None of it is in the current paper draft.

- `main/threshold_utils.py`: threshold selection on out-of-fold CV predictions only; scoring at any threshold. The run_* scripts write `threshold_cv` / `prediction_cv` columns.
- `paper_results/`: per-model thresholds (`{GP,RF}_kfold_thresholds*.csv`), thresholded k-fold results, thresholds in the prod prediction files; `paper_results/uq_threshold/` (UQ at the tuned threshold, write-up in `uq_threshold_findings.md`).
- `plots/model_agreement/threshold_ci_*`, `paper_figs/fig42_*`, `fig43_*`, `fig44_*`, `fig45_*`.
- Finding: a threshold change alters which compounds are errors, not p, SD, entropy or ADdist. With tuned ORIG thresholds (0.02-0.12) missed actives get the lowest SD, so active-only error discrimination by SD falls to 0.02-0.16; -|p - t| restores it. MOE UNDER GP-RBF has an open 212 vs 263 stuck-fold count; treat it as flagged.
