# paper_results

Model results behind the paper figures and SI tables. All metrics use the 0.5 probability threshold. Models are the
24 configurations per dataset (RF, RF-W, BRF, BRF-W, GP-M, GP-RBF with ORIG, UNDER and SMOTE training sets) on MFP and MOE features;
the paper reports the 9 MFP configurations carried forward to final models.

`NEK` is one of NEK2_binding, NEK3_binding, NEK5_binding, NEK9_binding, NEK2_inhibition, NEK9_inhibition.
`strategy` is ORIG, UNDER or SMOTE; `model_spec` is RF, RF_W, BRF, BRF_W, GP_M or GP_RBF; `feat_type` is MFP or MOE.

## Files

| File | Rows | What it holds | Paper item |
| --- | --- | --- | --- |
| `all_RF_kfold_val_results.csv`, `all_GP_kfold_val_results.csv` | one per NEK × configuration × fold × iteration (10 repeats × 5 folds) | Validation-fold metrics from repeated stratified 5-fold cross-validation on the 80% training partition | Fig 4, §4.2, Tables S4 and S5 |
| `all_{RF,GP}_prod_train_results.csv` | one per NEK × configuration | Final-model metrics on the training partition | not in the paper |
| `all_{RF,GP}_prod_holdout_results.csv` | one per NEK × configuration | Final-model metrics on the 20% holdout set | Table 3, Fig 5, Tables S6 and S7 |
| `all_{RF,GP}_prod_external_results.csv` | one per NEK × configuration | Final-model metrics on the NanoBRET external set (387 shared compounds; NEK2 and NEK9 binding and inhibition models are scored on the same NanoBRET dataset) | Table 3, Fig 5, Tables S6 and S7 |
| `all_{RF,GP}_prod_{train,holdout,external}_preds.csv` | one per compound × configuration | Per-compound predictions, class probabilities, uncertainty (`pred_prob_std_class1`, `prob_se_class1`, `pred_entropy`), applicability-domain distance (`ADdist`), true label and outcome (`prediction_type`: TP, TN, FP, FN) | Figs 6 to 8, Tables 4, S8, S9 |
| `binding_censored_mle_check.csv` | one per binding compound | Re-derivation of percent binding at 1 µM by censored maximum likelihood; `old_active` vs `new_active` shows no label changes | reviewer response (not in the SI) |

The external prediction files contain the NanoBRET structures (`base_rdkit_smiles`); see the release plan before making the repository public.

## Result file columns

| Column | Meaning |
| --- | --- |
| `cm`, `TN`, `FP`, `FN`, `TP` | Confusion matrix as `[TN, FP, FN, TP]` and its four counts |
| `recall`, `specificity`, `1-specificity`, `accuracy`, `balanced_accuracy`, `f1`, `MCC` | Standard classification metrics at the 0.5 threshold |
| `precision` | scikit-learn precision (0 when nothing is predicted positive) |
| `precision_defined` | Same quantity, empty when nothing is predicted positive |
| `n_predicted_positive`, `prevalence` | Number of predicted actives and the active fraction of the evaluated set |
| `ROC_AUC`, `average_precision` | Threshold-free metrics from the class-1 probability |
| `fold`, `iteration` | k-fold files only: fold 1 to 5 within repeat 0 to 9 |
| `set` | `holdout`, `external`, `train`, or `foldvalidation` (k-fold files) |
| `threshold`, `n_estimators` (RF), `n_mc_samples` and `fit_*` (GP), `n_prob_fragile`, `frac_prob_fragile`, `n_distinct_scores`, `n_tied_at_threshold` | Run settings and diagnostics |

## Derived SI tables

Computed in the section notebooks under `plots/paper_plots/` and written to `plots/paper_plots/paper_figs/`:

| Table | Notebook | CSV |
| --- | --- | --- |
| S2 label agreement | `plots/dataset_agreement.py` | `plots/dataset_agreement_pairs.csv` |
| S3A, S3B nearest-neighbor Tanimoto distances | `section_4-1_plots_02-03.ipynb` | `tableS_nn_tanimoto_medians.csv`, `tableS_nn_actives_summary.csv`, `tableS_nn_actives_per_compound.csv` |
| S4, S5 cross-validation per dataset and pooled | `section_4-2_kfoldroc.ipynb` | `tableS_kfold_per_dataset.csv`, `tableS_kfold_pooled.csv` |
| S6, S7 final models per dataset and by endpoint | `final_sec-4-3.ipynb` | `tableS_final_per_dataset.csv`, `../metrics_all_final_mean_binding_v_inhibition.csv` |
| S8 uncertainty per dataset | `section_4-4_UQscatter.ipynb` | `tableS_uncertainty_per_dataset.csv` |
| S9 ED-AUROC per dataset | `section_4-5_ED-ROC.ipynb` | `tableS_ed_auroc_per_dataset.csv` |
| S10 ED-AUROC bootstrap intervals | `section_4-5_ED_bootstrap.py` | `tableS_per_dataset_ED_bootstrap.csv` |

The Google Sheet "UQ Paper SI and Tables" is the source of truth for the typeset tables.
