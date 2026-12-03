# paper_results

Model results behind the paper figures and SI tables. All metrics use the 0.5 probability threshold. Models are the
24 configurations per dataset (RF, RF-W, BRF, BRF-W, GP-M, GP-RBF with ORIG, UNDER and SMOTE training sets) on MFP and MOE features;
the paper reports the 9 MFP configurations carried forward to final models.

`NEK` is one of NEK2_binding, NEK3_binding, NEK5_binding, NEK9_binding, NEK2_inhibition, NEK9_inhibition.
`strategy` is ORIG, UNDER or SMOTE; `model_spec` is RF, RF_W, BRF, BRF_W, GP_M or GP_RBF; `feat_type` is MFP or MOE.

## Files

| File | Rows | What it holds | Paper item |
| --- | --- | --- | --- |
| `all_RF_kfold_val_results.csv`, `all_GP_kfold_val_results.csv` | one per NEK × configuration × fold × iteration (10 repeats × 5 folds) | Validation-fold metrics from repeated stratified 5-fold cross-validation on the 80% training partition | Fig 4, §4.2, Tables S4 to S6 |
| `all_{RF,GP}_prod_train_results.csv` | one per NEK × configuration | Final-model metrics on the training partition | not in the paper |
| `all_{RF,GP}_prod_holdout_results.csv` | one per NEK × configuration | Final-model metrics on the 20% holdout set | Table 3, Fig 5, Tables S7 and S8 |
| `all_{RF,GP}_prod_external_results.csv` | one per NEK × configuration | Final-model metrics on the NanoBRET external set (387 shared compounds; NEK2 and NEK9 binding and inhibition models are scored on the same NanoBRET dataset) | Table 3, Fig 5, Tables S7 and S8 |
| `all_{RF,GP}_prod_{train,holdout,external}_preds.csv` | one per compound × configuration | Per-compound predictions, class probabilities, uncertainty (`pred_prob_std_class1`, `prob_se_class1`, `pred_entropy`), applicability-domain distance (`ADdist`), true label and outcome (`prediction_type`: TP, TN, FP, FN) | Figs 6 to 8, Tables 4, S9, S10 |

The external prediction files contain the NanoBRET structures (`base_rdkit_smiles`); see the release plan before making the repository public.

## Result file columns

| Column | Meaning |
| --- | --- |
| `cm`, `TN`, `FP`, `FN`, `TP` | Confusion matrix as `[TN, FP, FN, TP]` and its four counts |
| `recall`, `specificity`, `1-specificity`, `accuracy`, `balanced_accuracy`, `f1`, `MCC` | Standard classification metrics at the 0.5 threshold |
| `precision` | TP / (TP + FP); empty (undefined) when nothing is predicted positive. Averages and tables use only the rows where it is defined |
| `precision_defined` | Identical to `precision` (kept for backward compatibility) |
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
| S3A, S3B nearest-neighbor Tanimoto distances | `fig_2_3.ipynb` | `table_S3A_nn_tanimoto_medians.csv`, `table_S3B_nn_actives_summary.csv`, `table_S3B_nn_actives_per_compound.csv` |
| S4, S5 cross-validation per dataset and pooled | `fig_4.ipynb` | `table_S4_kfold_per_dataset.csv`, `table_S5_kfold_pooled.csv` |
| S6 cross-validation paired differences vs matched ORIG model | `fig_4.ipynb` | shown in the notebook (no CSV) |
| S7, S8 final models per dataset and by endpoint | `table_3_fig_5.ipynb` | `table_S7_final_per_dataset.csv`, `../table_S8_final_binding_vs_inhibition.csv` |
| S9 uncertainty per dataset | `fig_6.ipynb` | `table_S9_uncertainty_per_dataset.csv` |
| S10 consistent false positives and false negatives per dataset and split | `fig_7.ipynb` | `table_S10_consistent_fp_fn.csv` |
| S11 ED-AUROC per dataset | `fig_8_table_4.ipynb` | `table_S11_ed_auroc_per_dataset.csv` |

The Google Sheet "UQ Paper SI and Tables" is the source of truth for the typeset tables.
