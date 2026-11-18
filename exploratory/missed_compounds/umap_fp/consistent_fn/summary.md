# Consistent false negatives (true actives called inactive by >= k of the 12 MFP production models, stored default call)

Models: 12 MFP production models; 'ORIG-set models' (6) = RF, RF_W, BRF, BRF_W, GP_M, GP_RBF trained on the ORIG set (BRF / BRF_W use the ORIG train set in the files; the earlier tables label them UNDER), 'UNDER+SMOTE models' (6) = RF, GP_M, GP_RBF on UNDER and SMOTE. Similarity = Tanimoto similarity (Morgan r2 2048), distance = 1 - similarity. ADI = unclipped z-score Tanimoto-distance ADI (higher = farther from the training set), mean over the 12 models. Cluster = label-free Butina 0.6 on the pooled train + holdout + external set of the dataset (fig_7.ipynb). Reconciliation: k = 12 equals the earlier `actives_missed_by_all12MFP` in `tables/consensus_summary.csv` for every dataset and split.


**Regrouping note (latest):** model groups are now ORIG = RF, RF_W, GP_M, GP_RBF on the ORIG train set (4 models); UNDER = RF, GP_M, GP_RBF on UNDER + BRF + BRF_W (5 models); SMOTE = RF, GP_M, GP_RBF on SMOTE (3 models). BRF / BRF_W's stored ADI is relative to the ORIG train set in the files. The histogram csv was overwritten with these groups (columns: 0..12 = number of models in the group missing the active; `n_models` = group size); `fraction_of_actives_missed_by_group.csv` has the mean fraction of actives missed per group; matched FN vs FP comparison: `fn_vs_fp_matched_threshold.csv/.md`.

## Actives missed by >= k of 12 (denominator = n_actives)
| split | dataset | n_actives | missed_by_>=12/12 | missed_by_>=11/12 | missed_by_>=10/12 | missed_by_>=9/12 | missed_by_>=8/12 | missed_by_>=7/12 | missed_by_>=6/12 |
|---|---|---|---|---|---|---|---|---|---|
| external | NEK2_binding | 31 | 0 | 4 | 4 | 16 | 24 | 30 | 30 |
| external | NEK2_inhibition | 31 | 0 | 0 | 0 | 0 | 2 | 21 | 28 |
| external | NEK3_binding | 27 | 0 | 0 | 0 | 0 | 1 | 14 | 17 |
| external | NEK5_binding | 89 | 2 | 3 | 3 | 5 | 6 | 18 | 53 |
| external | NEK9_binding | 32 | 0 | 0 | 0 | 1 | 4 | 20 | 25 |
| external | NEK9_inhibition | 32 | 2 | 7 | 9 | 12 | 17 | 27 | 29 |
| holdout | NEK2_binding | 11 | 1 | 2 | 3 | 3 | 5 | 8 | 9 |
| holdout | NEK2_inhibition | 27 | 1 | 1 | 1 | 1 | 1 | 4 | 4 |
| holdout | NEK3_binding | 16 | 0 | 2 | 3 | 5 | 7 | 12 | 12 |
| holdout | NEK5_binding | 20 | 1 | 1 | 1 | 1 | 1 | 4 | 5 |
| holdout | NEK9_binding | 12 | 0 | 1 | 1 | 1 | 2 | 5 | 7 |
| holdout | NEK9_inhibition | 7 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## Actives missed by >= 8/12: per dataset summary
| split | dataset | n | mean_nn_train_active_similarity | median_similarity | mean_ADI | n_clusters | top_cluster_counts |
|---|---|---|---|---|---|---|---|
| external | NEK2_binding | 24 | 0.37 | 0.39 | 0.76 | 5 | {8: np.int64(16), 3: np.int64(4), 6: np.int64(2), 190: np.int64(1)} |
| external | NEK2_inhibition | 2 | 0.25 | 0.25 | 1.5 | 2 | {301: np.int64(1), 22: np.int64(1)} |
| external | NEK3_binding | 1 | 0.7 | 0.7 | -0.26 | 1 | {0: np.int64(1)} |
| external | NEK5_binding | 6 | 0.24 | 0.24 | 1.29 | 5 | {8: np.int64(2), 264: np.int64(1), 6: np.int64(1), 170: np.int64(1)} |
| external | NEK9_binding | 4 | 0.31 | 0.32 | 0.77 | 3 | {8: np.int64(2), 191: np.int64(1), 3: np.int64(1)} |
| external | NEK9_inhibition | 17 | 0.41 | 0.4 | 1.27 | 4 | {4: np.int64(13), 1: np.int64(2), 0: np.int64(1), 93: np.int64(1)} |
| holdout | NEK2_binding | 5 | 0.42 | 0.3 | 0.14 | 5 | {131: np.int64(1), 116: np.int64(1), 48: np.int64(1), 93: np.int64(1)} |
| holdout | NEK2_inhibition | 1 | 0.32 | 0.32 | 0.4 | 1 | {33: np.int64(1)} |
| holdout | NEK3_binding | 7 | 0.44 | 0.42 | -0.11 | 7 | {0: np.int64(1), 23: np.int64(1), 108: np.int64(1), 1: np.int64(1)} |
| holdout | NEK5_binding | 1 | 0.23 | 0.23 | 1.04 | 1 | {282: np.int64(1)} |
| holdout | NEK9_binding | 2 | 0.3 | 0.3 | 0.48 | 2 | {157: np.int64(1), 18: np.int64(1)} |

## Nearest-train-active similarity: missed (>=8/12) vs other actives
| split | dataset | n_actives | mean_sim_all_actives | mean_sim_missed_ge8 | mean_sim_other_actives |
|---|---|---|---|---|---|
| external | NEK2_binding | 31 | 0.4 | 0.37 | 0.5 |
| external | NEK2_inhibition | 31 | 0.38 | 0.25 | 0.39 |
| external | NEK3_binding | 27 | 0.53 | 0.7 | 0.52 |
| external | NEK5_binding | 89 | 0.44 | 0.24 | 0.46 |
| external | NEK9_binding | 32 | 0.46 | 0.31 | 0.48 |
| external | NEK9_inhibition | 32 | 0.43 | 0.41 | 0.45 |
| holdout | NEK2_binding | 11 | 0.52 | 0.42 | 0.6 |
| holdout | NEK2_inhibition | 27 | 0.75 | 0.32 | 0.76 |
| holdout | NEK3_binding | 16 | 0.56 | 0.44 | 0.66 |
| holdout | NEK5_binding | 20 | 0.7 | 0.23 | 0.72 |
| holdout | NEK9_binding | 12 | 0.66 | 0.3 | 0.73 |
| holdout | NEK9_inhibition | 7 | 0.82 |  | 0.82 |

## The actives missed by >= 8/12
| split | dataset | compound_id | n_models_missing | cluster_06 | value | nearest_train_active | nearest_train_active_tanimoto_similarity | nearest_train_active_distance | mean_ADI |
|---|---|---|---|---|---|---|---|---|---|
| external | NEK2_binding | SMDC_1191020 | 11 | 6 | 6.55 pIC50 | kdb_2156 | 0.299 | 0.701 | 0.69 |
| external | NEK2_binding | SMDC_1191199 | 9 | 190 | 6.30 pIC50 | kdb_2156 | 0.222 | 0.778 | 1.16 |
| external | NEK2_binding | SMDC_1191202 | 8 | 188 | 6.02 pIC50 | kdb_2823 | 0.28 | 0.72 | 0.86 |
| external | NEK2_binding | SMDC_1191212 | 9 | 8 | 6.93 pIC50 | kdb_2840 | 0.416 | 0.584 | 0.73 |
| external | NEK2_binding | SMDC_1191213 | 9 | 8 | 6.08 pIC50 | kdb_2840 | 0.402 | 0.598 | 0.8 |
| external | NEK2_binding | SMDC_1191214 | 9 | 8 | 6.04 pIC50 | kdb_2840 | 0.415 | 0.585 | 0.81 |
| external | NEK2_binding | SMDC_1191218 | 8 | 8 | 6.42 pIC50 | kdb_2840 | 0.375 | 0.625 | 0.76 |
| external | NEK2_binding | SMDC_1191219 | 9 | 3 | 6.27 pIC50 | kdb_2840 | 0.44 | 0.56 | 0.56 |
| external | NEK2_binding | SMDC_1191220 | 8 | 8 | 6.83 pIC50 | kdb_2840 | 0.379 | 0.621 | 0.7 |
| external | NEK2_binding | SMDC_1191221 | 8 | 8 | 6.77 pIC50 | kdb_2840 | 0.391 | 0.609 | 0.74 |
| external | NEK2_binding | SMDC_1191222 | 9 | 8 | 7.07 pIC50 | kdb_2840 | 0.398 | 0.602 | 0.79 |
| external | NEK2_binding | SMDC_1191223 | 11 | 3 | 6.68 pIC50 | kdb_2840 | 0.44 | 0.56 | 0.37 |
| external | NEK2_binding | SMDC_1191224 | 9 | 8 | 6.21 pIC50 | kdb_2840 | 0.391 | 0.609 | 0.82 |
| external | NEK2_binding | SMDC_1191225 | 9 | 3 | 6.00 pIC50 | kdb_2840 | 0.435 | 0.565 | 0.5 |
| external | NEK2_binding | SMDC_1191226 | 8 | 8 | 6.78 pIC50 | kdb_2840 | 0.387 | 0.613 | 0.77 |
| external | NEK2_binding | SMDC_1191227 | 8 | 8 | 6.53 pIC50 | kdb_2840 | 0.441 | 0.559 | 0.64 |
| external | NEK2_binding | SMDC_1191228 | 9 | 8 | 6.16 pIC50 | kdb_2840 | 0.301 | 0.699 | 0.99 |
| external | NEK2_binding | SMDC_1191229 | 11 | 8 | 6.13 pIC50 | kdb_2840 | 0.292 | 0.708 | 0.98 |
| external | NEK2_binding | SMDC_1191237 | 9 | 8 | 7.12 pIC50 | kdb_2840 | 0.389 | 0.611 | 0.78 |
| external | NEK2_binding | SMDC_1191290 | 11 | 6 | 6.00 pIC50 | kdb_2156 | 0.295 | 0.705 | 0.69 |
| external | NEK2_binding | SMDC_1191397 | 8 | 8 | 6.03 pIC50 | kdb_2863 | 0.289 | 0.711 | 0.88 |
| external | NEK2_binding | SMDC_1191438 | 9 | 8 | 6.80 pIC50 | kdb_2840 | 0.402 | 0.598 | 0.79 |
| external | NEK2_binding | SMDC_1191439 | 9 | 3 | 6.15 pIC50 | kdb_2840 | 0.465 | 0.535 | 0.49 |
| external | NEK2_binding | SMDC_1191440 | 8 | 8 | 6.91 pIC50 | kdb_2840 | 0.385 | 0.615 | 0.83 |
| external | NEK2_inhibition | SMDC_1191199 | 8 | 301 | 6.30 pIC50 | kdb_3751 | 0.245 | 0.755 | 1.58 |
| external | NEK2_inhibition | SMDC_1191441 | 8 | 22 | 6.28 pIC50 | kdb_832 | 0.248 | 0.752 | 1.43 |
| external | NEK3_binding | SMDC_1191159 | 8 | 0 | 6.15 pIC50 | kdb_221 | 0.696 | 0.304 | -0.26 |
| external | NEK5_binding | SMDC_1191058 | 12 | 264 | 6.44 pIC50 | kdb_2894 | 0.18 | 0.82 | 1.59 |
| external | NEK5_binding | SMDC_1191151 | 11 | 6 | 6.38 pIC50 | kdb_1628 | 0.247 | 0.753 | 1.18 |
| external | NEK5_binding | SMDC_1191199 | 9 | 170 | 6.03 pIC50 | kdb_2254 | 0.214 | 0.786 | 1.46 |
| external | NEK5_binding | SMDC_1191231 | 9 | 8 | 8.07 pIC50 | kdb_2593 | 0.272 | 0.728 | 1.14 |
| external | NEK5_binding | SMDC_1191233 | 8 | 8 | 6.61 pIC50 | kdb_2840 | 0.312 | 0.688 | 0.9 |
| external | NEK5_binding | SMDC_1191433 | 12 | 76 | 6.64 pIC50 | kdb_2574 | 0.239 | 0.761 | 1.47 |
| external | NEK9_binding | SMDC_1191199 | 8 | 191 | 6.61 pIC50 | kdb_89 | 0.257 | 0.743 | 1.33 |
| external | NEK9_binding | SMDC_1191223 | 9 | 3 | 6.75 pIC50 | kdb_2524 | 0.341 | 0.659 | 0.29 |
| external | NEK9_binding | SMDC_1191227 | 8 | 8 | 7.18 pIC50 | kdb_2524 | 0.36 | 0.64 | 0.5 |
| external | NEK9_binding | SMDC_1191231 | 8 | 8 | 6.37 pIC50 | kdb_2581 | 0.299 | 0.701 | 0.95 |
| external | NEK9_inhibition | SMDC_1190999 | 8 | 1 | 6.07 pIC50 | kdb_3215 | 0.644 | 0.356 | -0.09 |
| external | NEK9_inhibition | SMDC_1191002 | 8 | 1 | 6.06 pIC50 | kdb_3215 | 0.65 | 0.35 | 0.23 |
| external | NEK9_inhibition | SMDC_1191160 | 12 | 0 | 6.04 pIC50 | kdb_3763 | 0.354 | 0.646 | 1.34 |
| external | NEK9_inhibition | SMDC_1191199 | 11 | 93 | 6.61 pIC50 | kdb_3751 | 0.245 | 0.755 | 2.01 |
| external | NEK9_inhibition | SMDC_1191218 | 8 | 4 | 6.21 pIC50 | kdb_3400 | 0.438 | 0.562 | 1.21 |
| external | NEK9_inhibition | SMDC_1191219 | 9 | 4 | 6.19 pIC50 | kdb_3400 | 0.386 | 0.614 | 1.39 |
| external | NEK9_inhibition | SMDC_1191220 | 10 | 4 | 6.98 pIC50 | kdb_3400 | 0.386 | 0.614 | 1.37 |
| external | NEK9_inhibition | SMDC_1191221 | 11 | 4 | 7.02 pIC50 | kdb_3400 | 0.4 | 0.6 | 1.36 |
| external | NEK9_inhibition | SMDC_1191222 | 11 | 4 | 7.20 pIC50 | kdb_3400 | 0.462 | 0.538 | 1.34 |
| external | NEK9_inhibition | SMDC_1191223 | 9 | 4 | 6.75 pIC50 | kdb_3400 | 0.386 | 0.614 | 1.32 |
| external | NEK9_inhibition | SMDC_1191224 | 9 | 4 | 6.66 pIC50 | kdb_3400 | 0.455 | 0.545 | 1.33 |
| external | NEK9_inhibition | SMDC_1191226 | 11 | 4 | 6.77 pIC50 | kdb_3400 | 0.395 | 0.605 | 1.4 |
| external | NEK9_inhibition | SMDC_1191231 | 12 | 4 | 6.37 pIC50 | kdb_3752 | 0.261 | 0.739 | 1.77 |
| external | NEK9_inhibition | SMDC_1191290 | 8 | 4 | 6.22 pIC50 | kdb_3400 | 0.346 | 0.654 | 1.42 |
| external | NEK9_inhibition | SMDC_1191397 | 8 | 4 | 6.92 pIC50 | kdb_3400 | 0.354 | 0.646 | 1.51 |
| external | NEK9_inhibition | SMDC_1191439 | 10 | 4 | 6.71 pIC50 | kdb_3400 | 0.41 | 0.59 | 1.32 |
| external | NEK9_inhibition | SMDC_1191440 | 11 | 4 | 7.08 pIC50 | kdb_3400 | 0.427 | 0.573 | 1.44 |
| holdout | NEK2_binding | kdb_2155 | 8 | 131 | 98% binding | kdb_2156 | 0.617 | 0.383 | 0.54 |
| holdout | NEK2_binding | kdb_2288 | 11 | 116 | 53% binding | kdb_51 | 0.2 | 0.8 | 0.32 |
| holdout | NEK2_binding | kdb_2404 | 12 | 48 | 83% binding | kdb_2696 | 0.2 | 0.8 | -0.33 |
| holdout | NEK2_binding | kdb_2524 | 10 | 93 | 70% binding | kdb_2840 | 0.295 | 0.705 | 0.95 |
| holdout | NEK2_binding | kdb_2740 | 8 | 3 | 78% binding | kdb_2840 | 0.795 | 0.205 | -0.77 |
| holdout | NEK2_inhibition | kdb_1002 | 12 | 33 | 60% inhibition | kdb_1037 | 0.317 | 0.683 | 0.4 |
| holdout | NEK3_binding | kdb_2100 | 8 | 0 | 94% binding | kdb_2092 | 0.578 | 0.422 | -0.59 |
| holdout | NEK3_binding | kdb_2133 | 11 | 23 | 52% binding | kdb_2132 | 0.724 | 0.276 | -1.72 |
| holdout | NEK3_binding | kdb_2363 | 11 | 108 | 54% binding | kdb_2092 | 0.264 | 0.736 | -0.04 |
| holdout | NEK3_binding | kdb_2430 | 8 | 1 | 96% binding | kdb_2823 | 0.5 | 0.5 | -0.36 |
| holdout | NEK3_binding | kdb_2955 | 9 | 12 | 70% binding | kdb_2095 | 0.419 | 0.581 | -0.41 |
| holdout | NEK3_binding | kdb_3056 | 9 | 316 | 96% binding | kdb_3055 | 0.324 | 0.676 | 1.34 |
| holdout | NEK3_binding | kdb_3486 | 10 | 198 | 56% binding | kdb_3026 | 0.236 | 0.764 | 0.99 |
| holdout | NEK5_binding | kdb_2439 | 12 | 282 | 59% binding | kdb_2220 | 0.227 | 0.773 | 1.04 |
| holdout | NEK9_binding | kdb_2110 | 11 | 157 | 94% binding | kdb_2430 | 0.212 | 0.788 | 0.97 |
| holdout | NEK9_binding | kdb_2903 | 8 | 18 | 53% binding | kdb_2762 | 0.384 | 0.616 | 0.0 |

## Mean fraction of actives missed per model group
| split | dataset | n_actives | ORIG_frac_missed | UNDER_frac_missed | SMOTE_frac_missed | all12_frac_missed |
|---|---|---|---|---|---|---|
| external | NEK2_binding | 31 | 0.98 | 0.31 | 0.97 | 0.7 |
| external | NEK2_inhibition | 31 | 0.98 | 0.02 | 0.88 | 0.55 |
| external | NEK3_binding | 27 | 0.85 | 0.01 | 0.72 | 0.47 |
| external | NEK5_binding | 89 | 0.88 | 0.04 | 0.58 | 0.46 |
| external | NEK9_binding | 32 | 0.94 | 0.04 | 0.74 | 0.51 |
| external | NEK9_inhibition | 32 | 1.0 | 0.36 | 0.8 | 0.68 |
| holdout | NEK2_binding | 11 | 0.93 | 0.26 | 0.85 | 0.63 |
| holdout | NEK2_inhibition | 27 | 0.52 | 0.04 | 0.21 | 0.24 |
| holdout | NEK3_binding | 16 | 0.92 | 0.21 | 0.77 | 0.59 |
| holdout | NEK5_binding | 20 | 0.66 | 0.05 | 0.27 | 0.31 |
| holdout | NEK9_binding | 12 | 0.83 | 0.08 | 0.75 | 0.5 |
| holdout | NEK9_inhibition | 7 | 0.46 | 0.0 | 0.0 | 0.16 |
