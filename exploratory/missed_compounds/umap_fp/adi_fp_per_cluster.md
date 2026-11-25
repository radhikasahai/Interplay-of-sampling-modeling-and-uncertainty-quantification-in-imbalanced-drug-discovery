# ADI of the consistent false positives per Butina cluster (NEK3 binding, MFP production models)

ADI = unclipped z-score applicability-domain index: mean Tanimoto fingerprint distance (1 - Tanimoto) to the 7 nearest training compounds, z-scored against the training set's own self-excluded values, so 0 = typical spacing among training compounds and **higher ADI = farther from the training set**; the paper's in-range convention is ADI <= 1. Values are the stored `ADdist` column of `paper_results/all_{RF,GP}_prod_external_preds.csv` (recomputed on branch akp_uq_adi; relative to the training set each model saw, so ORIG / UNDER (undersampled set) / SMOTE differ; BRF and BRF_W use the ORIG training set). Clusters: pooled label-free Butina 0.6 (fig_7.ipynb); FPs: external true inactives called active by >= 10 of 12 MFP models. n_values = compounds x models; `mean_sd_across_models` = per-compound SD across models (0 within one training set, because ADI does not depend on the classifier); `mean_prob_SD` = mean class-1 probability SD (external compounds only). Train rows use each model's own train-set values.

| ADI_training_set | group | n_compounds | n_values | mean | median | sd_across_all | mean_sd_across_models | min | max | frac_le0 | frac_le1 | mean_prob_SD |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | FP cluster 0 | 14.0 | 168.0 | -0.75 | -0.3 | 0.95 | 0.98 | -2.51 | 0.23 | 0.91 | 1.0 | 0.27 |
| ORIG | FP cluster 0 | 14.0 | 84.0 | -0.29 | -0.3 | 0.07 | 0.0 | -0.4 | -0.15 | 1.0 | 1.0 | 0.3 |
| UNDER | FP cluster 0 | 14.0 | 42.0 | -2.37 | -2.4 | 0.1 | 0.0 | -2.51 | -2.14 | 1.0 | 1.0 | 0.19 |
| SMOTE | FP cluster 0 | 14.0 | 42.0 | -0.03 | -0.08 | 0.11 | 0.0 | -0.17 | 0.23 | 0.64 | 1.0 | 0.31 |
| all | FP cluster 1 | 8.0 | 96.0 | -1.14 | -0.66 | 1.01 | 1.02 | -3.32 | -0.07 | 1.0 | 1.0 | 0.28 |
| ORIG | FP cluster 1 | 8.0 | 48.0 | -0.75 | -0.66 | 0.21 | 0.0 | -1.07 | -0.5 | 1.0 | 1.0 | 0.31 |
| UNDER | FP cluster 1 | 8.0 | 24.0 | -2.8 | -2.67 | 0.31 | 0.0 | -3.32 | -2.48 | 1.0 | 1.0 | 0.2 |
| SMOTE | FP cluster 1 | 8.0 | 24.0 | -0.27 | -0.21 | 0.16 | 0.0 | -0.53 | -0.07 | 1.0 | 1.0 | 0.29 |
| all | FP cluster 21 | 1.0 | 12.0 | -0.97 | -1.21 | 0.46 | 0.46 | -1.25 | -0.2 | 1.0 | 1.0 | 0.28 |
| ORIG | FP cluster 21 | 1.0 | 6.0 | -1.25 | -1.25 | 0.0 | 0.0 | -1.25 | -1.25 | 1.0 | 1.0 | 0.31 |
| UNDER | FP cluster 21 | 1.0 | 3.0 | -1.17 | -1.17 | 0.0 | 0.0 | -1.17 | -1.17 | 1.0 | 1.0 | 0.23 |
| SMOTE | FP cluster 21 | 1.0 | 3.0 | -0.2 | -0.2 | 0.0 | 0.0 | -0.2 | -0.2 | 1.0 | 1.0 | 0.28 |
| all | all 23 FPs | 23.0 | 276.0 | -0.89 | -0.38 | 0.97 | 0.97 | -3.32 | 0.23 | 0.95 | 1.0 | 0.27 |
| ORIG | all 23 FPs | 23.0 | 138.0 | -0.49 | -0.34 | 0.3 | 0.0 | -1.25 | -0.15 | 1.0 | 1.0 | 0.3 |
| UNDER | all 23 FPs | 23.0 | 69.0 | -2.46 | -2.45 | 0.4 | 0.0 | -3.32 | -1.17 | 1.0 | 1.0 | 0.19 |
| SMOTE | all 23 FPs | 23.0 | 69.0 | -0.12 | -0.1 | 0.17 | 0.0 | -0.53 | 0.23 | 0.78 | 1.0 | 0.3 |
| all | ext inactive (called inactive), clusters 0/1/21 | 71.0 | 852.0 | -0.31 | -0.06 | 0.9 | 0.84 | -2.62 | 1.35 | 0.56 | 0.99 | 0.31 |
| ORIG | ext inactive (called inactive), clusters 0/1/21 | 71.0 | 426.0 | 0.02 | -0.05 | 0.3 | 0.0 | -0.76 | 0.84 | 0.62 | 1.0 | 0.31 |
| UNDER | ext inactive (called inactive), clusters 0/1/21 | 71.0 | 213.0 | -1.67 | -1.94 | 0.63 | 0.0 | -2.62 | 0.07 | 0.99 | 1.0 | 0.27 |
| SMOTE | ext inactive (called inactive), clusters 0/1/21 | 71.0 | 213.0 | 0.4 | 0.33 | 0.31 | 0.0 | -0.14 | 1.35 | 0.03 | 0.94 | 0.34 |
| all | ext active, clusters 0/1/21 | 12.0 | 144.0 | -0.7 | -0.17 | 1.09 | 1.0 | -3.77 | 0.77 | 0.6 | 1.0 | 0.28 |
| ORIG | ext active, clusters 0/1/21 | 12.0 | 72.0 | -0.29 | -0.12 | 0.44 | 0.0 | -1.11 | 0.11 | 0.58 | 1.0 | 0.3 |
| UNDER | ext active, clusters 0/1/21 | 12.0 | 36.0 | -2.32 | -2.11 | 0.77 | 0.0 | -3.77 | -1.32 | 1.0 | 1.0 | 0.22 |
| SMOTE | ext active, clusters 0/1/21 | 12.0 | 36.0 | 0.11 | 0.18 | 0.37 | 0.0 | -0.63 | 0.77 | 0.25 | 1.0 | 0.3 |
| all | other ext inactive | 266.0 | 3192.0 | 0.53 | 0.69 | 0.8 | 0.46 | -1.76 | 1.89 | 0.22 | 0.68 | 0.26 |
| ORIG | other ext inactive | 266.0 | 1596.0 | 0.49 | 0.75 | 0.85 | 0.0 | -1.76 | 1.71 | 0.21 | 0.69 | 0.23 |
| UNDER | other ext inactive | 266.0 | 798.0 | 0.08 | 0.15 | 0.61 | 0.0 | -1.7 | 1.34 | 0.41 | 0.96 | 0.36 |
| SMOTE | other ext inactive | 266.0 | 798.0 | 1.06 | 1.18 | 0.5 | 0.0 | -0.2 | 1.89 | 0.04 | 0.37 | 0.19 |
| all | other ext active | 15.0 | 180.0 | 0.52 | 0.73 | 0.54 | 0.51 | -0.98 | 1.44 | 0.23 | 0.82 | 0.31 |
| ORIG | other ext active | 15.0 | 90.0 | 0.68 | 0.74 | 0.21 | 0.0 | 0.31 | 1.08 | 0.0 | 0.93 | 0.3 |
| UNDER | other ext active | 15.0 | 45.0 | -0.29 | -0.2 | 0.33 | 0.0 | -0.98 | 0.3 | 0.93 | 1.0 | 0.35 |
| SMOTE | other ext active | 15.0 | 45.0 | 0.98 | 1.02 | 0.22 | 0.0 | 0.38 | 1.44 | 0.0 | 0.4 | 0.3 |
| all | ORIG train members of clusters 0/1/21 (own training set, self-excluded) | 33.0 | 342.0 | -0.43 | -0.17 | 0.79 | 0.61 | -2.9 | 0.88 | 0.63 | 1.0 |  |
| ORIG | ORIG train members of clusters 0/1/21 (own training set, self-excluded) | 33.0 | 198.0 | -0.44 | -0.38 | 0.53 | 0.0 | -1.39 | 0.28 | 0.73 | 1.0 |  |
| UNDER | ORIG train members of clusters 0/1/21 (own training set, self-excluded) | 15.0 | 45.0 | -1.66 | -1.67 | 0.88 | 0.0 | -2.9 | 0.19 | 0.87 | 1.0 |  |
| SMOTE | ORIG train members of clusters 0/1/21 (own training set, self-excluded) | 33.0 | 99.0 | 0.16 | 0.14 | 0.46 | 0.0 | -0.97 | 0.88 | 0.33 | 1.0 |  |
