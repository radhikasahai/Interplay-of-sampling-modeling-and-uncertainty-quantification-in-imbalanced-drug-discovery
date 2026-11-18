Holdout picks under each decision rule. Counting rule for the summary rows: every listed pick (tied ones included) counts once; RF-family = RF, RF_W, BRF, BRF_W (BRF/BRF_W are listed separately in brackets and counted as UNDER for strategy); degenerate cells are n/a. Cell = pick (in tie order) and the metric(s) under which it is top (or tied top; ties get the lowest rank) among the 12 MFP models on that dataset's holdout set, computed with that same decision rule (0.5 calls, or the stored k-fold MCC / balanced-accuracy threshold applied to holdout). 'top in none' gives the pick's best metric rank.


### 0.5 default

| pick | NEK2_binding | NEK2_inhibition | NEK3_binding | NEK5_binding | NEK9_binding | NEK9_inhibition | all datasets |
|---|---|---|---|---|---|---|---|
| pick 1 | GP_RBF-MFP-UNDER [tier 1, tied]: top in recall, balanced_accuracy | BRF-MFP-UNDER [tier 1, tied]: top in ROC_AUC, AP, recall, balanced_accuracy | BRF-MFP-UNDER [tier 1]: top in ROC_AUC, AP, F1, kappa | BRF-MFP-UNDER [tier 1, tied]: top in recall, balanced_accuracy | BRF_W-MFP-UNDER [tier 1, tied]: top in recall | GP_M-MFP-SMOTE [tier 1, tied]: top in ROC_AUC, recall, precision, specificity, F1, MCC, balanced_accuracy, kappa |  |
| pick 2 | GP_M-MFP-UNDER [tier 1, tied]: top in none (best rank 2 in balanced_accuracy) | RF_W-MFP-ORIG [tier 1, tied]: top in F1, MCC, kappa | GP_M-MFP-UNDER [tier 2, tied]: top in none (best rank 2 in recall) | RF-MFP-SMOTE [tier 1, tied]: top in none (best rank 3 in balanced_accuracy) | GP_M-MFP-UNDER [tier 1, tied]: top in balanced_accuracy | RF-MFP-ORIG [tier 1, tied]: top in ROC_AUC, AP, recall, precision, specificity, F1, MCC, balanced_accuracy, kappa |  |
| pick 3 |  | RF-MFP-SMOTE [tier 2]: top in none (best rank 5 in F1) | RF-MFP-UNDER [tier 2, tied]: top in recall, balanced_accuracy | RF_W-MFP-ORIG [tier 1, tied]: top in ROC_AUC, AP, F1, MCC, kappa | RF-MFP-SMOTE [tier 1, tied]: top in none (best rank 2 in F1) | BRF-MFP-UNDER [tier 1, tied]: top in ROC_AUC, AP, recall |  |
| model family of picks | GP 2 (GP_RBF 1, GP_M 1) | RF-family 3 (BRF 1, RF_W 1, RF 1) | GP 1 (GP_M 1); RF-family 2 (BRF 1, RF 1) | RF-family 3 (BRF 1, RF 1, RF_W 1) | GP 1 (GP_M 1); RF-family 2 (BRF_W 1, RF 1) | GP 1 (GP_M 1); RF-family 2 (RF 1, BRF 1) | GP 5 (GP_M 4, GP_RBF 1); RF-family 12 (RF 5, BRF 4, RF_W 2, BRF_W 1) |
| strategy of picks | UNDER 2 | ORIG 1, UNDER 1, SMOTE 1 | UNDER 3 | ORIG 1, UNDER 1, SMOTE 1 | UNDER 2, SMOTE 1 | ORIG 1, UNDER 1, SMOTE 1 | ORIG 3, UNDER 10, SMOTE 4 |
| most often selecting metric (across all picks in block) | recall (8/17 picks); balanced_accuracy (7/17 picks); ROC_AUC (6/17 picks) |  |  |  |  |  |  |

### MCC threshold

| pick | NEK2_binding | NEK2_inhibition | NEK3_binding | NEK5_binding | NEK9_binding | NEK9_inhibition | all datasets |
|---|---|---|---|---|---|---|---|
| pick 1 | GP_M-MFP-UNDER [tier 1, tied]: top in recall, F1, MCC, balanced_accuracy, kappa | RF-MFP-ORIG [tier 1, tied]: top in recall, balanced_accuracy | GP_RBF-MFP-UNDER [tier 1, tied]: top in recall, balanced_accuracy | RF_W-MFP-ORIG [tier 1]: top in ROC_AUC, AP, recall, F1, MCC, balanced_accuracy, kappa | BRF-MFP-UNDER [tier 1, tied]: top in recall, F1, MCC, balanced_accuracy, kappa | degenerate (all models) |  |
| pick 2 | GP_RBF-MFP-ORIG [tier 1, tied]: top in ROC_AUC, AP, recall, F1, MCC, balanced_accuracy, kappa | GP_RBF-MFP-ORIG [tier 1, tied]: top in recall, balanced_accuracy | BRF-MFP-UNDER [tier 1, tied]: top in ROC_AUC, AP, F1, MCC, kappa |  | RF-MFP-ORIG [tier 1, tied]: top in recall, F1, MCC, balanced_accuracy, kappa |  |  |
| model family of picks | GP 2 (GP_M 1, GP_RBF 1) | GP 1 (GP_RBF 1); RF-family 1 (RF 1) | GP 1 (GP_RBF 1); RF-family 1 (BRF 1) | RF-family 1 (RF_W 1) | RF-family 2 (BRF 1, RF 1) | n/a | GP 4 (GP_RBF 3, GP_M 1); RF-family 5 (RF 2, BRF 2, RF_W 1) |
| strategy of picks | ORIG 1, UNDER 1 | ORIG 2 | UNDER 2 | ORIG 1 | ORIG 1, UNDER 1 | n/a | ORIG 5, UNDER 4 |
| most often selecting metric (across all picks in block) | recall (8/9 picks); balanced_accuracy (8/9 picks); F1 (6/9 picks) |  |  |  |  |  |  |

### BA threshold

| pick | NEK2_binding | NEK2_inhibition | NEK3_binding | NEK5_binding | NEK9_binding | NEK9_inhibition | all datasets |
|---|---|---|---|---|---|---|---|
| pick 1 | GP_RBF-MFP-ORIG [tier 1]: top in ROC_AUC, AP, recall, F1, MCC, balanced_accuracy, kappa | RF_W-MFP-ORIG [tier 1]: top in recall, balanced_accuracy | BRF-MFP-UNDER [tier 1]: top in ROC_AUC, AP, recall, balanced_accuracy | GP_RBF-MFP-SMOTE [tier 1, tied]: top in recall, precision, specificity, F1, MCC, balanced_accuracy, kappa | GP_M-MFP-UNDER [tier 1]: top in recall | RF-MFP-ORIG [tier 1]: top in ROC_AUC, AP, recall, precision, specificity, F1, MCC, balanced_accuracy, kappa |  |
| pick 2 |  |  |  | RF_W-MFP-ORIG [tier 1, tied]: top in ROC_AUC, AP, recall, precision, specificity, F1, MCC, balanced_accuracy, kappa | RF-MFP-ORIG [tier 2]: top in precision, specificity, F1, MCC, balanced_accuracy, kappa |  |  |
| model family of picks | GP 1 (GP_RBF 1) | RF-family 1 (RF_W 1) | RF-family 1 (BRF 1) | GP 1 (GP_RBF 1); RF-family 1 (RF_W 1) | GP 1 (GP_M 1); RF-family 1 (RF 1) | RF-family 1 (RF 1) | GP 3 (GP_RBF 2, GP_M 1); RF-family 5 (RF_W 2, RF 2, BRF 1) |
| strategy of picks | ORIG 1 | ORIG 1 | UNDER 1 | ORIG 1, SMOTE 1 | ORIG 1, UNDER 1 | ORIG 1 | ORIG 5, UNDER 2, SMOTE 1 |
| most often selecting metric (across all picks in block) | recall (7/8 picks); balanced_accuracy (7/8 picks); F1 (5/8 picks) |  |  |  |  |  |  |
