# Fingerprint distance from each consistent FP to its nearest TRAIN ACTIVE (NEK3 binding)

**Fingerprint distance = 1 - Tanimoto similarity** (Morgan radius 2, 2048 bits); the similarity columns give the same numbers as Tanimoto similarity (1 - distance). FPs = the 23 consistent FPs of `fig_7.ipynb` (external true inactives called active by >= 10 of 12 MFP models), grouped by pooled Butina 0.6 cluster (0, 1, 21).

Which training set: ORIG and BRF/BRF_W use the real train set (65 actives). UNDER keeps **all 65 real actives** (it only undersamples the inactives, 130 train compounds), so the nearest-train-active distance for UNDER is identical to ORIG; SMOTE (a) = the same real actives, identical again. SMOTE (b) uses the SMOTE-resampled training set read from `datasets/SMOTE/NEK3_binding_MFP_SMOTE.csv` (1058 actives = 65 real + 993 synthetic, binary fingerprints; real rows checked equal to the Morgan bits). Train reference groups use the nearest OTHER train active / self-excluded.

**Note: two FPs are Morgan-identical to a train active (distance 0):** SMDC_1191216 (cluster 21) vs kdb_3023 (the opposite stereo-centre of the same compound; Morgan bits ignore chirality) and SMDC_972932 (cluster 0) vs kdb_191 (the same structure with the proline stereocentre specified).

| group | measure | n | mean_distance | median_distance | min_distance | max_distance | mean_similarity | median_similarity | min_similarity | max_similarity |
|---|---|---|---|---|---|---|---|---|---|---|
| consistent FPs, cluster 0 | nearest REAL train active (= ORIG = UNDER = SMOTE (a)) | 14 | 0.23 | 0.24 | 0.0 | 0.34 | 0.77 | 0.76 | 0.66 | 1.0 |
| consistent FPs, cluster 0 | nearest SMOTE-train active incl. synthetic (SMOTE (b)) | 14 | 0.23 | 0.24 | 0.0 | 0.31 | 0.77 | 0.76 | 0.69 | 1.0 |
| consistent FPs, cluster 0 | nearest train INACTIVE (context, FPs only) | 14 | 0.59 | 0.59 | 0.57 | 0.62 | 0.41 | 0.41 | 0.38 | 0.43 |
| consistent FPs, cluster 1 | nearest REAL train active (= ORIG = UNDER = SMOTE (a)) | 8 | 0.29 | 0.3 | 0.14 | 0.38 | 0.71 | 0.7 | 0.62 | 0.86 |
| consistent FPs, cluster 1 | nearest SMOTE-train active incl. synthetic (SMOTE (b)) | 8 | 0.22 | 0.24 | 0.14 | 0.28 | 0.78 | 0.76 | 0.72 | 0.86 |
| consistent FPs, cluster 1 | nearest train INACTIVE (context, FPs only) | 8 | 0.35 | 0.35 | 0.27 | 0.45 | 0.65 | 0.65 | 0.55 | 0.73 |
| consistent FPs, cluster 21 | nearest REAL train active (= ORIG = UNDER = SMOTE (a)) | 1 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| consistent FPs, cluster 21 | nearest SMOTE-train active incl. synthetic (SMOTE (b)) | 1 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| consistent FPs, cluster 21 | nearest train INACTIVE (context, FPs only) | 1 | 0.33 | 0.33 | 0.33 | 0.33 | 0.67 | 0.67 | 0.67 | 0.67 |
| consistent FPs, all 23 | nearest REAL train active (= ORIG = UNDER = SMOTE (a)) | 23 | 0.24 | 0.25 | 0.0 | 0.38 | 0.76 | 0.75 | 0.62 | 1.0 |
| consistent FPs, all 23 | nearest SMOTE-train active incl. synthetic (SMOTE (b)) | 23 | 0.22 | 0.23 | 0.0 | 0.31 | 0.78 | 0.77 | 0.69 | 1.0 |
| consistent FPs, all 23 | nearest train INACTIVE (context, FPs only) | 23 | 0.5 | 0.58 | 0.27 | 0.62 | 0.5 | 0.42 | 0.38 | 0.73 |
| ext inactives in clusters 0/1/21, called inactive | nearest REAL train active (= ORIG = UNDER = SMOTE (a)) | 71 | 0.36 | 0.35 | 0.16 | 0.61 | 0.64 | 0.65 | 0.39 | 0.84 |
| ext inactives in clusters 0/1/21, called inactive | nearest SMOTE-train active incl. synthetic (SMOTE (b)) | 71 | 0.33 | 0.31 | 0.16 | 0.61 | 0.67 | 0.69 | 0.39 | 0.84 |
| all other ext inactives (not FPs) | nearest REAL train active (= ORIG = UNDER = SMOTE (a)) | 337 | 0.63 | 0.69 | 0.16 | 0.84 | 0.37 | 0.31 | 0.16 | 0.84 |
| all other ext inactives (not FPs) | nearest SMOTE-train active incl. synthetic (SMOTE (b)) | 337 | 0.6 | 0.67 | 0.16 | 0.83 | 0.4 | 0.33 | 0.17 | 0.84 |
| ext actives in clusters 0/1/21 | nearest REAL train active (= ORIG = UNDER = SMOTE (a)) | 12 | 0.28 | 0.3 | 0.15 | 0.42 | 0.72 | 0.7 | 0.58 | 0.85 |
| ext actives in clusters 0/1/21 | nearest SMOTE-train active incl. synthetic (SMOTE (b)) | 12 | 0.24 | 0.26 | 0.08 | 0.32 | 0.76 | 0.74 | 0.68 | 0.92 |
| ORIG train inactives in clusters 0/1/21 (nearest train active) | nearest REAL train active (= ORIG = UNDER = SMOTE (a)) | 19 | 0.61 | 0.62 | 0.29 | 0.77 | 0.39 | 0.38 | 0.23 | 0.71 |
| ORIG train inactives in clusters 0/1/21 (nearest train active) | nearest SMOTE-train active incl. synthetic (SMOTE (b)) | 19 | 0.59 | 0.61 | 0.27 | 0.77 | 0.41 | 0.39 | 0.23 | 0.73 |
| ORIG train actives in clusters 0/1/21 (nearest OTHER train active) | nearest REAL train active (= ORIG = UNDER = SMOTE (a)) | 14 | 0.39 | 0.44 | 0.16 | 0.51 | 0.61 | 0.56 | 0.49 | 0.84 |
| ORIG train actives in clusters 0/1/21 (nearest OTHER train active) | nearest SMOTE-train active incl. synthetic (SMOTE (b)) | 14 | 0.24 | 0.27 | 0.07 | 0.35 | 0.76 | 0.73 | 0.65 | 0.93 |
