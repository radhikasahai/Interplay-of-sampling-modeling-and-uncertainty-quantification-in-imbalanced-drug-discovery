# Paper tables at the CV-selected thresholds

Threshold-branch companion to paper_tables.md (which is the default 0.5 threshold). Notebooks run with TH=fixed_0.5 / cv_balanced_accuracy / cv_mcc (4-3 only for cv_mcc, via plots/prod_results_at_criterion.py).
The CV thresholds are selected on out-of-fold predictions per configuration (median over repeats) and then applied to holdout and external.


## 4-3 recall, 0.5 threshold: mean ± SD over the 6 datasets (MFP)

```
                Holdout     External
Model                               
ORIG GP-M   0.01 ± 0.03  0.00 ± 0.00
UNDER GP-M  0.87 ± 0.09  0.91 ± 0.15
SMOTE GP-M  0.43 ± 0.38  0.11 ± 0.13
ORIG RF     0.48 ± 0.32  0.10 ± 0.12
ORIG RF-W   0.49 ± 0.29  0.15 ± 0.16
ORIG BRF    0.84 ± 0.09  0.78 ± 0.32
ORIG BRF-W  0.91 ± 0.06  0.88 ± 0.21
UNDER RF    0.87 ± 0.09  0.92 ± 0.11
SMOTE RF    0.57 ± 0.30  0.37 ± 0.21
```


## 4-3 specificity, 0.5 threshold: mean ± SD over the 6 datasets (MFP)

```
                Holdout     External
Model                               
ORIG GP-M   1.00 ± 0.00  1.00 ± 0.00
UNDER GP-M  0.86 ± 0.08  0.48 ± 0.16
SMOTE GP-M  1.00 ± 0.00  0.94 ± 0.06
ORIG RF     1.00 ± 0.00  0.95 ± 0.05
ORIG RF-W   1.00 ± 0.00  0.92 ± 0.07
ORIG BRF    0.91 ± 0.05  0.61 ± 0.16
ORIG BRF-W  0.77 ± 0.13  0.43 ± 0.17
UNDER RF    0.86 ± 0.08  0.46 ± 0.14
SMOTE RF    0.98 ± 0.01  0.80 ± 0.08
```


## 4-3 precision, 0.5 threshold: mean ± SD over the 6 datasets (MFP)

```
                Holdout     External
Model                               
ORIG GP-M   0.17 ± 0.41  0.00 ± 0.00
UNDER GP-M  0.37 ± 0.27  0.17 ± 0.13
SMOTE GP-M  0.80 ± 0.39  0.16 ± 0.22
ORIG RF     0.82 ± 0.20  0.15 ± 0.20
ORIG RF-W   0.85 ± 0.15  0.18 ± 0.19
ORIG BRF    0.44 ± 0.24  0.19 ± 0.14
ORIG BRF-W  0.29 ± 0.26  0.16 ± 0.12
UNDER RF    0.35 ± 0.22  0.17 ± 0.14
SMOTE RF    0.63 ± 0.24  0.17 ± 0.16
```


## 4-3 MCC, 0.5 threshold: mean ± SD over the 6 datasets (MFP)

```
                Holdout     External
Model                               
ORIG GP-M   0.04 ± 0.11  0.00 ± 0.00
UNDER GP-M  0.50 ± 0.21  0.24 ± 0.10
SMOTE GP-M  0.54 ± 0.36  0.06 ± 0.13
ORIG RF     0.59 ± 0.30  0.06 ± 0.10
ORIG RF-W   0.61 ± 0.23  0.08 ± 0.11
ORIG BRF    0.56 ± 0.18  0.24 ± 0.14
ORIG BRF-W  0.42 ± 0.22  0.20 ± 0.10
UNDER RF    0.48 ± 0.19  0.24 ± 0.12
SMOTE RF    0.57 ± 0.28  0.13 ± 0.14
```


## 4-3 balanced_accuracy, 0.5 threshold: mean ± SD over the 6 datasets (MFP)

```
                Holdout     External
Model                               
ORIG GP-M   0.51 ± 0.01  0.50 ± 0.00
UNDER GP-M  0.87 ± 0.06  0.69 ± 0.03
SMOTE GP-M  0.72 ± 0.19  0.53 ± 0.05
ORIG RF     0.74 ± 0.16  0.53 ± 0.04
ORIG RF-W   0.74 ± 0.14  0.54 ± 0.05
ORIG BRF    0.88 ± 0.05  0.69 ± 0.09
ORIG BRF-W  0.84 ± 0.07  0.66 ± 0.04
UNDER RF    0.87 ± 0.06  0.69 ± 0.05
SMOTE RF    0.77 ± 0.15  0.59 ± 0.07
```


## 4-3 ROC_AUC, 0.5 threshold: mean ± SD over the 6 datasets (MFP)

```
                Holdout     External
Model                               
ORIG GP-M   0.93 ± 0.04  0.77 ± 0.07
UNDER GP-M  0.93 ± 0.05  0.75 ± 0.06
SMOTE GP-M  0.93 ± 0.04  0.72 ± 0.06
ORIG RF     0.89 ± 0.06  0.75 ± 0.05
ORIG RF-W   0.91 ± 0.05  0.76 ± 0.04
ORIG BRF    0.93 ± 0.04  0.75 ± 0.08
ORIG BRF-W  0.91 ± 0.06  0.73 ± 0.04
UNDER RF    0.92 ± 0.06  0.72 ± 0.06
SMOTE RF    0.91 ± 0.06  0.75 ± 0.03
```


## 4-3 average_precision, 0.5 threshold: mean ± SD over the 6 datasets (MFP)

```
                Holdout     External
Model                               
ORIG GP-M   0.74 ± 0.17  0.24 ± 0.14
UNDER GP-M  0.69 ± 0.20  0.23 ± 0.14
SMOTE GP-M  0.66 ± 0.24  0.22 ± 0.16
ORIG RF     0.70 ± 0.20  0.22 ± 0.14
ORIG RF-W   0.72 ± 0.20  0.23 ± 0.13
ORIG BRF    0.72 ± 0.17  0.23 ± 0.14
ORIG BRF-W  0.57 ± 0.31  0.21 ± 0.16
UNDER RF    0.66 ± 0.22  0.21 ± 0.14
SMOTE RF    0.62 ± 0.26  0.21 ± 0.14
```


## 4-3 average_precision_over_base, 0.5 threshold: mean ± SD over the 6 datasets (MFP)

```
                 Holdout     External
Model                                
ORIG GP-M   11.98 ± 2.40  2.46 ± 0.72
UNDER GP-M  11.18 ± 2.74  2.37 ± 0.59
SMOTE GP-M  10.30 ± 1.82  2.10 ± 0.48
ORIG RF     11.12 ± 2.08  2.17 ± 0.41
ORIG RF-W   11.44 ± 2.23  2.32 ± 0.49
ORIG BRF    11.61 ± 2.21  2.29 ± 0.58
ORIG BRF-W   8.34 ± 2.55  2.04 ± 0.39
UNDER RF    10.57 ± 2.59  2.11 ± 0.53
SMOTE RF     9.60 ± 2.22  2.07 ± 0.29
```


## 4-3 enrichment_over_base, 0.5 threshold: mean ± SD over the 6 datasets (MFP)

```
                 Holdout     External
Model                                
ORIG GP-M    14.46 ± nan    nan ± nan
UNDER GP-M   5.31 ± 2.05  1.68 ± 0.33
SMOTE GP-M  15.43 ± 6.43  1.29 ± 1.34
ORIG RF     13.27 ± 3.31  1.15 ± 1.03
ORIG RF-W   14.06 ± 3.23  1.70 ± 1.48
ORIG BRF     6.68 ± 1.91  1.81 ± 0.46
ORIG BRF-W   3.97 ± 2.05  1.49 ± 0.14
UNDER RF     5.11 ± 1.82  1.62 ± 0.31
SMOTE RF     9.83 ± 1.58  1.53 ± 0.52
```


## 4-3 recall, balanced-accuracy CV threshold: mean ± SD over the 6 datasets (MFP)

```
                Holdout     External
Model                               
ORIG GP-M   0.84 ± 0.07  0.93 ± 0.08
UNDER GP-M  0.84 ± 0.14  0.87 ± 0.17
SMOTE GP-M  0.83 ± 0.12  0.86 ± 0.21
ORIG RF     0.82 ± 0.07  0.86 ± 0.10
ORIG RF-W   0.85 ± 0.07  0.85 ± 0.28
ORIG BRF    0.86 ± 0.08  0.85 ± 0.29
ORIG BRF-W  0.82 ± 0.15  0.80 ± 0.14
UNDER RF    0.83 ± 0.13  0.83 ± 0.27
SMOTE RF    0.85 ± 0.06  0.93 ± 0.08
```


## 4-3 specificity, balanced-accuracy CV threshold: mean ± SD over the 6 datasets (MFP)

```
                Holdout     External
Model                               
ORIG GP-M   0.91 ± 0.06  0.54 ± 0.08
UNDER GP-M  0.89 ± 0.06  0.52 ± 0.14
SMOTE GP-M  0.90 ± 0.04  0.49 ± 0.09
ORIG RF     0.90 ± 0.08  0.56 ± 0.12
ORIG RF-W   0.91 ± 0.09  0.50 ± 0.18
ORIG BRF    0.86 ± 0.09  0.49 ± 0.15
ORIG BRF-W  0.84 ± 0.12  0.55 ± 0.16
UNDER RF    0.89 ± 0.07  0.55 ± 0.17
SMOTE RF    0.89 ± 0.09  0.48 ± 0.13
```


## 4-3 precision, balanced-accuracy CV threshold: mean ± SD over the 6 datasets (MFP)

```
                Holdout     External
Model                               
ORIG GP-M   0.45 ± 0.29  0.19 ± 0.13
UNDER GP-M  0.38 ± 0.23  0.18 ± 0.14
SMOTE GP-M  0.38 ± 0.15  0.16 ± 0.13
ORIG RF     0.43 ± 0.24  0.19 ± 0.14
ORIG RF-W   0.45 ± 0.26  0.17 ± 0.14
ORIG BRF    0.36 ± 0.24  0.17 ± 0.15
ORIG BRF-W  0.32 ± 0.20  0.17 ± 0.13
UNDER RF    0.39 ± 0.20  0.18 ± 0.14
SMOTE RF    0.42 ± 0.24  0.17 ± 0.12
```


## 4-3 MCC, balanced-accuracy CV threshold: mean ± SD over the 6 datasets (MFP)

```
                Holdout     External
Model                               
ORIG GP-M   0.56 ± 0.22  0.28 ± 0.10
UNDER GP-M  0.51 ± 0.20  0.24 ± 0.12
SMOTE GP-M  0.51 ± 0.15  0.21 ± 0.11
ORIG RF     0.54 ± 0.21  0.25 ± 0.09
ORIG RF-W   0.57 ± 0.21  0.22 ± 0.13
ORIG BRF    0.49 ± 0.20  0.22 ± 0.18
ORIG BRF-W  0.44 ± 0.22  0.21 ± 0.10
UNDER RF    0.51 ± 0.18  0.24 ± 0.13
SMOTE RF    0.54 ± 0.21  0.24 ± 0.07
```


## 4-3 balanced_accuracy, balanced-accuracy CV threshold: mean ± SD over the 6 datasets (MFP)

```
                Holdout     External
Model                               
ORIG GP-M   0.87 ± 0.05  0.74 ± 0.04
UNDER GP-M  0.86 ± 0.08  0.70 ± 0.05
SMOTE GP-M  0.86 ± 0.06  0.68 ± 0.07
ORIG RF     0.86 ± 0.07  0.71 ± 0.02
ORIG RF-W   0.88 ± 0.06  0.68 ± 0.08
ORIG BRF    0.86 ± 0.06  0.67 ± 0.12
ORIG BRF-W  0.83 ± 0.10  0.67 ± 0.05
UNDER RF    0.86 ± 0.07  0.69 ± 0.07
SMOTE RF    0.87 ± 0.07  0.71 ± 0.04
```


## 4-3 ROC_AUC, balanced-accuracy CV threshold: mean ± SD over the 6 datasets (MFP)

```
                Holdout     External
Model                               
ORIG GP-M   0.93 ± 0.04  0.77 ± 0.07
UNDER GP-M  0.93 ± 0.05  0.75 ± 0.06
SMOTE GP-M  0.93 ± 0.04  0.72 ± 0.06
ORIG RF     0.89 ± 0.06  0.75 ± 0.05
ORIG RF-W   0.91 ± 0.05  0.76 ± 0.04
ORIG BRF    0.93 ± 0.04  0.75 ± 0.08
ORIG BRF-W  0.91 ± 0.06  0.73 ± 0.04
UNDER RF    0.92 ± 0.06  0.72 ± 0.06
SMOTE RF    0.91 ± 0.06  0.75 ± 0.03
```


## 4-3 average_precision, balanced-accuracy CV threshold: mean ± SD over the 6 datasets (MFP)

```
                Holdout     External
Model                               
ORIG GP-M   0.74 ± 0.17  0.24 ± 0.14
UNDER GP-M  0.69 ± 0.20  0.23 ± 0.14
SMOTE GP-M  0.66 ± 0.24  0.22 ± 0.16
ORIG RF     0.70 ± 0.20  0.22 ± 0.14
ORIG RF-W   0.72 ± 0.20  0.23 ± 0.13
ORIG BRF    0.72 ± 0.17  0.23 ± 0.14
ORIG BRF-W  0.57 ± 0.31  0.21 ± 0.16
UNDER RF    0.66 ± 0.22  0.21 ± 0.14
SMOTE RF    0.62 ± 0.26  0.21 ± 0.14
```


## 4-3 average_precision_over_base, balanced-accuracy CV threshold: mean ± SD over the 6 datasets (MFP)

```
                 Holdout     External
Model                                
ORIG GP-M   11.98 ± 2.40  2.46 ± 0.72
UNDER GP-M  11.18 ± 2.74  2.37 ± 0.59
SMOTE GP-M  10.30 ± 1.82  2.10 ± 0.48
ORIG RF     11.12 ± 2.08  2.17 ± 0.41
ORIG RF-W   11.44 ± 2.23  2.32 ± 0.49
ORIG BRF    11.61 ± 2.21  2.29 ± 0.58
ORIG BRF-W   8.34 ± 2.55  2.04 ± 0.39
UNDER RF    10.57 ± 2.59  2.11 ± 0.53
SMOTE RF     9.60 ± 2.22  2.07 ± 0.29
```


## 4-3 enrichment_over_base, balanced-accuracy CV threshold: mean ± SD over the 6 datasets (MFP)

```
                Holdout     External
Model                               
ORIG GP-M   6.54 ± 2.61  1.86 ± 0.28
UNDER GP-M  5.62 ± 1.92  1.71 ± 0.34
SMOTE GP-M  5.86 ± 1.23  1.56 ± 0.18
ORIG RF     6.50 ± 2.30  1.82 ± 0.25
ORIG RF-W   6.82 ± 2.15  1.56 ± 0.19
ORIG BRF    5.28 ± 2.04  1.55 ± 0.55
ORIG BRF-W  4.62 ± 2.08  1.70 ± 0.37
UNDER RF    5.89 ± 2.00  1.68 ± 0.27
SMOTE RF    6.17 ± 1.95  1.70 ± 0.27
```


## 4-3 recall, MCC CV threshold: mean ± SD over the 6 datasets (MFP)

```
                Holdout     External
Model                               
ORIG RF     0.68 ± 0.27  0.24 ± 0.21
ORIG RF-W   0.63 ± 0.26  0.32 ± 0.28
ORIG BRF    0.65 ± 0.21  0.29 ± 0.24
ORIG BRF-W  0.42 ± 0.39  0.16 ± 0.22
UNDER RF    0.51 ± 0.31  0.21 ± 0.17
SMOTE RF    0.58 ± 0.26  0.41 ± 0.28
ORIG GP-M   0.66 ± 0.21  0.31 ± 0.25
UNDER GP-M  0.65 ± 0.20  0.27 ± 0.20
SMOTE GP-M  0.61 ± 0.28  0.42 ± 0.28
```


## 4-3 specificity, MCC CV threshold: mean ± SD over the 6 datasets (MFP)

```
                Holdout     External
Model                               
ORIG RF     0.98 ± 0.01  0.87 ± 0.12
ORIG RF-W   0.98 ± 0.01  0.83 ± 0.11
ORIG BRF    0.99 ± 0.01  0.83 ± 0.12
ORIG BRF-W  0.99 ± 0.01  0.91 ± 0.09
UNDER RF    0.99 ± 0.01  0.88 ± 0.09
SMOTE RF    0.98 ± 0.02  0.80 ± 0.13
ORIG GP-M   0.98 ± 0.01  0.84 ± 0.11
UNDER GP-M  0.98 ± 0.02  0.86 ± 0.13
SMOTE GP-M  0.97 ± 0.02  0.78 ± 0.12
```


## 4-3 precision, MCC CV threshold: mean ± SD over the 6 datasets (MFP)

```
                Holdout     External
Model                               
ORIG RF     0.71 ± 0.19  0.17 ± 0.21
ORIG RF-W   0.72 ± 0.19  0.16 ± 0.17
ORIG BRF    0.72 ± 0.17  0.15 ± 0.19
ORIG BRF-W  0.53 ± 0.43  0.13 ± 0.19
UNDER RF    0.76 ± 0.21  0.16 ± 0.19
SMOTE RF    0.62 ± 0.27  0.18 ± 0.16
ORIG GP-M   0.71 ± 0.19  0.19 ± 0.17
UNDER GP-M  0.63 ± 0.24  0.18 ± 0.19
SMOTE GP-M  0.58 ± 0.23  0.17 ± 0.17
```


## 4-3 MCC, MCC CV threshold: mean ± SD over the 6 datasets (MFP)

```
                Holdout     External
Model                               
ORIG RF     0.67 ± 0.21  0.09 ± 0.15
ORIG RF-W   0.64 ± 0.21  0.11 ± 0.17
ORIG BRF    0.66 ± 0.19  0.09 ± 0.15
ORIG BRF-W  0.46 ± 0.40  0.06 ± 0.14
UNDER RF    0.59 ± 0.25  0.08 ± 0.11
SMOTE RF    0.57 ± 0.26  0.15 ± 0.12
ORIG GP-M   0.66 ± 0.19  0.13 ± 0.15
UNDER GP-M  0.62 ± 0.22  0.10 ± 0.11
SMOTE GP-M  0.56 ± 0.25  0.14 ± 0.16
```


## 4-3 balanced_accuracy, MCC CV threshold: mean ± SD over the 6 datasets (MFP)

```
                Holdout     External
Model                               
ORIG RF     0.83 ± 0.13  0.55 ± 0.07
ORIG RF-W   0.81 ± 0.13  0.58 ± 0.09
ORIG BRF    0.82 ± 0.11  0.56 ± 0.08
ORIG BRF-W  0.71 ± 0.19  0.54 ± 0.07
UNDER RF    0.75 ± 0.15  0.54 ± 0.05
SMOTE RF    0.78 ± 0.13  0.60 ± 0.08
ORIG GP-M   0.82 ± 0.10  0.57 ± 0.08
UNDER GP-M  0.81 ± 0.11  0.56 ± 0.05
SMOTE GP-M  0.79 ± 0.14  0.60 ± 0.09
```


## 4-3 ROC_AUC, MCC CV threshold: mean ± SD over the 6 datasets (MFP)

```
                Holdout     External
Model                               
ORIG RF     0.89 ± 0.06  0.75 ± 0.05
ORIG RF-W   0.91 ± 0.05  0.76 ± 0.04
ORIG BRF    0.93 ± 0.04  0.75 ± 0.08
ORIG BRF-W  0.91 ± 0.06  0.73 ± 0.04
UNDER RF    0.92 ± 0.06  0.72 ± 0.06
SMOTE RF    0.91 ± 0.06  0.75 ± 0.03
ORIG GP-M   0.93 ± 0.04  0.77 ± 0.07
UNDER GP-M  0.93 ± 0.05  0.75 ± 0.06
SMOTE GP-M  0.93 ± 0.04  0.72 ± 0.06
```


## 4-3 average_precision, MCC CV threshold: mean ± SD over the 6 datasets (MFP)

```
                Holdout     External
Model                               
ORIG RF     0.70 ± 0.20  0.22 ± 0.14
ORIG RF-W   0.72 ± 0.20  0.23 ± 0.13
ORIG BRF    0.72 ± 0.17  0.23 ± 0.14
ORIG BRF-W  0.57 ± 0.31  0.21 ± 0.16
UNDER RF    0.66 ± 0.22  0.21 ± 0.14
SMOTE RF    0.62 ± 0.26  0.21 ± 0.14
ORIG GP-M   0.74 ± 0.17  0.24 ± 0.14
UNDER GP-M  0.69 ± 0.20  0.23 ± 0.14
SMOTE GP-M  0.66 ± 0.24  0.22 ± 0.16
```


## 4-3 average_precision_over_base, MCC CV threshold: mean ± SD over the 6 datasets (MFP)

```
                 Holdout     External
Model                                
ORIG RF     11.12 ± 2.08  2.17 ± 0.42
ORIG RF-W   11.44 ± 2.23  2.32 ± 0.49
ORIG BRF    11.61 ± 2.21  2.29 ± 0.58
ORIG BRF-W   8.34 ± 2.55  2.04 ± 0.39
UNDER RF    10.57 ± 2.59  2.11 ± 0.53
SMOTE RF     9.60 ± 2.22  2.07 ± 0.29
ORIG GP-M   11.98 ± 2.40  2.46 ± 0.72
UNDER GP-M  11.18 ± 2.74  2.37 ± 0.59
SMOTE GP-M  10.30 ± 1.82  2.10 ± 0.48
```


## 4-3 enrichment_over_base, MCC CV threshold: mean ± SD over the 6 datasets (MFP)

```
                 Holdout     External
Model                                
ORIG RF     11.37 ± 1.83  1.40 ± 1.08
ORIG RF-W   11.43 ± 1.86  1.38 ± 0.45
ORIG BRF    11.77 ± 2.85  1.17 ± 0.65
ORIG BRF-W  10.38 ± 1.59  0.97 ± 1.13
UNDER RF    12.91 ± 5.82  1.38 ± 0.86
SMOTE RF     9.43 ± 1.85  1.69 ± 0.31
ORIG GP-M   11.39 ± 1.94  1.88 ± 1.24
UNDER GP-M  10.09 ± 3.22  1.73 ± 1.30
SMOTE GP-M   8.98 ± 1.84  1.53 ± 0.55
```


## Threshold criterion compared, holdout: mean over the 6 NEKs (MFP)

```
              0.5                                                                                 CV balanced accuracy                                                                                 CV MCC                                                                                
           recall specificity precision balanced_accuracy   MCC frac_predicted_positive threshold               recall specificity precision balanced_accuracy   MCC frac_predicted_positive threshold recall specificity precision balanced_accuracy   MCC frac_predicted_positive threshold
model                                                                                                                                                                                                                                                                                        
ORIG RF      0.48        1.00      0.82              0.74  0.59                    0.04       0.5                 0.82        0.90      0.43              0.86  0.54                    0.14      0.10   0.68        0.98      0.71              0.83  0.67                    0.06      0.32
ORIG RF-W    0.49        1.00      0.85              0.74  0.61                    0.04       0.5                 0.85        0.91      0.45              0.88  0.57                    0.14      0.11   0.63        0.98      0.72              0.81  0.64                    0.06      0.36
ORIG BRF     0.84        0.91      0.44              0.88  0.56                    0.14       0.5                 0.86        0.86      0.36              0.86  0.49                    0.19      0.41   0.65        0.99      0.72              0.82  0.66                    0.06      0.70
ORIG BRF-W   0.91        0.77      0.29              0.84  0.42                    0.27       0.5                 0.82        0.84      0.32              0.83  0.44                    0.21      0.56   0.42        0.99      0.53              0.71  0.46                    0.04      0.80
UNDER RF     0.87        0.86      0.35              0.87  0.48                    0.19       0.5                 0.83        0.89      0.39              0.86  0.51                    0.16      0.55   0.51        0.99      0.76              0.75  0.59                    0.05      0.78
SMOTE RF     0.57        0.98      0.63              0.77  0.57                    0.06       0.5                 0.85        0.89      0.42              0.87  0.54                    0.16      0.25   0.58        0.98      0.62              0.78  0.57                    0.06      0.51
ORIG GP-M    0.01        1.00      0.17              0.51  0.04                    0.00       0.5                 0.84        0.91      0.45              0.87  0.56                    0.14      0.02   0.66        0.98      0.71              0.82  0.66                    0.06      0.04
UNDER GP-M   0.87        0.86      0.37              0.87  0.50                    0.19       0.5                 0.84        0.89      0.38              0.86  0.51                    0.16      0.52   0.65        0.98      0.63              0.81  0.62                    0.07      0.71
SMOTE GP-M   0.43        1.00      0.80              0.72  0.54                    0.04       0.5                 0.83        0.90      0.38              0.86  0.51                    0.15      0.07   0.61        0.97      0.58              0.79  0.56                    0.07      0.22
```


## Threshold criterion compared, external: mean over the 6 NEKs (MFP)

```
              0.5                                                                                 CV balanced accuracy                                                                                 CV MCC                                                                                
           recall specificity precision balanced_accuracy   MCC frac_predicted_positive threshold               recall specificity precision balanced_accuracy   MCC frac_predicted_positive threshold recall specificity precision balanced_accuracy   MCC frac_predicted_positive threshold
model                                                                                                                                                                                                                                                                                        
ORIG RF      0.10        0.95      0.15              0.53  0.06                    0.06       0.5                 0.86        0.56      0.19              0.71  0.25                    0.49      0.10   0.24        0.87      0.17              0.55  0.09                    0.15      0.32
ORIG RF-W    0.15        0.92      0.18              0.54  0.08                    0.09       0.5                 0.85        0.50      0.17              0.68  0.22                    0.54      0.11   0.32        0.83      0.16              0.58  0.11                    0.20      0.36
ORIG BRF     0.78        0.61      0.19              0.69  0.24                    0.44       0.5                 0.85        0.49      0.17              0.67  0.22                    0.55      0.41   0.29        0.83      0.15              0.56  0.09                    0.20      0.70
ORIG BRF-W   0.88        0.43      0.16              0.66  0.20                    0.61       0.5                 0.80        0.55      0.17              0.67  0.21                    0.49      0.56   0.16        0.91      0.13              0.54  0.06                    0.11      0.80
UNDER RF     0.92        0.46      0.17              0.69  0.24                    0.59       0.5                 0.83        0.55      0.18              0.69  0.24                    0.50      0.55   0.21        0.88      0.16              0.54  0.08                    0.13      0.78
SMOTE RF     0.37        0.80      0.17              0.59  0.13                    0.22       0.5                 0.93        0.48      0.17              0.71  0.24                    0.56      0.25   0.41        0.80      0.18              0.60  0.15                    0.23      0.51
ORIG GP-M    0.00        1.00      0.00              0.50  0.00                    0.00       0.5                 0.93        0.54      0.19              0.74  0.28                    0.51      0.02   0.31        0.84      0.19              0.57  0.13                    0.18      0.04
UNDER GP-M   0.91        0.48      0.17              0.69  0.24                    0.57       0.5                 0.87        0.52      0.18              0.70  0.24                    0.53      0.52   0.27        0.86      0.18              0.56  0.10                    0.16      0.71
SMOTE GP-M   0.11        0.94      0.16              0.53  0.06                    0.07       0.5                 0.86        0.49      0.16              0.68  0.21                    0.55      0.07   0.42        0.78      0.17              0.60  0.14                    0.25      0.22
```


## Thresholding as balancing (balanced accuracy threshold on the original data), mean over the 6 NEKs (MFP)

```
                             recall  specificity  precision  balanced_accuracy   MCC  ROC_AUC
set      model                                                                               
external ORIG BRF              0.78         0.61       0.19               0.69  0.24     0.75
         ORIG BRF-W            0.88         0.43       0.16               0.66  0.20     0.73
         ORIG GP-M             0.00         1.00       0.00               0.50  0.00     0.77
         ORIG GP-M (CV thr)    0.93         0.54       0.19               0.74  0.28     0.77
         ORIG RF               0.10         0.95       0.15               0.53  0.06     0.75
         ORIG RF (CV thr)      0.86         0.56       0.19               0.71  0.25     0.75
         ORIG RF-W             0.15         0.92       0.18               0.54  0.08     0.76
         SMOTE GP-M            0.11         0.94       0.16               0.53  0.06     0.72
         SMOTE RF              0.37         0.80       0.17               0.59  0.13     0.75
         UNDER GP-M            0.91         0.48       0.17               0.69  0.24     0.75
         UNDER RF              0.92         0.46       0.17               0.69  0.24     0.72
holdout  ORIG BRF              0.84         0.91       0.44               0.88  0.56     0.93
         ORIG BRF-W            0.91         0.77       0.29               0.84  0.42     0.91
         ORIG GP-M             0.01         1.00       0.17               0.51  0.04     0.93
         ORIG GP-M (CV thr)    0.84         0.91       0.45               0.87  0.56     0.93
         ORIG RF               0.48         1.00       0.82               0.74  0.59     0.89
         ORIG RF (CV thr)      0.82         0.90       0.43               0.86  0.54     0.89
         ORIG RF-W             0.49         1.00       0.85               0.74  0.61     0.91
         SMOTE GP-M            0.43         1.00       0.80               0.72  0.54     0.93
         SMOTE RF              0.57         0.98       0.63               0.77  0.57     0.91
         UNDER GP-M            0.87         0.86       0.37               0.87  0.50     0.93
         UNDER RF              0.87         0.86       0.35               0.87  0.48     0.92
```


## Thresholding as balancing (MCC threshold on the original data), mean over the 6 NEKs (MFP)

```
                              recall  specificity  precision  balanced_accuracy   MCC  ROC_AUC
set      model                                                                                
external ORIG BRF               0.78         0.61       0.19               0.69  0.24     0.75
         ORIG BRF-W             0.88         0.43       0.16               0.66  0.20     0.73
         ORIG GP-M              0.00         1.00       0.00               0.50  0.00     0.77
         ORIG GP-M (MCC thr)    0.31         0.84       0.19               0.57  0.13     0.77
         ORIG RF                0.10         0.95       0.15               0.53  0.06     0.75
         ORIG RF (MCC thr)      0.24         0.87       0.17               0.55  0.09     0.75
         ORIG RF-W              0.15         0.92       0.18               0.54  0.08     0.76
         SMOTE GP-M             0.11         0.94       0.16               0.53  0.06     0.72
         SMOTE RF               0.37         0.80       0.17               0.59  0.13     0.75
         UNDER GP-M             0.91         0.48       0.17               0.69  0.24     0.75
         UNDER RF               0.92         0.46       0.17               0.69  0.24     0.72
holdout  ORIG BRF               0.84         0.91       0.44               0.88  0.56     0.93
         ORIG BRF-W             0.91         0.77       0.29               0.84  0.42     0.91
         ORIG GP-M              0.01         1.00       0.17               0.51  0.04     0.93
         ORIG GP-M (MCC thr)    0.66         0.98       0.71               0.82  0.66     0.93
         ORIG RF                0.48         1.00       0.82               0.74  0.59     0.89
         ORIG RF (MCC thr)      0.68         0.98       0.71               0.83  0.67     0.89
         ORIG RF-W              0.49         1.00       0.85               0.74  0.61     0.91
         SMOTE GP-M             0.43         1.00       0.80               0.72  0.54     0.93
         SMOTE RF               0.57         0.98       0.63               0.77  0.57     0.91
         UNDER GP-M             0.87         0.86       0.37               0.87  0.50     0.93
         UNDER RF               0.87         0.86       0.35               0.87  0.48     0.92
```


## 4-2 k-fold, 0.5 threshold: mean and SD per metric

GP rows are GP-M MFP only in the k-fold runs.

```
                            MCC        balanced_accuracy        average_precision        average_precision_over_base        enrichment_over_base        precision        recall       
                           mean    std              mean    std              mean    std                        mean    std                 mean    std      mean    std   mean    std
feat_type strategy_model                                                                                                                                                              
MFP       ORIG BRF        0.437  0.196             0.783  0.105             0.557  0.213                       8.635  2.791                5.485  1.841     0.368  0.185  0.649  0.200
          ORIG BRF-W      0.314  0.212             0.751  0.116             0.504  0.241                       7.527  2.678                3.025  1.468     0.230  0.187  0.755  0.154
          ORIG GP-M       0.007  0.037             0.501  0.004             0.546  0.218                       8.426  2.826               14.641  0.196     0.033  0.180  0.002  0.008
          ORIG RF         0.447  0.262             0.673  0.130             0.527  0.230                       8.029  2.788               11.022  5.224     0.663  0.307  0.354  0.263
          ORIG RF-W       0.474  0.248             0.683  0.127             0.550  0.221                       8.442  2.716               11.699  5.215     0.698  0.284  0.375  0.257
          SMOTE GP-M      0.413  0.264             0.656  0.131             0.520  0.232                       7.879  2.780               11.000  5.884     0.645  0.328  0.321  0.267
          SMOTE RF        0.477  0.224             0.723  0.129             0.509  0.233                       7.667  2.632                8.932  3.880     0.562  0.210  0.469  0.264
          UNDER GP-M      0.388  0.204             0.788  0.102             0.529  0.221                       8.109  2.740                4.099  1.573     0.293  0.193  0.731  0.165
          UNDER RF        0.382  0.205             0.788  0.107             0.535  0.220                       8.228  2.730                3.982  1.603     0.284  0.185  0.740  0.167
MOE       ORIG BRF        0.322  0.226             0.709  0.123             0.424  0.257                       6.144  2.828                3.964  1.815     0.289  0.208  0.523  0.226
          ORIG BRF-W      0.279  0.236             0.689  0.131             0.364  0.262                       5.169  2.978                3.290  1.845     0.250  0.214  0.524  0.220
          ORIG RF         0.276  0.260             0.583  0.096             0.400  0.270                       5.633  2.833               13.052  5.737     0.542  0.468  0.169  0.194
          ORIG RF-W       0.294  0.257             0.591  0.099             0.435  0.262                       6.309  2.929               13.100  5.826     0.564  0.448  0.186  0.203
          SMOTE RF        0.376  0.260             0.649  0.124             0.442  0.261                       6.455  2.965                9.014  5.738     0.550  0.319  0.310  0.252
          UNDER RF        0.241  0.173             0.706  0.112             0.388  0.252                       5.569  2.759                2.412  1.111     0.175  0.131  0.714  0.158
```


## 4-2 k-fold AP over base rate per NEK, MFP

```
                NEK2 binding  NEK2 inhibition  NEK3 binding  NEK5 binding  NEK9 binding  NEK9 inhibition
strategy_model                                                                                          
ORIG BRF               10.56            10.69          6.13          8.13          8.89             7.41
ORIG BRF-W              7.82            10.38          4.70          7.56          7.19             7.52
ORIG GP-M              10.40            10.69          5.72          7.87          8.48             7.40
ORIG RF                 9.25            10.71          5.02          7.75          8.03             7.42
ORIG RF-W               9.84            10.86          5.76          8.08          8.62             7.48
SMOTE GP-M              9.67            10.49          5.50          7.73          6.45             7.43
SMOTE RF                8.55            10.71          5.01          7.68          6.85             7.21
UNDER GP-M             10.01            10.34          5.58          7.44          7.82             7.47
UNDER RF                9.94            10.43          5.52          7.69          8.35             7.45
```


## 4-5 error-detection AUROC, mean over NEKs (errors at the 0.5 threshold)

```
                     error_rate  ED_AUROC_pred_prob_std_class1  ED_AUROC_pred_entropy  ED_AUROC_ADdist
split    model                                                                                        
external ORIG BRF         0.366                          0.591                  0.593            0.435
         ORIG BRF-W       0.521                          0.470                  0.471            0.502
         ORIG GP-M        0.105                          0.770                  0.769            0.541
         ORIG RF          0.133                          0.798                  0.798            0.443
         ORIG RF-W        0.147                          0.820                  0.820            0.431
         SMOTE GP-M       0.136                          0.783                  0.785            0.332
         SMOTE RF         0.228                          0.777                  0.776            0.271
         UNDER GP-M       0.479                          0.490                  0.511            0.336
         UNDER RF         0.493                          0.487                  0.487            0.328
holdout  ORIG BRF         0.090                          0.845                  0.846            0.491
         ORIG BRF-W       0.221                          0.696                  0.697            0.506
         ORIG GP-M        0.064                          0.931                  0.932            0.459
         ORIG RF          0.031                          0.716                  0.716            0.609
         ORIG RF-W        0.032                          0.829                  0.831            0.550
         SMOTE GP-M       0.032                          0.834                  0.830            0.516
         SMOTE RF         0.039                          0.800                  0.802            0.482
         UNDER GP-M       0.135                          0.692                  0.724            0.451
         UNDER RF         0.142                          0.718                  0.718            0.457
```


## 4-2 k-fold, balanced-accuracy CV threshold: mean and SD per metric

GP rows are GP-M MFP only in the k-fold runs.

```
                            MCC        balanced_accuracy        average_precision        average_precision_over_base        enrichment_over_base        precision        recall       
                           mean    std              mean    std              mean    std                        mean    std                 mean    std      mean    std   mean    std
feat_type strategy_model                                                                                                                                                              
MFP       ORIG BRF        0.398  0.194             0.790  0.105             0.557  0.213                       8.635  2.791                4.389  1.586     0.303  0.176  0.724  0.176
          ORIG BRF-W      0.380  0.214             0.769  0.113             0.504  0.241                       7.527  2.678                4.209  1.856     0.300  0.192  0.699  0.191
          ORIG GP-M       0.432  0.213             0.791  0.104             0.546  0.218                       8.426  2.826                5.114  2.230     0.356  0.213  0.690  0.182
          ORIG RF         0.421  0.205             0.776  0.106             0.527  0.230                       8.029  2.788                5.263  2.253     0.356  0.197  0.659  0.188
          ORIG RF-W       0.431  0.191             0.787  0.104             0.550  0.221                       8.442  2.716                5.336  2.026     0.356  0.179  0.684  0.186
          SMOTE GP-M      0.422  0.176             0.790  0.098             0.520  0.232                       7.879  2.780                4.985  1.501     0.335  0.156  0.683  0.186
          SMOTE RF        0.408  0.204             0.782  0.104             0.509  0.233                       7.667  2.632                4.688  1.780     0.331  0.198  0.687  0.182
          UNDER GP-M      0.407  0.199             0.789  0.103             0.529  0.221                       8.109  2.740                4.546  1.646     0.317  0.185  0.704  0.184
          UNDER RF        0.416  0.189             0.792  0.104             0.535  0.220                       8.228  2.730                4.781  1.595     0.326  0.170  0.698  0.202
MOE       ORIG BRF        0.303  0.200             0.731  0.115             0.424  0.257                       6.144  2.828                3.250  1.568     0.237  0.168  0.658  0.189
          ORIG BRF-W      0.272  0.217             0.701  0.129             0.364  0.262                       5.169  2.978                2.954  1.508     0.224  0.181  0.610  0.213
          ORIG RF         0.284  0.206             0.717  0.117             0.400  0.270                       5.633  2.833                3.020  1.636     0.223  0.173  0.672  0.175
          ORIG RF-W       0.310  0.217             0.731  0.124             0.435  0.262                       6.309  2.929                3.345  1.815     0.245  0.179  0.667  0.198
          SMOTE RF        0.332  0.233             0.738  0.127             0.442  0.261                       6.455  2.965                3.668  2.023     0.269  0.203  0.644  0.202
          UNDER RF        0.276  0.198             0.710  0.113             0.388  0.252                       5.569  2.759                3.061  1.628     0.223  0.171  0.630  0.183
```


## 4-2 k-fold AP over base rate per NEK, MFP

```
                NEK2 binding  NEK2 inhibition  NEK3 binding  NEK5 binding  NEK9 binding  NEK9 inhibition
strategy_model                                                                                          
ORIG BRF               10.56            10.69          6.13          8.13          8.89             7.41
ORIG BRF-W              7.82            10.38          4.70          7.56          7.19             7.52
ORIG GP-M              10.40            10.69          5.72          7.87          8.48             7.40
ORIG RF                 9.25            10.71          5.02          7.75          8.03             7.42
ORIG RF-W               9.84            10.86          5.76          8.08          8.62             7.48
SMOTE GP-M              9.67            10.49          5.50          7.73          6.45             7.43
SMOTE RF                8.55            10.71          5.01          7.68          6.85             7.21
UNDER GP-M             10.01            10.34          5.58          7.44          7.82             7.47
UNDER RF                9.94            10.43          5.52          7.69          8.35             7.45
```


## 4-5 error-detection AUROC, mean over NEKs (errors at the balanced-accuracy CV threshold)

```
                     error_rate  ED_AUROC_pred_prob_std_class1  ED_AUROC_pred_entropy  ED_AUROC_ADdist
split    model                                                                                        
external ORIG BRF         0.470                          0.733                  0.734            0.464
         ORIG BRF-W       0.424                          0.362                  0.362            0.482
         ORIG GP-M        0.418                          0.901                  0.904            0.486
         ORIG RF          0.412                          0.902                  0.902            0.500
         ORIG RF-W        0.464                          0.888                  0.888            0.526
         SMOTE GP-M       0.467                          0.898                  0.898            0.323
         SMOTE RF         0.478                          0.879                  0.879            0.375
         UNDER GP-M       0.444                          0.438                  0.450            0.321
         UNDER RF         0.422                          0.393                  0.393            0.308
holdout  ORIG BRF         0.140                          0.911                  0.911            0.499
         ORIG BRF-W       0.162                          0.583                  0.584            0.491
         ORIG GP-M        0.097                          0.906                  0.903            0.577
         ORIG RF          0.101                          0.891                  0.891            0.575
         ORIG RF-W        0.097                          0.882                  0.884            0.561
         SMOTE GP-M       0.100                          0.940                  0.939            0.382
         SMOTE RF         0.109                          0.918                  0.919            0.455
         UNDER GP-M       0.117                          0.651                  0.678            0.421
         UNDER RF         0.111                          0.629                  0.629            0.406
```
