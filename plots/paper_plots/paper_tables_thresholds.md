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


# Added: MCC-selected thresholds, k-fold scatter and 95% CIs


## 4-2 k-fold, MCC CV threshold: mean and SD per metric

Fold-level rows at the MCC-optimal threshold (median over iterations of the threshold chosen on the pooled out-of-fold predictions); plots/kfold_results_at_criterion.py.

```
                            MCC        balanced_accuracy        average_precision        average_precision_over_base        enrichment_over_base        precision        recall       
                           mean    std              mean    std              mean    std                        mean    std                 mean    std      mean    std   mean    std
feat_type strategy_model                                                                                                                                                              
MFP       ORIG BRF        0.533  0.203             0.736  0.108             0.557  0.213                       8.635  2.791               10.340  3.652     0.655  0.218  0.488  0.215
          ORIG BRF-W      0.471  0.241             0.687  0.127             0.504  0.241                       7.527  2.678               11.097  5.624     0.675  0.263  0.386  0.256
          ORIG GP-M       0.535  0.196             0.741  0.112             0.546  0.218                       8.426  2.826               10.355  3.511     0.648  0.198  0.502  0.227
          ORIG RF         0.514  0.224             0.737  0.119             0.527  0.230                       8.029  2.788                9.544  3.568     0.607  0.228  0.493  0.237
          ORIG RF-W       0.530  0.210             0.738  0.120             0.550  0.221                       8.442  2.716               10.328  3.654     0.647  0.204  0.494  0.243
          SMOTE GP-M      0.495  0.214             0.734  0.118             0.520  0.232                       7.879  2.780                9.159  4.044     0.584  0.236  0.496  0.240
          SMOTE RF        0.483  0.219             0.725  0.119             0.509  0.233                       7.667  2.632                9.121  4.319     0.573  0.234  0.474  0.240
          UNDER GP-M      0.497  0.215             0.725  0.112             0.529  0.221                       8.109  2.740                9.566  3.868     0.604  0.241  0.472  0.224
          UNDER RF        0.491  0.212             0.715  0.112             0.535  0.220                       8.228  2.730                9.994  4.340     0.621  0.232  0.448  0.228
MOE       ORIG BRF        0.384  0.254             0.652  0.128             0.424  0.257                       6.144  2.828               10.430  6.774     0.590  0.355  0.325  0.261
          ORIG BRF-W      0.328  0.249             0.660  0.115             0.364  0.262                       5.169  2.978                6.901  6.523     0.428  0.330  0.428  0.230
          ORIG RF         0.358  0.261             0.647  0.129             0.400  0.270                       5.633  2.833               10.122  7.316     0.560  0.388  0.332  0.267
          ORIG RF-W       0.386  0.260             0.664  0.129             0.435  0.262                       6.309  2.929                9.219  6.594     0.534  0.331  0.354  0.263
          SMOTE RF        0.394  0.264             0.665  0.135             0.442  0.261                       6.455  2.965                9.561  5.773     0.543  0.313  0.346  0.277
          UNDER RF        0.332  0.245             0.648  0.116             0.388  0.252                       5.569  2.759                7.363  5.801     0.481  0.354  0.349  0.244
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


## MCC with 95% CI by threshold, holdout (mean over NEKs)

Paired bootstrap over compounds (1000 draws), per NEK on shared resamples, averaged over the 6 NEKs; thresholds held fixed (selected on k-fold OOF, applied unchanged), so the CIs describe test-set sampling noise only. plots/threshold_ci_analysis.py.

```
threshold                       0.5  balanced accuracy                MCC
config                                                                   
MFP BRF-ORIG      0.56 [0.49, 0.61]  0.49 [0.42, 0.54]  0.66 [0.57, 0.74]
MFP BRF_W-ORIG    0.42 [0.36, 0.47]  0.44 [0.37, 0.49]  0.46 [0.39, 0.51]
MFP GP_M-ORIG     0.04 [0.00, 0.07]  0.56 [0.49, 0.61]  0.66 [0.57, 0.74]
MFP GP_M-SMOTE    0.54 [0.44, 0.60]  0.51 [0.44, 0.58]  0.56 [0.47, 0.64]
MFP GP_M-UNDER    0.50 [0.43, 0.55]  0.51 [0.43, 0.56]  0.62 [0.53, 0.69]
MFP GP_RBF-ORIG   0.16 [0.07, 0.22]  0.55 [0.48, 0.60]  0.68 [0.58, 0.75]
MFP GP_RBF-SMOTE  0.57 [0.46, 0.66]  0.53 [0.46, 0.59]  0.55 [0.47, 0.63]
MFP GP_RBF-UNDER  0.48 [0.41, 0.53]  0.51 [0.44, 0.57]  0.59 [0.50, 0.67]
MFP RF-ORIG       0.59 [0.49, 0.67]  0.54 [0.46, 0.60]  0.67 [0.57, 0.75]
MFP RF-SMOTE      0.57 [0.48, 0.66]  0.54 [0.47, 0.59]  0.57 [0.47, 0.65]
MFP RF-UNDER      0.48 [0.42, 0.53]  0.51 [0.44, 0.57]  0.59 [0.48, 0.67]
MFP RF_W-ORIG     0.61 [0.50, 0.70]  0.57 [0.49, 0.62]  0.64 [0.55, 0.72]
MOE BRF-ORIG      0.47 [0.40, 0.53]  0.44 [0.37, 0.49]  0.49 [0.40, 0.56]
MOE BRF_W-ORIG    0.39 [0.34, 0.44]  0.37 [0.31, 0.42]  0.39 [0.30, 0.46]
MOE GP_M-ORIG     0.00 [0.00, 0.00]  0.42 [0.35, 0.47]  0.56 [0.46, 0.65]
MOE GP_M-SMOTE    0.48 [0.37, 0.58]  0.44 [0.37, 0.49]  0.49 [0.41, 0.56]
MOE GP_M-UNDER    0.34 [0.27, 0.39]  0.36 [0.29, 0.42]  0.42 [0.31, 0.49]
MOE GP_RBF-ORIG   0.09 [0.00, 0.14]  0.41 [0.34, 0.46]  0.55 [0.45, 0.64]
MOE GP_RBF-SMOTE  0.54 [0.43, 0.63]  0.45 [0.38, 0.50]  0.52 [0.41, 0.61]
MOE RF-ORIG       0.34 [0.27, 0.39]  0.36 [0.29, 0.42]  0.42 [0.36, 0.46]
MOE RF-SMOTE      0.46 [0.35, 0.54]  0.43 [0.37, 0.49]  0.47 [0.39, 0.54]
MOE RF-UNDER      0.33 [0.27, 0.37]  0.38 [0.31, 0.43]  0.42 [0.33, 0.49]
MOE RF_W-ORIG     0.38 [0.27, 0.45]  0.42 [0.35, 0.47]  0.49 [0.40, 0.56]
```


## recall with 95% CI by threshold, holdout (mean over NEKs)

```
threshold                       0.5  balanced accuracy                MCC
config                                                                   
MFP BRF-ORIG      0.84 [0.75, 0.91]  0.86 [0.78, 0.94]  0.65 [0.55, 0.75]
MFP BRF_W-ORIG    0.91 [0.84, 0.97]  0.82 [0.74, 0.90]  0.42 [0.35, 0.49]
MFP GP_M-ORIG     0.01 [0.00, 0.03]  0.84 [0.76, 0.92]  0.66 [0.56, 0.76]
MFP GP_M-SMOTE    0.43 [0.36, 0.51]  0.83 [0.73, 0.91]  0.61 [0.52, 0.70]
MFP GP_M-UNDER    0.87 [0.79, 0.95]  0.84 [0.76, 0.91]  0.65 [0.55, 0.74]
MFP GP_RBF-ORIG   0.08 [0.03, 0.15]  0.86 [0.78, 0.93]  0.68 [0.59, 0.77]
MFP GP_RBF-SMOTE  0.47 [0.39, 0.56]  0.87 [0.79, 0.94]  0.57 [0.48, 0.66]
MFP GP_RBF-UNDER  0.88 [0.80, 0.95]  0.86 [0.78, 0.94]  0.67 [0.58, 0.75]
MFP RF-ORIG       0.48 [0.39, 0.56]  0.82 [0.74, 0.90]  0.68 [0.59, 0.77]
MFP RF-SMOTE      0.57 [0.47, 0.65]  0.85 [0.77, 0.92]  0.58 [0.48, 0.67]
MFP RF-UNDER      0.87 [0.79, 0.95]  0.83 [0.75, 0.91]  0.51 [0.42, 0.60]
MFP RF_W-ORIG     0.49 [0.39, 0.59]  0.85 [0.76, 0.92]  0.63 [0.53, 0.72]
MOE BRF-ORIG      0.75 [0.64, 0.84]  0.84 [0.76, 0.92]  0.46 [0.37, 0.54]
MOE BRF_W-ORIG    0.71 [0.62, 0.80]  0.77 [0.68, 0.86]  0.51 [0.42, 0.60]
MOE GP_M-ORIG     0.00 [0.00, 0.00]  0.80 [0.69, 0.89]  0.53 [0.43, 0.63]
MOE GP_M-SMOTE    0.41 [0.31, 0.51]  0.79 [0.70, 0.87]  0.49 [0.41, 0.58]
MOE GP_M-UNDER    0.83 [0.74, 0.91]  0.80 [0.71, 0.88]  0.39 [0.31, 0.47]
MOE GP_RBF-ORIG   0.03 [0.00, 0.08]  0.78 [0.68, 0.87]  0.52 [0.42, 0.62]
MOE GP_RBF-SMOTE  0.47 [0.37, 0.57]  0.79 [0.70, 0.87]  0.48 [0.40, 0.57]
MOE RF-ORIG       0.24 [0.16, 0.32]  0.75 [0.65, 0.84]  0.42 [0.34, 0.49]
MOE RF-SMOTE      0.44 [0.34, 0.53]  0.81 [0.71, 0.89]  0.47 [0.38, 0.55]
MOE RF-UNDER      0.85 [0.77, 0.93]  0.78 [0.68, 0.87]  0.44 [0.33, 0.53]
MOE RF_W-ORIG     0.25 [0.17, 0.34]  0.83 [0.74, 0.91]  0.49 [0.40, 0.57]
```


## precision with 95% CI by threshold, holdout (mean over NEKs)

```
threshold                       0.5  balanced accuracy                MCC
config                                                                   
MFP BRF-ORIG      0.44 [0.37, 0.50]  0.36 [0.29, 0.42]  0.72 [0.62, 0.83]
MFP BRF_W-ORIG    0.29 [0.23, 0.34]  0.32 [0.25, 0.38]  0.79 [0.68, 0.91]
MFP GP_M-ORIG     1.00 [1.00, 1.00]  0.45 [0.38, 0.51]  0.71 [0.61, 0.81]
MFP GP_M-SMOTE    0.96 [0.90, 0.99]  0.38 [0.31, 0.45]  0.58 [0.48, 0.68]
MFP GP_M-UNDER    0.37 [0.30, 0.42]  0.38 [0.31, 0.44]  0.63 [0.54, 0.72]
MFP GP_RBF-ORIG   1.00 [1.00, 1.00]  0.43 [0.35, 0.49]  0.75 [0.67, 0.83]
MFP GP_RBF-SMOTE  0.83 [0.67, 0.94]  0.40 [0.32, 0.47]  0.60 [0.49, 0.73]
MFP GP_RBF-UNDER  0.33 [0.27, 0.40]  0.38 [0.30, 0.44]  0.62 [0.48, 0.72]
MFP RF-ORIG       0.82 [0.65, 0.99]  0.43 [0.35, 0.50]  0.71 [0.60, 0.81]
MFP RF-SMOTE      0.63 [0.51, 0.75]  0.42 [0.34, 0.48]  0.62 [0.51, 0.73]
MFP RF-UNDER      0.35 [0.28, 0.41]  0.39 [0.32, 0.45]  0.76 [0.63, 0.88]
MFP RF_W-ORIG     0.85 [0.71, 0.97]  0.45 [0.38, 0.52]  0.72 [0.60, 0.81]
MOE BRF-ORIG      0.39 [0.34, 0.43]  0.33 [0.27, 0.38]  0.71 [0.58, 0.82]
MOE BRF_W-ORIG    0.33 [0.29, 0.36]  0.29 [0.24, 0.34]  0.46 [0.33, 0.55]
MOE GP_M-ORIG        nan [nan, nan]  0.32 [0.26, 0.37]  0.64 [0.54, 0.75]
MOE GP_M-SMOTE    0.66 [0.50, 0.80]  0.34 [0.27, 0.40]  0.56 [0.46, 0.75]
MOE GP_M-UNDER    0.23 [0.17, 0.29]  0.26 [0.20, 0.32]  0.59 [0.43, 0.77]
MOE GP_RBF-ORIG   1.00 [1.00, 1.00]  0.31 [0.25, 0.37]  0.64 [0.53, 0.76]
MOE GP_RBF-SMOTE  0.68 [0.54, 0.82]  0.34 [0.27, 0.40]  0.66 [0.50, 0.81]
MOE RF-ORIG       1.00 [1.00, 1.00]  0.29 [0.22, 0.35]  0.60 [0.57, 0.78]
MOE RF-SMOTE      0.54 [0.42, 0.66]  0.33 [0.27, 0.39]  0.62 [0.52, 0.74]
MOE RF-UNDER      0.21 [0.16, 0.27]  0.28 [0.22, 0.34]  0.52 [0.47, 0.67]
MOE RF_W-ORIG     0.96 [0.86, 1.00]  0.31 [0.25, 0.37]  0.56 [0.46, 0.75]
```


## MCC difference to the best config within each threshold, holdout (Holm-adjusted p)

```
                                               best  diff_vs_best     lo     hi  p_holm
threshold         config                                                               
0.5               MFP BRF-ORIG        MFP RF_W-ORIG        -0.057 -0.146  0.055   1.000
                  MFP BRF_W-ORIG      MFP RF_W-ORIG        -0.193 -0.288 -0.079   0.022
                  MFP GP_M-ORIG       MFP RF_W-ORIG        -0.571 -0.666 -0.453   0.022
                  MFP GP_M-SMOTE      MFP RF_W-ORIG        -0.076 -0.169  0.010   0.510
                  MFP GP_M-UNDER      MFP RF_W-ORIG        -0.117 -0.206 -0.007   0.264
                  MFP GP_RBF-ORIG     MFP RF_W-ORIG        -0.453 -0.577 -0.329   0.022
                  MFP GP_RBF-SMOTE    MFP RF_W-ORIG        -0.040 -0.138  0.035   1.000
                  MFP GP_RBF-UNDER    MFP RF_W-ORIG        -0.139 -0.233 -0.026   0.150
                  MFP RF-ORIG         MFP RF_W-ORIG        -0.021 -0.104  0.054   1.000
                  MFP RF-SMOTE        MFP RF_W-ORIG        -0.040 -0.090  0.031   1.000
                  MFP RF-UNDER        MFP RF_W-ORIG        -0.130 -0.222 -0.017   0.171
                  MOE BRF-ORIG        MFP RF_W-ORIG        -0.139 -0.223 -0.034   0.036
                  MOE BRF_W-ORIG      MFP RF_W-ORIG        -0.224 -0.313 -0.114   0.022
                  MOE GP_M-ORIG       MFP RF_W-ORIG        -0.614 -0.698 -0.499   0.022
                  MOE GP_M-SMOTE      MFP RF_W-ORIG        -0.132 -0.248 -0.011   0.264
                  MOE GP_M-UNDER      MFP RF_W-ORIG        -0.277 -0.369 -0.160   0.022
                  MOE GP_RBF-ORIG     MFP RF_W-ORIG        -0.527 -0.662 -0.416   0.022
                  MOE GP_RBF-SMOTE    MFP RF_W-ORIG        -0.077 -0.170  0.027   0.795
                  MOE RF-ORIG         MFP RF_W-ORIG        -0.274 -0.383 -0.155   0.022
                  MOE RF-SMOTE        MFP RF_W-ORIG        -0.158 -0.264 -0.045   0.099
                  MOE RF-UNDER        MFP RF_W-ORIG        -0.287 -0.378 -0.173   0.022
                  MOE RF_W-ORIG       MFP RF_W-ORIG        -0.238 -0.359 -0.145   0.022
balanced accuracy MFP BRF-ORIG        MFP RF_W-ORIG        -0.076 -0.109 -0.046   0.022
                  MFP BRF_W-ORIG      MFP RF_W-ORIG        -0.127 -0.181 -0.072   0.022
                  MFP GP_M-ORIG       MFP RF_W-ORIG        -0.010 -0.040  0.018   0.614
                  MFP GP_M-SMOTE      MFP RF_W-ORIG        -0.052 -0.102 -0.007   0.189
                  MFP GP_M-UNDER      MFP RF_W-ORIG        -0.060 -0.106 -0.020   0.072
                  MFP GP_RBF-ORIG     MFP RF_W-ORIG        -0.018 -0.056  0.017   0.614
                  MFP GP_RBF-SMOTE    MFP RF_W-ORIG        -0.033 -0.074  0.008   0.565
                  MFP GP_RBF-UNDER    MFP RF_W-ORIG        -0.053 -0.097 -0.015   0.045
                  MFP RF-ORIG         MFP RF_W-ORIG        -0.024 -0.062  0.005   0.565
                  MFP RF-SMOTE        MFP RF_W-ORIG        -0.028 -0.066  0.007   0.565
                  MFP RF-UNDER        MFP RF_W-ORIG        -0.052 -0.100 -0.004   0.198
                  MOE BRF-ORIG        MFP RF_W-ORIG        -0.131 -0.185 -0.078   0.022
                  MOE BRF_W-ORIG      MFP RF_W-ORIG        -0.194 -0.237 -0.145   0.022
                  MOE GP_M-ORIG       MFP RF_W-ORIG        -0.148 -0.204 -0.095   0.022
                  MOE GP_M-SMOTE      MFP RF_W-ORIG        -0.127 -0.179 -0.079   0.022
                  MOE GP_M-UNDER      MFP RF_W-ORIG        -0.206 -0.263 -0.148   0.022
                  MOE GP_RBF-ORIG     MFP RF_W-ORIG        -0.159 -0.220 -0.105   0.022
                  MOE GP_RBF-SMOTE    MFP RF_W-ORIG        -0.118 -0.165 -0.071   0.022
                  MOE RF-ORIG         MFP RF_W-ORIG        -0.203 -0.265 -0.143   0.022
                  MOE RF-SMOTE        MFP RF_W-ORIG        -0.132 -0.179 -0.083   0.022
                  MOE RF-UNDER        MFP RF_W-ORIG        -0.188 -0.249 -0.129   0.022
                  MOE RF_W-ORIG       MFP RF_W-ORIG        -0.144 -0.195 -0.095   0.022
MCC               MFP BRF-ORIG      MFP GP_RBF-ORIG        -0.012 -0.054  0.033   1.000
                  MFP BRF_W-ORIG    MFP GP_RBF-ORIG        -0.219 -0.282 -0.133   0.022
                  MFP GP_M-ORIG     MFP GP_RBF-ORIG        -0.014 -0.053  0.027   1.000
                  MFP GP_M-SMOTE    MFP GP_RBF-ORIG        -0.113 -0.170 -0.051   0.022
                  MFP GP_M-UNDER    MFP GP_RBF-ORIG        -0.059 -0.114  0.004   0.375
                  MFP GP_RBF-SMOTE  MFP GP_RBF-ORIG        -0.121 -0.193 -0.043   0.022
                  MFP GP_RBF-UNDER  MFP GP_RBF-ORIG        -0.082 -0.163 -0.009   0.259
                  MFP RF-ORIG       MFP GP_RBF-ORIG        -0.006 -0.071  0.061   1.000
                  MFP RF-SMOTE      MFP GP_RBF-ORIG        -0.109 -0.176 -0.042   0.070
                  MFP RF-UNDER      MFP GP_RBF-ORIG        -0.089 -0.183 -0.002   0.259
                  MFP RF_W-ORIG     MFP GP_RBF-ORIG        -0.035 -0.099  0.023   0.868
                  MOE BRF-ORIG      MFP GP_RBF-ORIG        -0.184 -0.270 -0.099   0.022
                  MOE BRF_W-ORIG    MFP GP_RBF-ORIG        -0.287 -0.377 -0.195   0.022
                  MOE GP_M-ORIG     MFP GP_RBF-ORIG        -0.118 -0.208 -0.020   0.168
                  MOE GP_M-SMOTE    MFP GP_RBF-ORIG        -0.182 -0.276 -0.090   0.022
                  MOE GP_M-UNDER    MFP GP_RBF-ORIG        -0.258 -0.378 -0.159   0.022
                  MOE GP_RBF-ORIG   MFP GP_RBF-ORIG        -0.121 -0.214 -0.026   0.099
                  MOE GP_RBF-SMOTE  MFP GP_RBF-ORIG        -0.151 -0.261 -0.046   0.033
                  MOE RF-ORIG       MFP GP_RBF-ORIG        -0.257 -0.335 -0.162   0.022
                  MOE RF-SMOTE      MFP GP_RBF-ORIG        -0.206 -0.292 -0.125   0.022
                  MOE RF-UNDER      MFP GP_RBF-ORIG        -0.254 -0.352 -0.154   0.022
                  MOE RF_W-ORIG     MFP GP_RBF-ORIG        -0.184 -0.271 -0.102   0.022
```


## MCC with 95% CI by threshold, external (mean over NEKs)

Paired bootstrap over compounds (1000 draws), per NEK on shared resamples, averaged over the 6 NEKs; thresholds held fixed (selected on k-fold OOF, applied unchanged), so the CIs describe test-set sampling noise only. plots/threshold_ci_analysis.py.

```
threshold                          0.5  balanced accuracy                 MCC
config                                                                       
MFP BRF-ORIG         0.24 [0.21, 0.27]  0.22 [0.20, 0.24]   0.09 [0.06, 0.13]
MFP BRF_W-ORIG       0.20 [0.18, 0.22]  0.21 [0.18, 0.24]   0.06 [0.04, 0.10]
MFP GP_M-ORIG        0.00 [0.00, 0.00]  0.28 [0.25, 0.30]   0.13 [0.09, 0.18]
MFP GP_M-SMOTE       0.06 [0.03, 0.10]  0.21 [0.19, 0.24]   0.14 [0.11, 0.18]
MFP GP_M-UNDER       0.24 [0.21, 0.26]  0.24 [0.21, 0.27]   0.10 [0.07, 0.15]
MFP GP_RBF-ORIG     0.01 [-0.01, 0.03]  0.26 [0.24, 0.29]   0.16 [0.12, 0.20]
MFP GP_RBF-SMOTE     0.07 [0.03, 0.11]  0.21 [0.18, 0.23]   0.07 [0.04, 0.11]
MFP GP_RBF-UNDER     0.25 [0.22, 0.27]  0.23 [0.21, 0.26]   0.14 [0.10, 0.18]
MFP RF-ORIG          0.06 [0.02, 0.09]  0.25 [0.22, 0.28]   0.09 [0.06, 0.13]
MFP RF-SMOTE         0.13 [0.09, 0.17]  0.24 [0.22, 0.27]   0.15 [0.11, 0.19]
MFP RF-UNDER         0.24 [0.22, 0.26]  0.24 [0.21, 0.26]   0.08 [0.04, 0.12]
MFP RF_W-ORIG        0.08 [0.04, 0.12]  0.22 [0.20, 0.25]   0.11 [0.08, 0.15]
MOE BRF-ORIG         0.14 [0.11, 0.18]  0.17 [0.14, 0.20]  0.04 [-0.00, 0.07]
MOE BRF_W-ORIG       0.09 [0.05, 0.12]  0.07 [0.04, 0.11]   0.04 [0.01, 0.07]
MOE GP_M-ORIG        0.00 [0.00, 0.00]  0.14 [0.10, 0.17]   0.10 [0.05, 0.16]
MOE GP_M-SMOTE       0.07 [0.03, 0.11]  0.14 [0.11, 0.18]   0.07 [0.03, 0.11]
MOE GP_M-UNDER       0.14 [0.12, 0.17]  0.15 [0.12, 0.18]   0.07 [0.02, 0.11]
MOE GP_RBF-ORIG      0.00 [0.00, 0.00]  0.14 [0.10, 0.17]   0.13 [0.08, 0.18]
MOE GP_RBF-SMOTE     0.07 [0.02, 0.10]  0.13 [0.09, 0.16]   0.06 [0.02, 0.10]
MOE RF-ORIG       -0.01 [-0.02, -0.01]  0.18 [0.15, 0.21]   0.10 [0.06, 0.14]
MOE RF-SMOTE        0.04 [-0.00, 0.08]  0.16 [0.13, 0.19]   0.05 [0.01, 0.09]
MOE RF-UNDER         0.15 [0.11, 0.18]  0.13 [0.09, 0.16]   0.09 [0.05, 0.12]
MOE RF_W-ORIG      -0.01 [-0.02, 0.02]  0.14 [0.11, 0.17]  0.03 [-0.00, 0.07]
```


## recall with 95% CI by threshold, external (mean over NEKs)

```
threshold                       0.5  balanced accuracy                MCC
config                                                                   
MFP BRF-ORIG      0.78 [0.74, 0.81]  0.85 [0.82, 0.89]  0.29 [0.25, 0.35]
MFP BRF_W-ORIG    0.88 [0.85, 0.92]  0.80 [0.75, 0.85]  0.16 [0.13, 0.20]
MFP GP_M-ORIG     0.00 [0.00, 0.00]  0.93 [0.90, 0.96]  0.31 [0.26, 0.36]
MFP GP_M-SMOTE    0.11 [0.08, 0.15]  0.86 [0.82, 0.90]  0.42 [0.38, 0.48]
MFP GP_M-UNDER    0.91 [0.88, 0.94]  0.87 [0.84, 0.91]  0.27 [0.22, 0.32]
MFP GP_RBF-ORIG   0.00 [0.00, 0.01]  0.91 [0.87, 0.94]  0.38 [0.33, 0.44]
MFP GP_RBF-SMOTE  0.15 [0.12, 0.19]  0.84 [0.79, 0.88]  0.24 [0.20, 0.29]
MFP GP_RBF-UNDER  0.95 [0.92, 0.98]  0.85 [0.81, 0.88]  0.34 [0.31, 0.39]
MFP RF-ORIG       0.10 [0.07, 0.14]  0.86 [0.82, 0.91]  0.24 [0.19, 0.28]
MFP RF-SMOTE      0.37 [0.32, 0.43]  0.93 [0.90, 0.96]  0.41 [0.36, 0.47]
MFP RF-UNDER      0.92 [0.89, 0.95]  0.83 [0.79, 0.87]  0.21 [0.17, 0.25]
MFP RF_W-ORIG     0.15 [0.12, 0.19]  0.85 [0.82, 0.88]  0.32 [0.28, 0.38]
MOE BRF-ORIG      0.53 [0.47, 0.59]  0.76 [0.71, 0.81]  0.14 [0.09, 0.18]
MOE BRF_W-ORIG    0.42 [0.36, 0.48]  0.51 [0.45, 0.57]  0.23 [0.20, 0.27]
MOE GP_M-ORIG     0.00 [0.00, 0.00]  0.69 [0.64, 0.74]  0.17 [0.13, 0.22]
MOE GP_M-SMOTE    0.10 [0.06, 0.13]  0.65 [0.59, 0.71]  0.15 [0.11, 0.20]
MOE GP_M-UNDER    0.82 [0.78, 0.86]  0.77 [0.72, 0.81]  0.21 [0.16, 0.25]
MOE GP_RBF-ORIG   0.00 [0.00, 0.00]  0.67 [0.62, 0.72]  0.20 [0.15, 0.25]
MOE GP_RBF-SMOTE  0.10 [0.07, 0.14]  0.57 [0.51, 0.62]  0.14 [0.10, 0.18]
MOE RF-ORIG       0.00 [0.00, 0.00]  0.80 [0.75, 0.85]  0.22 [0.17, 0.26]
MOE RF-SMOTE      0.06 [0.04, 0.10]  0.75 [0.69, 0.80]  0.12 [0.08, 0.16]
MOE RF-UNDER      0.82 [0.77, 0.87]  0.65 [0.59, 0.70]  0.27 [0.22, 0.32]
MOE RF_W-ORIG     0.01 [0.00, 0.02]  0.74 [0.69, 0.79]  0.15 [0.10, 0.19]
```


## precision with 95% CI by threshold, external (mean over NEKs)

```
threshold                       0.5  balanced accuracy                MCC
config                                                                   
MFP BRF-ORIG      0.19 [0.17, 0.21]  0.17 [0.15, 0.19]  0.15 [0.13, 0.19]
MFP BRF_W-ORIG    0.16 [0.14, 0.17]  0.17 [0.15, 0.19]  0.13 [0.11, 0.17]
MFP GP_M-ORIG        nan [nan, nan]  0.19 [0.17, 0.21]  0.19 [0.16, 0.24]
MFP GP_M-SMOTE    0.16 [0.12, 0.21]  0.16 [0.15, 0.18]  0.17 [0.15, 0.20]
MFP GP_M-UNDER    0.17 [0.16, 0.19]  0.18 [0.16, 0.20]  0.18 [0.14, 0.23]
MFP GP_RBF-ORIG   0.67 [0.00, 1.00]  0.18 [0.16, 0.20]  0.19 [0.16, 0.22]
MFP GP_RBF-SMOTE  0.17 [0.13, 0.21]  0.17 [0.15, 0.18]  0.15 [0.12, 0.18]
MFP GP_RBF-UNDER  0.17 [0.15, 0.19]  0.18 [0.16, 0.20]  0.21 [0.16, 0.26]
MFP RF-ORIG       0.15 [0.12, 0.23]  0.19 [0.17, 0.21]  0.17 [0.13, 0.21]
MFP RF-SMOTE      0.17 [0.15, 0.20]  0.17 [0.16, 0.19]  0.18 [0.15, 0.22]
MFP RF-UNDER      0.17 [0.15, 0.19]  0.18 [0.16, 0.20]  0.16 [0.13, 0.20]
MFP RF_W-ORIG     0.18 [0.13, 0.24]  0.17 [0.15, 0.19]  0.16 [0.13, 0.21]
MOE BRF-ORIG      0.17 [0.14, 0.19]  0.16 [0.14, 0.18]  0.12 [0.07, 0.17]
MOE BRF_W-ORIG    0.14 [0.12, 0.17]  0.13 [0.12, 0.15]  0.12 [0.09, 0.16]
MOE GP_M-ORIG        nan [nan, nan]  0.14 [0.13, 0.16]  0.24 [0.16, 0.33]
MOE GP_M-SMOTE    0.17 [0.11, 0.23]  0.16 [0.14, 0.18]  0.16 [0.12, 0.25]
MOE GP_M-UNDER    0.14 [0.12, 0.16]  0.15 [0.13, 0.16]  0.17 [0.06, 0.28]
MOE GP_RBF-ORIG      nan [nan, nan]  0.14 [0.13, 0.16]  0.24 [0.18, 0.30]
MOE GP_RBF-SMOTE  0.16 [0.10, 0.21]  0.15 [0.13, 0.17]  0.14 [0.10, 0.19]
MOE RF-ORIG       0.00 [0.00, 0.00]  0.16 [0.14, 0.18]  0.21 [0.15, 0.31]
MOE RF-SMOTE      0.15 [0.09, 0.22]  0.15 [0.14, 0.17]  0.17 [0.11, 0.24]
MOE RF-UNDER      0.14 [0.13, 0.16]  0.15 [0.13, 0.17]  0.11 [0.08, 0.15]
MOE RF_W-ORIG     0.06 [0.00, 0.25]  0.14 [0.13, 0.16]  0.14 [0.09, 0.19]
```


## MCC difference to the best config within each threshold, external (Holm-adjusted p)

```
                                                best  diff_vs_best     lo     hi  p_holm
threshold         config                                                                
0.5               MFP BRF-ORIG      MFP GP_RBF-UNDER        -0.004 -0.031  0.025   1.000
                  MFP BRF_W-ORIG    MFP GP_RBF-UNDER        -0.045 -0.070 -0.020   0.022
                  MFP GP_M-ORIG     MFP GP_RBF-UNDER        -0.246 -0.266 -0.222   0.022
                  MFP GP_M-SMOTE    MFP GP_RBF-UNDER        -0.182 -0.222 -0.140   0.022
                  MFP GP_M-UNDER    MFP GP_RBF-UNDER        -0.006 -0.022  0.010   1.000
                  MFP GP_RBF-ORIG   MFP GP_RBF-UNDER        -0.234 -0.263 -0.206   0.022
                  MFP GP_RBF-SMOTE  MFP GP_RBF-UNDER        -0.177 -0.218 -0.135   0.022
                  MFP RF-ORIG       MFP GP_RBF-UNDER        -0.188 -0.225 -0.150   0.022
                  MFP RF-SMOTE      MFP GP_RBF-UNDER        -0.116 -0.153 -0.072   0.022
                  MFP RF-UNDER      MFP GP_RBF-UNDER        -0.005 -0.024  0.013   1.000
                  MFP RF_W-ORIG     MFP GP_RBF-UNDER        -0.165 -0.209 -0.119   0.022
                  MOE BRF-ORIG      MFP GP_RBF-UNDER        -0.101 -0.139 -0.060   0.022
                  MOE BRF_W-ORIG    MFP GP_RBF-UNDER        -0.160 -0.200 -0.116   0.022
                  MOE GP_M-ORIG     MFP GP_RBF-UNDER        -0.246 -0.266 -0.222   0.022
                  MOE GP_M-SMOTE    MFP GP_RBF-UNDER        -0.175 -0.222 -0.129   0.022
                  MOE GP_M-UNDER    MFP GP_RBF-UNDER        -0.101 -0.134 -0.070   0.022
                  MOE GP_RBF-ORIG   MFP GP_RBF-UNDER        -0.246 -0.266 -0.222   0.022
                  MOE GP_RBF-SMOTE  MFP GP_RBF-UNDER        -0.180 -0.226 -0.134   0.022
                  MOE RF-ORIG       MFP GP_RBF-UNDER        -0.259 -0.280 -0.235   0.022
                  MOE RF-SMOTE      MFP GP_RBF-UNDER        -0.207 -0.251 -0.155   0.022
                  MOE RF-UNDER      MFP GP_RBF-UNDER        -0.098 -0.133 -0.068   0.022
                  MOE RF_W-ORIG     MFP GP_RBF-UNDER        -0.252 -0.281 -0.217   0.022
balanced accuracy MFP BRF-ORIG         MFP GP_M-ORIG        -0.058 -0.076 -0.038   0.022
                  MFP BRF_W-ORIG       MFP GP_M-ORIG        -0.067 -0.095 -0.037   0.022
                  MFP GP_M-SMOTE       MFP GP_M-ORIG        -0.066 -0.092 -0.039   0.022
                  MFP GP_M-UNDER       MFP GP_M-ORIG        -0.037 -0.058 -0.017   0.022
                  MFP GP_RBF-ORIG      MFP GP_M-ORIG        -0.015 -0.031 -0.002   0.038
                  MFP GP_RBF-SMOTE     MFP GP_M-ORIG        -0.073 -0.102 -0.047   0.022
                  MFP GP_RBF-UNDER     MFP GP_M-ORIG        -0.049 -0.073 -0.026   0.022
                  MFP RF-ORIG          MFP GP_M-ORIG        -0.027 -0.050 -0.004   0.038
                  MFP RF-SMOTE         MFP GP_M-ORIG        -0.037 -0.054 -0.020   0.022
                  MFP RF-UNDER         MFP GP_M-ORIG        -0.044 -0.068 -0.021   0.022
                  MFP RF_W-ORIG        MFP GP_M-ORIG        -0.058 -0.077 -0.039   0.022
                  MOE BRF-ORIG         MFP GP_M-ORIG        -0.108 -0.140 -0.077   0.022
                  MOE BRF_W-ORIG       MFP GP_M-ORIG        -0.208 -0.246 -0.167   0.022
                  MOE GP_M-ORIG        MFP GP_M-ORIG        -0.144 -0.179 -0.108   0.022
                  MOE GP_M-SMOTE       MFP GP_M-ORIG        -0.137 -0.172 -0.103   0.022
                  MOE GP_M-UNDER       MFP GP_M-ORIG        -0.131 -0.164 -0.098   0.022
                  MOE GP_RBF-ORIG      MFP GP_M-ORIG        -0.145 -0.179 -0.110   0.022
                  MOE GP_RBF-SMOTE     MFP GP_M-ORIG        -0.154 -0.191 -0.116   0.022
                  MOE RF-ORIG          MFP GP_M-ORIG        -0.101 -0.131 -0.068   0.022
                  MOE RF-SMOTE         MFP GP_M-ORIG        -0.119 -0.152 -0.087   0.022
                  MOE RF-UNDER         MFP GP_M-ORIG        -0.152 -0.186 -0.116   0.022
                  MOE RF_W-ORIG        MFP GP_M-ORIG        -0.141 -0.173 -0.109   0.022
MCC               MFP BRF-ORIG       MFP GP_RBF-ORIG        -0.062 -0.092 -0.031   0.022
                  MFP BRF_W-ORIG     MFP GP_RBF-ORIG        -0.093 -0.134 -0.053   0.022
                  MFP GP_M-ORIG      MFP GP_RBF-ORIG        -0.027 -0.058  0.006   0.575
                  MFP GP_M-SMOTE     MFP GP_RBF-ORIG        -0.012 -0.051  0.025   1.000
                  MFP GP_M-UNDER     MFP GP_RBF-ORIG        -0.051 -0.089 -0.009   0.104
                  MFP GP_RBF-SMOTE   MFP GP_RBF-ORIG        -0.084 -0.123 -0.043   0.022
                  MFP GP_RBF-UNDER   MFP GP_RBF-ORIG        -0.017 -0.061  0.026   1.000
                  MFP RF-ORIG        MFP GP_RBF-ORIG        -0.064 -0.101 -0.025   0.022
                  MFP RF-SMOTE       MFP GP_RBF-ORIG        -0.007 -0.048  0.035   1.000
                  MFP RF-UNDER       MFP GP_RBF-ORIG        -0.078 -0.116 -0.036   0.022
                  MFP RF_W-ORIG      MFP GP_RBF-ORIG        -0.041 -0.075 -0.005   0.189
                  MOE BRF-ORIG       MFP GP_RBF-ORIG        -0.121 -0.171 -0.076   0.022
                  MOE BRF_W-ORIG     MFP GP_RBF-ORIG        -0.114 -0.161 -0.069   0.022
                  MOE GP_M-ORIG      MFP GP_RBF-ORIG        -0.052 -0.103  0.000   0.318
                  MOE GP_M-SMOTE     MFP GP_RBF-ORIG        -0.085 -0.134 -0.039   0.022
                  MOE GP_M-UNDER     MFP GP_RBF-ORIG        -0.087 -0.138 -0.035   0.022
                  MOE GP_RBF-ORIG    MFP GP_RBF-ORIG        -0.024 -0.072  0.025   1.000
                  MOE GP_RBF-SMOTE   MFP GP_RBF-ORIG        -0.098 -0.149 -0.051   0.022
                  MOE RF-ORIG        MFP GP_RBF-ORIG        -0.056 -0.111 -0.012   0.099
                  MOE RF-SMOTE       MFP GP_RBF-ORIG        -0.108 -0.158 -0.061   0.022
                  MOE RF-UNDER       MFP GP_RBF-ORIG        -0.070 -0.113 -0.029   0.030
                  MOE RF_W-ORIG      MFP GP_RBF-ORIG        -0.123 -0.171 -0.072   0.022
```


## Effect of the threshold criterion on MCC (paired, per config)

```
                                              mean_diff  n_configs  n_CI_above_0  n_CI_below_0
split    comparison                                                                           
external MCC thr minus 0.5 thr                   -0.006         23             7             9
         MCC thr minus balanced accuracy thr     -0.098         23             0            20
         balanced accuracy thr minus 0.5 thr      0.092         23            14             1
holdout  MCC thr minus 0.5 thr                    0.136         23            11             0
         MCC thr minus balanced accuracy thr      0.076         23             8             0
         balanced accuracy thr minus 0.5 thr      0.061         23             7             1
```
