# Paper tables at the CV-selected thresholds

Threshold-branch companion to paper_tables.md (default 0.5 threshold). RF with 100 trees. Notebooks run with TH=fixed_0.5 / cv_balanced_accuracy / cv_mcc (cv_mcc for 4-2 and 4-3, via plots/prod_results_at_criterion.py and plots/kfold_results_at_criterion.py).
The CV thresholds are selected on out-of-fold predictions per configuration (median over repeats) and then applied to holdout and external.


## 4-3 recall, 0.5 threshold: mean ± SD over the 6 datasets (MFP)

```
                Holdout     External
Model                               
ORIG GP-M   0.01 ± 0.03  0.00 ± 0.00
UNDER GP-M  0.87 ± 0.09  0.91 ± 0.15
SMOTE GP-M  0.43 ± 0.38  0.11 ± 0.13
ORIG RF     0.46 ± 0.33  0.09 ± 0.10
ORIG RF-W   0.50 ± 0.29  0.16 ± 0.17
ORIG BRF    0.82 ± 0.13  0.79 ± 0.31
ORIG BRF-W  0.90 ± 0.08  0.86 ± 0.20
UNDER RF    0.88 ± 0.08  0.88 ± 0.19
SMOTE RF    0.57 ± 0.25  0.38 ± 0.23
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
ORIG BRF-W  0.76 ± 0.13  0.41 ± 0.15
UNDER RF    0.85 ± 0.09  0.47 ± 0.17
SMOTE RF    0.98 ± 0.01  0.81 ± 0.09
```


## 4-3 precision, 0.5 threshold: mean ± SD over the 6 datasets (MFP)

```
                Holdout     External
Model                               
ORIG GP-M   0.17 ± 0.41  0.00 ± 0.00
UNDER GP-M  0.37 ± 0.27  0.17 ± 0.13
SMOTE GP-M  0.80 ± 0.39  0.16 ± 0.22
ORIG RF     0.88 ± 0.20  0.14 ± 0.20
ORIG RF-W   0.88 ± 0.16  0.19 ± 0.19
ORIG BRF    0.43 ± 0.25  0.19 ± 0.14
ORIG BRF-W  0.28 ± 0.23  0.15 ± 0.13
UNDER RF    0.34 ± 0.22  0.18 ± 0.15
SMOTE RF    0.65 ± 0.22  0.18 ± 0.15
```


## 4-3 MCC, 0.5 threshold: mean ± SD over the 6 datasets (MFP)

```
                Holdout     External
Model                               
ORIG GP-M   0.04 ± 0.11  0.00 ± 0.00
UNDER GP-M  0.50 ± 0.21  0.24 ± 0.10
SMOTE GP-M  0.54 ± 0.36  0.06 ± 0.13
ORIG RF     0.60 ± 0.29  0.05 ± 0.09
ORIG RF-W   0.63 ± 0.25  0.09 ± 0.12
ORIG BRF    0.54 ± 0.20  0.25 ± 0.14
ORIG BRF-W  0.40 ± 0.22  0.18 ± 0.11
UNDER RF    0.48 ± 0.19  0.23 ± 0.16
SMOTE RF    0.58 ± 0.23  0.14 ± 0.14
```


## 4-3 balanced_accuracy, 0.5 threshold: mean ± SD over the 6 datasets (MFP)

```
                Holdout     External
Model                               
ORIG GP-M   0.51 ± 0.01  0.50 ± 0.00
UNDER GP-M  0.87 ± 0.06  0.69 ± 0.03
SMOTE GP-M  0.72 ± 0.19  0.53 ± 0.05
ORIG RF     0.73 ± 0.16  0.52 ± 0.03
ORIG RF-W   0.75 ± 0.15  0.54 ± 0.05
ORIG BRF    0.87 ± 0.07  0.70 ± 0.09
ORIG BRF-W  0.83 ± 0.09  0.64 ± 0.05
UNDER RF    0.86 ± 0.06  0.68 ± 0.10
SMOTE RF    0.78 ± 0.13  0.59 ± 0.07
```


## 4-3 ROC_AUC, 0.5 threshold: mean ± SD over the 6 datasets (MFP)

```
                Holdout     External
Model                               
ORIG GP-M   0.93 ± 0.04  0.77 ± 0.07
UNDER GP-M  0.93 ± 0.05  0.75 ± 0.06
SMOTE GP-M  0.93 ± 0.04  0.72 ± 0.06
ORIG RF     0.90 ± 0.06  0.74 ± 0.04
ORIG RF-W   0.91 ± 0.05  0.76 ± 0.04
ORIG BRF    0.93 ± 0.04  0.75 ± 0.10
ORIG BRF-W  0.90 ± 0.07  0.71 ± 0.05
UNDER RF    0.92 ± 0.06  0.71 ± 0.09
SMOTE RF    0.90 ± 0.05  0.76 ± 0.03
```


## 4-3 average_precision, 0.5 threshold: mean ± SD over the 6 datasets (MFP)

```
                Holdout     External
Model                               
ORIG GP-M   0.74 ± 0.17  0.24 ± 0.14
UNDER GP-M  0.69 ± 0.20  0.23 ± 0.14
SMOTE GP-M  0.66 ± 0.24  0.22 ± 0.16
ORIG RF     0.69 ± 0.21  0.21 ± 0.14
ORIG RF-W   0.70 ± 0.22  0.22 ± 0.13
ORIG BRF    0.71 ± 0.18  0.22 ± 0.15
ORIG BRF-W  0.57 ± 0.32  0.20 ± 0.15
UNDER RF    0.65 ± 0.22  0.20 ± 0.14
SMOTE RF    0.62 ± 0.26  0.22 ± 0.15
```


## 4-3 average_precision_over_base, 0.5 threshold: mean ± SD over the 6 datasets (MFP)

```
                 Holdout     External
Model                                
ORIG GP-M   11.98 ± 2.40  2.46 ± 0.72
UNDER GP-M  11.18 ± 2.74  2.37 ± 0.59
SMOTE GP-M  10.30 ± 1.82  2.10 ± 0.48
ORIG RF     10.90 ± 2.01  2.11 ± 0.36
ORIG RF-W   11.01 ± 1.73  2.29 ± 0.62
ORIG BRF    11.43 ± 2.01  2.24 ± 0.62
ORIG BRF-W   8.24 ± 2.66  1.98 ± 0.41
UNDER RF    10.32 ± 2.57  2.00 ± 0.58
SMOTE RF     9.56 ± 2.37  2.16 ± 0.28
```


## 4-3 enrichment_over_base, 0.5 threshold: mean ± SD over the 6 datasets (MFP)

```
                 Holdout     External
Model                                
ORIG GP-M    14.46 ± nan    nan ± nan
UNDER GP-M   5.31 ± 2.05  1.68 ± 0.33
SMOTE GP-M  15.43 ± 6.43  1.29 ± 1.34
ORIG RF     14.21 ± 3.36  1.06 ± 0.94
ORIG RF-W   14.31 ± 2.99  1.79 ± 1.63
ORIG BRF     6.53 ± 1.97  1.88 ± 0.54
ORIG BRF-W   3.75 ± 1.83  1.39 ± 0.08
UNDER RF     4.89 ± 1.82  1.66 ± 0.63
SMOTE RF    10.24 ± 2.07  1.61 ± 0.43
```


## 4-3 recall, balanced-accuracy CV threshold: mean ± SD over the 6 datasets (MFP)

```
                Holdout     External
Model                               
ORIG GP-M   0.84 ± 0.07  0.93 ± 0.08
UNDER GP-M  0.84 ± 0.14  0.87 ± 0.17
SMOTE GP-M  0.83 ± 0.12  0.86 ± 0.21
ORIG RF     0.82 ± 0.07  0.85 ± 0.10
ORIG RF-W   0.85 ± 0.08  0.89 ± 0.17
ORIG BRF    0.86 ± 0.08  0.90 ± 0.22
ORIG BRF-W  0.79 ± 0.18  0.76 ± 0.14
UNDER RF    0.82 ± 0.15  0.83 ± 0.30
SMOTE RF    0.85 ± 0.06  0.92 ± 0.12
```


## 4-3 specificity, balanced-accuracy CV threshold: mean ± SD over the 6 datasets (MFP)

```
                Holdout     External
Model                               
ORIG GP-M   0.91 ± 0.06  0.54 ± 0.08
UNDER GP-M  0.89 ± 0.06  0.52 ± 0.14
SMOTE GP-M  0.90 ± 0.04  0.49 ± 0.09
ORIG RF     0.91 ± 0.07  0.59 ± 0.09
ORIG RF-W   0.93 ± 0.05  0.53 ± 0.11
ORIG BRF    0.87 ± 0.06  0.46 ± 0.06
ORIG BRF-W  0.85 ± 0.10  0.54 ± 0.13
UNDER RF    0.89 ± 0.06  0.54 ± 0.18
SMOTE RF    0.90 ± 0.07  0.50 ± 0.13
```


## 4-3 precision, balanced-accuracy CV threshold: mean ± SD over the 6 datasets (MFP)

```
                Holdout     External
Model                               
ORIG GP-M   0.45 ± 0.29  0.19 ± 0.13
UNDER GP-M  0.38 ± 0.23  0.18 ± 0.14
SMOTE GP-M  0.38 ± 0.15  0.16 ± 0.13
ORIG RF     0.46 ± 0.28  0.19 ± 0.14
ORIG RF-W   0.48 ± 0.26  0.18 ± 0.13
ORIG BRF    0.35 ± 0.20  0.16 ± 0.14
ORIG BRF-W  0.32 ± 0.21  0.16 ± 0.13
UNDER RF    0.37 ± 0.20  0.18 ± 0.15
SMOTE RF    0.41 ± 0.23  0.18 ± 0.12
```


## 4-3 MCC, balanced-accuracy CV threshold: mean ± SD over the 6 datasets (MFP)

```
                Holdout     External
Model                               
ORIG GP-M   0.56 ± 0.22  0.28 ± 0.10
UNDER GP-M  0.51 ± 0.20  0.24 ± 0.12
SMOTE GP-M  0.51 ± 0.15  0.21 ± 0.11
ORIG RF     0.56 ± 0.23  0.26 ± 0.08
ORIG RF-W   0.59 ± 0.20  0.25 ± 0.10
ORIG BRF    0.49 ± 0.18  0.22 ± 0.16
ORIG BRF-W  0.44 ± 0.23  0.18 ± 0.09
UNDER RF    0.49 ± 0.19  0.24 ± 0.17
SMOTE RF    0.54 ± 0.19  0.25 ± 0.09
```


## 4-3 balanced_accuracy, balanced-accuracy CV threshold: mean ± SD over the 6 datasets (MFP)

```
                Holdout     External
Model                               
ORIG GP-M   0.87 ± 0.05  0.74 ± 0.04
UNDER GP-M  0.86 ± 0.08  0.70 ± 0.05
SMOTE GP-M  0.86 ± 0.06  0.68 ± 0.07
ORIG RF     0.87 ± 0.07  0.72 ± 0.02
ORIG RF-W   0.89 ± 0.05  0.71 ± 0.05
ORIG BRF    0.87 ± 0.05  0.68 ± 0.10
ORIG BRF-W  0.82 ± 0.11  0.65 ± 0.04
UNDER RF    0.85 ± 0.08  0.68 ± 0.11
SMOTE RF    0.88 ± 0.06  0.71 ± 0.04
```


## 4-3 ROC_AUC, balanced-accuracy CV threshold: mean ± SD over the 6 datasets (MFP)

```
                Holdout     External
Model                               
ORIG GP-M   0.93 ± 0.04  0.77 ± 0.07
UNDER GP-M  0.93 ± 0.05  0.75 ± 0.06
SMOTE GP-M  0.93 ± 0.04  0.72 ± 0.06
ORIG RF     0.90 ± 0.06  0.74 ± 0.04
ORIG RF-W   0.91 ± 0.05  0.76 ± 0.04
ORIG BRF    0.93 ± 0.04  0.75 ± 0.10
ORIG BRF-W  0.90 ± 0.07  0.71 ± 0.05
UNDER RF    0.92 ± 0.06  0.71 ± 0.09
SMOTE RF    0.90 ± 0.05  0.76 ± 0.03
```


## 4-3 average_precision, balanced-accuracy CV threshold: mean ± SD over the 6 datasets (MFP)

```
                Holdout     External
Model                               
ORIG GP-M   0.74 ± 0.17  0.24 ± 0.14
UNDER GP-M  0.69 ± 0.20  0.23 ± 0.14
SMOTE GP-M  0.66 ± 0.24  0.22 ± 0.16
ORIG RF     0.69 ± 0.21  0.21 ± 0.14
ORIG RF-W   0.70 ± 0.22  0.22 ± 0.13
ORIG BRF    0.71 ± 0.18  0.22 ± 0.15
ORIG BRF-W  0.57 ± 0.32  0.20 ± 0.15
UNDER RF    0.65 ± 0.22  0.20 ± 0.14
SMOTE RF    0.62 ± 0.26  0.22 ± 0.15
```


## 4-3 average_precision_over_base, balanced-accuracy CV threshold: mean ± SD over the 6 datasets (MFP)

```
                 Holdout     External
Model                                
ORIG GP-M   11.98 ± 2.40  2.46 ± 0.72
UNDER GP-M  11.18 ± 2.74  2.37 ± 0.59
SMOTE GP-M  10.30 ± 1.82  2.10 ± 0.48
ORIG RF     10.90 ± 2.01  2.11 ± 0.36
ORIG RF-W   11.01 ± 1.73  2.29 ± 0.62
ORIG BRF    11.43 ± 2.01  2.24 ± 0.62
ORIG BRF-W   8.24 ± 2.66  1.98 ± 0.41
UNDER RF    10.32 ± 2.57  2.00 ± 0.58
SMOTE RF     9.56 ± 2.37  2.16 ± 0.28
```


## 4-3 enrichment_over_base, balanced-accuracy CV threshold: mean ± SD over the 6 datasets (MFP)

```
                Holdout     External
Model                               
ORIG GP-M   6.54 ± 2.61  1.86 ± 0.28
UNDER GP-M  5.62 ± 1.92  1.71 ± 0.34
SMOTE GP-M  5.86 ± 1.23  1.56 ± 0.18
ORIG RF     6.71 ± 2.35  1.89 ± 0.18
ORIG RF-W   7.18 ± 1.89  1.74 ± 0.14
ORIG BRF    5.16 ± 1.66  1.52 ± 0.30
ORIG BRF-W  4.59 ± 1.87  1.57 ± 0.23
UNDER RF    5.55 ± 1.79  1.68 ± 0.66
SMOTE RF    6.21 ± 1.76  1.74 ± 0.25
```


## 4-3 recall, MCC CV threshold: mean ± SD over the 6 datasets (MFP)

```
                Holdout     External
Model                               
ORIG RF     0.67 ± 0.24  0.25 ± 0.21
ORIG RF-W   0.67 ± 0.26  0.39 ± 0.38
ORIG BRF    0.66 ± 0.22  0.31 ± 0.27
ORIG BRF-W  0.46 ± 0.39  0.21 ± 0.24
UNDER RF    0.51 ± 0.30  0.19 ± 0.16
SMOTE RF    0.55 ± 0.30  0.42 ± 0.29
ORIG GP-M   0.66 ± 0.21  0.31 ± 0.25
UNDER GP-M  0.65 ± 0.20  0.27 ± 0.20
SMOTE GP-M  0.61 ± 0.28  0.42 ± 0.28
```


## 4-3 specificity, MCC CV threshold: mean ± SD over the 6 datasets (MFP)

```
                Holdout     External
Model                               
ORIG RF     0.98 ± 0.01  0.86 ± 0.12
ORIG RF-W   0.98 ± 0.01  0.82 ± 0.13
ORIG BRF    0.98 ± 0.01  0.84 ± 0.12
ORIG BRF-W  0.99 ± 0.01  0.89 ± 0.12
UNDER RF    0.99 ± 0.01  0.89 ± 0.11
SMOTE RF    0.98 ± 0.01  0.81 ± 0.14
ORIG GP-M   0.98 ± 0.01  0.84 ± 0.11
UNDER GP-M  0.98 ± 0.02  0.86 ± 0.13
SMOTE GP-M  0.97 ± 0.02  0.78 ± 0.12
```


## 4-3 precision, MCC CV threshold: mean ± SD over the 6 datasets (MFP)

```
                Holdout     External
Model                               
ORIG RF     0.72 ± 0.19  0.17 ± 0.19
ORIG RF-W   0.72 ± 0.20  0.18 ± 0.17
ORIG BRF    0.71 ± 0.20  0.15 ± 0.19
ORIG BRF-W  0.50 ± 0.42  0.15 ± 0.16
UNDER RF    0.76 ± 0.20  0.17 ± 0.17
SMOTE RF    0.59 ± 0.30  0.20 ± 0.15
ORIG GP-M   0.71 ± 0.19  0.19 ± 0.17
UNDER GP-M  0.63 ± 0.24  0.18 ± 0.19
SMOTE GP-M  0.58 ± 0.23  0.17 ± 0.17
```


## 4-3 MCC, MCC CV threshold: mean ± SD over the 6 datasets (MFP)

```
                Holdout     External
Model                               
ORIG RF     0.67 ± 0.19  0.09 ± 0.13
ORIG RF-W   0.66 ± 0.20  0.15 ± 0.18
ORIG BRF    0.66 ± 0.18  0.11 ± 0.15
ORIG BRF-W  0.46 ± 0.40  0.08 ± 0.12
UNDER RF    0.58 ± 0.23  0.08 ± 0.09
SMOTE RF    0.54 ± 0.30  0.17 ± 0.13
ORIG GP-M   0.66 ± 0.19  0.13 ± 0.15
UNDER GP-M  0.62 ± 0.22  0.10 ± 0.11
SMOTE GP-M  0.56 ± 0.25  0.14 ± 0.16
```


## 4-3 balanced_accuracy, MCC CV threshold: mean ± SD over the 6 datasets (MFP)

```
                Holdout     External
Model                               
ORIG RF     0.83 ± 0.12  0.55 ± 0.06
ORIG RF-W   0.83 ± 0.13  0.61 ± 0.13
ORIG BRF    0.82 ± 0.11  0.57 ± 0.08
ORIG BRF-W  0.72 ± 0.19  0.55 ± 0.07
UNDER RF    0.75 ± 0.15  0.54 ± 0.04
SMOTE RF    0.77 ± 0.15  0.61 ± 0.08
ORIG GP-M   0.82 ± 0.10  0.57 ± 0.08
UNDER GP-M  0.81 ± 0.11  0.56 ± 0.05
SMOTE GP-M  0.79 ± 0.14  0.60 ± 0.09
```


## 4-3 ROC_AUC, MCC CV threshold: mean ± SD over the 6 datasets (MFP)

```
                Holdout     External
Model                               
ORIG RF     0.90 ± 0.06  0.74 ± 0.04
ORIG RF-W   0.91 ± 0.05  0.76 ± 0.04
ORIG BRF    0.93 ± 0.04  0.75 ± 0.10
ORIG BRF-W  0.90 ± 0.07  0.71 ± 0.05
UNDER RF    0.92 ± 0.06  0.71 ± 0.09
SMOTE RF    0.90 ± 0.05  0.76 ± 0.03
ORIG GP-M   0.93 ± 0.04  0.77 ± 0.07
UNDER GP-M  0.93 ± 0.05  0.75 ± 0.06
SMOTE GP-M  0.93 ± 0.04  0.72 ± 0.06
```


## 4-3 average_precision, MCC CV threshold: mean ± SD over the 6 datasets (MFP)

```
                Holdout     External
Model                               
ORIG RF     0.69 ± 0.21  0.21 ± 0.14
ORIG RF-W   0.70 ± 0.22  0.22 ± 0.13
ORIG BRF    0.71 ± 0.18  0.22 ± 0.15
ORIG BRF-W  0.57 ± 0.32  0.20 ± 0.15
UNDER RF    0.65 ± 0.22  0.20 ± 0.14
SMOTE RF    0.62 ± 0.26  0.22 ± 0.15
ORIG GP-M   0.74 ± 0.17  0.24 ± 0.14
UNDER GP-M  0.69 ± 0.20  0.23 ± 0.14
SMOTE GP-M  0.66 ± 0.24  0.22 ± 0.16
```


## 4-3 average_precision_over_base, MCC CV threshold: mean ± SD over the 6 datasets (MFP)

```
                 Holdout     External
Model                                
ORIG RF     10.90 ± 2.01  2.11 ± 0.36
ORIG RF-W   11.01 ± 1.73  2.29 ± 0.62
ORIG BRF    11.43 ± 2.01  2.24 ± 0.62
ORIG BRF-W   8.24 ± 2.66  1.98 ± 0.41
UNDER RF    10.32 ± 2.57  2.00 ± 0.58
SMOTE RF     9.56 ± 2.37  2.16 ± 0.28
ORIG GP-M   11.98 ± 2.40  2.46 ± 0.72
UNDER GP-M  11.18 ± 2.74  2.37 ± 0.59
SMOTE GP-M  10.30 ± 1.82  2.10 ± 0.48
```


## 4-3 enrichment_over_base, MCC CV threshold: mean ± SD over the 6 datasets (MFP)

```
                 Holdout     External
Model                                
ORIG RF     11.54 ± 1.62  1.46 ± 0.54
ORIG RF-W   11.43 ± 1.70  1.63 ± 0.75
ORIG BRF    11.32 ± 1.91  1.24 ± 0.79
ORIG BRF-W   9.72 ± 1.78  1.37 ± 0.75
UNDER RF    13.17 ± 6.57  1.59 ± 1.04
SMOTE RF     8.81 ± 2.35  1.87 ± 0.45
ORIG GP-M   11.39 ± 1.94  1.88 ± 1.24
UNDER GP-M  10.09 ± 3.22  1.73 ± 1.30
SMOTE GP-M   8.98 ± 1.84  1.53 ± 0.55
```


## Threshold criterion compared, holdout: mean over the 6 NEKs (MFP)

```
              0.5                                                                                 CV balanced accuracy                                                                                 CV MCC                                                                                
           recall specificity precision balanced_accuracy   MCC frac_predicted_positive threshold               recall specificity precision balanced_accuracy   MCC frac_predicted_positive threshold recall specificity precision balanced_accuracy   MCC frac_predicted_positive threshold
model                                                                                                                                                                                                                                                                                        
ORIG RF      0.46        1.00      0.88              0.73  0.60                    0.04       0.5                 0.82        0.91      0.46              0.87  0.56                    0.14      0.11   0.67        0.98      0.72              0.83  0.67                    0.06      0.31
ORIG RF-W    0.50        1.00      0.88              0.75  0.63                    0.04       0.5                 0.85        0.93      0.48              0.89  0.59                    0.13      0.12   0.67        0.98      0.72              0.83  0.66                    0.06      0.36
ORIG BRF     0.82        0.91      0.43              0.87  0.54                    0.14       0.5                 0.86        0.87      0.35              0.87  0.49                    0.18      0.42   0.66        0.98      0.71              0.82  0.66                    0.06      0.71
ORIG BRF-W   0.90        0.76      0.28              0.83  0.40                    0.28       0.5                 0.79        0.85      0.32              0.82  0.44                    0.19      0.57   0.46        0.99      0.50              0.72  0.46                    0.05      0.79
UNDER RF     0.88        0.85      0.34              0.86  0.48                    0.20       0.5                 0.82        0.89      0.37              0.85  0.49                    0.16      0.55   0.51        0.99      0.76              0.75  0.58                    0.05      0.80
SMOTE RF     0.57        0.98      0.65              0.78  0.58                    0.06       0.5                 0.85        0.90      0.41              0.88  0.54                    0.15      0.25   0.55        0.98      0.59              0.77  0.54                    0.06      0.51
ORIG GP-M    0.01        1.00      0.17              0.51  0.04                    0.00       0.5                 0.84        0.91      0.45              0.87  0.56                    0.14      0.02   0.66        0.98      0.71              0.82  0.66                    0.06      0.04
UNDER GP-M   0.87        0.86      0.37              0.87  0.50                    0.19       0.5                 0.84        0.89      0.38              0.86  0.51                    0.16      0.52   0.65        0.98      0.63              0.81  0.62                    0.07      0.71
SMOTE GP-M   0.43        1.00      0.80              0.72  0.54                    0.04       0.5                 0.83        0.90      0.38              0.86  0.51                    0.15      0.07   0.61        0.97      0.58              0.79  0.56                    0.07      0.22
```


## Threshold criterion compared, external: mean over the 6 NEKs (MFP)

```
              0.5                                                                                 CV balanced accuracy                                                                                 CV MCC                                                                                
           recall specificity precision balanced_accuracy   MCC frac_predicted_positive threshold               recall specificity precision balanced_accuracy   MCC frac_predicted_positive threshold recall specificity precision balanced_accuracy   MCC frac_predicted_positive threshold
model                                                                                                                                                                                                                                                                                        
ORIG RF      0.09        0.95      0.14              0.52  0.05                    0.06       0.5                 0.85        0.59      0.19              0.72  0.26                    0.45      0.11   0.25        0.86      0.17              0.55  0.09                    0.16      0.31
ORIG RF-W    0.16        0.92      0.19              0.54  0.09                    0.09       0.5                 0.89        0.53      0.18              0.71  0.25                    0.51      0.12   0.39        0.82      0.18              0.61  0.15                    0.21      0.36
ORIG BRF     0.79        0.61      0.19              0.70  0.25                    0.43       0.5                 0.90        0.46      0.16              0.68  0.22                    0.58      0.42   0.31        0.84      0.15              0.57  0.11                    0.19      0.71
ORIG BRF-W   0.86        0.41      0.15              0.64  0.18                    0.62       0.5                 0.76        0.54      0.16              0.65  0.18                    0.50      0.57   0.21        0.89      0.15              0.55  0.08                    0.13      0.79
UNDER RF     0.88        0.47      0.18              0.68  0.23                    0.57       0.5                 0.83        0.54      0.18              0.68  0.24                    0.50      0.55   0.19        0.89      0.17              0.54  0.08                    0.12      0.80
SMOTE RF     0.38        0.81      0.18              0.59  0.14                    0.22       0.5                 0.92        0.50      0.18              0.71  0.25                    0.54      0.25   0.42        0.81      0.20              0.61  0.17                    0.22      0.51
ORIG GP-M    0.00        1.00      0.00              0.50  0.00                    0.00       0.5                 0.93        0.54      0.19              0.74  0.28                    0.51      0.02   0.31        0.84      0.19              0.57  0.13                    0.18      0.04
UNDER GP-M   0.91        0.48      0.17              0.69  0.24                    0.57       0.5                 0.87        0.52      0.18              0.70  0.24                    0.53      0.52   0.27        0.86      0.18              0.56  0.10                    0.16      0.71
SMOTE GP-M   0.11        0.94      0.16              0.53  0.06                    0.07       0.5                 0.86        0.49      0.16              0.68  0.21                    0.55      0.07   0.42        0.78      0.17              0.60  0.14                    0.25      0.22
```


## Thresholding as balancing (balanced accuracy threshold on the original data), mean over the 6 NEKs (MFP)

```
                             recall  specificity  precision  balanced_accuracy   MCC  ROC_AUC
set      model                                                                               
external ORIG BRF              0.79         0.61       0.19               0.70  0.25     0.75
         ORIG BRF-W            0.86         0.41       0.15               0.64  0.18     0.71
         ORIG GP-M             0.00         1.00       0.00               0.50  0.00     0.77
         ORIG GP-M (CV thr)    0.93         0.54       0.19               0.74  0.28     0.77
         ORIG RF               0.09         0.95       0.14               0.52  0.05     0.74
         ORIG RF (CV thr)      0.85         0.59       0.19               0.72  0.26     0.74
         ORIG RF-W             0.16         0.92       0.19               0.54  0.09     0.76
         SMOTE GP-M            0.11         0.94       0.16               0.53  0.06     0.72
         SMOTE RF              0.38         0.81       0.18               0.59  0.14     0.76
         UNDER GP-M            0.91         0.48       0.17               0.69  0.24     0.75
         UNDER RF              0.88         0.47       0.18               0.68  0.23     0.71
holdout  ORIG BRF              0.82         0.91       0.43               0.87  0.54     0.93
         ORIG BRF-W            0.90         0.76       0.28               0.83  0.40     0.90
         ORIG GP-M             0.01         1.00       0.17               0.51  0.04     0.93
         ORIG GP-M (CV thr)    0.84         0.91       0.45               0.87  0.56     0.93
         ORIG RF               0.46         1.00       0.88               0.73  0.60     0.90
         ORIG RF (CV thr)      0.82         0.91       0.46               0.87  0.56     0.90
         ORIG RF-W             0.50         1.00       0.88               0.75  0.63     0.91
         SMOTE GP-M            0.43         1.00       0.80               0.72  0.54     0.93
         SMOTE RF              0.57         0.98       0.65               0.78  0.58     0.90
         UNDER GP-M            0.87         0.86       0.37               0.87  0.50     0.93
         UNDER RF              0.88         0.85       0.34               0.86  0.48     0.92
```


## Thresholding as balancing (MCC threshold on the original data), mean over the 6 NEKs (MFP)

```
                              recall  specificity  precision  balanced_accuracy   MCC  ROC_AUC
set      model                                                                                
external ORIG BRF               0.79         0.61       0.19               0.70  0.25     0.75
         ORIG BRF-W             0.86         0.41       0.15               0.64  0.18     0.71
         ORIG GP-M              0.00         1.00       0.00               0.50  0.00     0.77
         ORIG GP-M (MCC thr)    0.31         0.84       0.19               0.57  0.13     0.77
         ORIG RF                0.09         0.95       0.14               0.52  0.05     0.74
         ORIG RF (MCC thr)      0.25         0.86       0.17               0.55  0.09     0.74
         ORIG RF-W              0.16         0.92       0.19               0.54  0.09     0.76
         SMOTE GP-M             0.11         0.94       0.16               0.53  0.06     0.72
         SMOTE RF               0.38         0.81       0.18               0.59  0.14     0.76
         UNDER GP-M             0.91         0.48       0.17               0.69  0.24     0.75
         UNDER RF               0.88         0.47       0.18               0.68  0.23     0.71
holdout  ORIG BRF               0.82         0.91       0.43               0.87  0.54     0.93
         ORIG BRF-W             0.90         0.76       0.28               0.83  0.40     0.90
         ORIG GP-M              0.01         1.00       0.17               0.51  0.04     0.93
         ORIG GP-M (MCC thr)    0.66         0.98       0.71               0.82  0.66     0.93
         ORIG RF                0.46         1.00       0.88               0.73  0.60     0.90
         ORIG RF (MCC thr)      0.67         0.98       0.72               0.83  0.67     0.90
         ORIG RF-W              0.50         1.00       0.88               0.75  0.63     0.91
         SMOTE GP-M             0.43         1.00       0.80               0.72  0.54     0.93
         SMOTE RF               0.57         0.98       0.65               0.78  0.58     0.90
         UNDER GP-M             0.87         0.86       0.37               0.87  0.50     0.93
         UNDER RF               0.88         0.85       0.34               0.86  0.48     0.92
```


## 4-2 k-fold, 0.5 threshold: mean and SD per metric

GP rows are GP-M MFP only in the k-fold runs.

```
                            MCC        balanced_accuracy        average_precision        average_precision_over_base        enrichment_over_base        precision        recall       
                           mean    std              mean    std              mean    std                        mean    std                 mean    std      mean    std   mean    std
feat_type strategy_model                                                                                                                                                              
MFP       ORIG BRF        0.438  0.199             0.783  0.104             0.550  0.214                       8.497  2.752                5.480  1.837     0.370  0.192  0.651  0.196
          ORIG BRF-W      0.318  0.212             0.754  0.115             0.489  0.246                       7.240  2.643                3.060  1.480     0.232  0.188  0.760  0.155
          ORIG GP-M       0.007  0.037             0.501  0.004             0.546  0.218                       8.426  2.826               14.641  0.196     0.033  0.180  0.002  0.008
          ORIG RF         0.448  0.257             0.671  0.127             0.518  0.233                       7.859  2.782               11.143  5.428     0.674  0.305  0.350  0.258
          ORIG RF-W       0.475  0.244             0.682  0.126             0.540  0.223                       8.261  2.682               11.634  5.553     0.706  0.280  0.373  0.255
          SMOTE GP-M      0.413  0.264             0.656  0.131             0.520  0.232                       7.879  2.780               11.000  5.884     0.645  0.328  0.321  0.267
          SMOTE RF        0.472  0.227             0.720  0.128             0.503  0.232                       7.579  2.671                8.811  3.880     0.554  0.215  0.464  0.261
          UNDER GP-M      0.388  0.204             0.788  0.102             0.529  0.221                       8.109  2.740                4.099  1.573     0.293  0.193  0.731  0.165
          UNDER RF        0.375  0.205             0.785  0.106             0.522  0.221                       7.998  2.766                3.883  1.639     0.278  0.185  0.744  0.161
MOE       ORIG BRF        0.313  0.224             0.707  0.123             0.406  0.255                       5.869  2.814                3.811  1.787     0.279  0.208  0.526  0.223
          ORIG BRF-W      0.279  0.233             0.688  0.127             0.357  0.257                       5.068  2.921                3.308  1.859     0.251  0.217  0.522  0.213
          ORIG RF         0.270  0.262             0.582  0.095             0.387  0.268                       5.419  2.801               12.367  5.851     0.524  0.468  0.166  0.193
          ORIG RF-W       0.288  0.260             0.590  0.101             0.424  0.262                       6.123  2.920               12.826  5.848     0.548  0.451  0.184  0.205
          SMOTE RF        0.371  0.259             0.646  0.123             0.433  0.259                       6.296  2.926                8.842  5.524     0.544  0.315  0.305  0.250
          UNDER RF        0.234  0.167             0.701  0.109             0.374  0.249                       5.318  2.654                2.359  1.065     0.170  0.124  0.711  0.150
```


## 4-2 k-fold AP over base rate per NEK, MFP

```
                NEK2 binding  NEK2 inhibition  NEK3 binding  NEK5 binding  NEK9 binding  NEK9 inhibition
strategy_model                                                                                          
ORIG BRF               10.38            10.61          5.99          7.98          8.61             7.41
ORIG BRF-W              7.26            10.16          4.30          7.42          6.77             7.51
ORIG GP-M              10.40            10.69          5.72          7.87          8.48             7.40
ORIG RF                 9.01            10.58          4.82          7.61          7.74             7.39
ORIG RF-W               9.51            10.70          5.52          7.94          8.41             7.48
SMOTE GP-M              9.67            10.49          5.50          7.73          6.45             7.43
SMOTE RF                8.49            10.63          4.91          7.69          6.67             7.08
UNDER GP-M             10.01            10.34          5.58          7.44          7.82             7.47
UNDER RF                9.78            10.34          5.14          7.50          7.87             7.35
```


## 4-5 error-detection AUROC, mean over NEKs (errors at the 0.5 threshold)

```
                     error_rate  ED_AUROC_pred_prob_std_class1  ED_AUROC_pred_entropy  ED_AUROC_ADdist
split    model                                                                                        
external ORIG BRF         0.360                          0.562                  0.563            0.436
         ORIG BRF-W       0.543                          0.453                  0.455            0.497
         ORIG GP-M        0.105                          0.770                  0.769            0.541
         ORIG RF          0.134                          0.791                  0.792            0.445
         ORIG RF-W        0.148                          0.804                  0.804            0.434
         SMOTE GP-M       0.136                          0.783                  0.785            0.332
         SMOTE RF         0.219                          0.762                  0.763            0.287
         UNDER GP-M       0.479                          0.490                  0.511            0.336
         UNDER RF         0.482                          0.474                  0.475            0.318
holdout  ORIG BRF         0.092                          0.841                  0.839            0.490
         ORIG BRF-W       0.230                          0.704                  0.704            0.534
         ORIG GP-M        0.064                          0.931                  0.932            0.459
         ORIG RF          0.031                          0.741                  0.742            0.604
         ORIG RF-W        0.030                          0.811                  0.812            0.550
         SMOTE GP-M       0.032                          0.834                  0.830            0.516
         SMOTE RF         0.041                          0.813                  0.816            0.421
         UNDER GP-M       0.135                          0.692                  0.724            0.451
         UNDER RF         0.150                          0.714                  0.714            0.457
```


## 4-2 k-fold, balanced-accuracy CV threshold: mean and SD per metric

GP rows are GP-M MFP only in the k-fold runs.

```
                            MCC        balanced_accuracy        average_precision        average_precision_over_base        enrichment_over_base        precision        recall       
                           mean    std              mean    std              mean    std                        mean    std                 mean    std      mean    std   mean    std
feat_type strategy_model                                                                                                                                                              
MFP       ORIG BRF        0.404  0.196             0.792  0.102             0.550  0.214                       8.497  2.752                4.455  1.727     0.310  0.180  0.717  0.178
          ORIG BRF-W      0.374  0.213             0.766  0.116             0.489  0.246                       7.240  2.643                4.141  1.690     0.296  0.188  0.680  0.200
          ORIG GP-M       0.432  0.213             0.791  0.104             0.546  0.218                       8.426  2.826                5.114  2.230     0.356  0.213  0.690  0.182
          ORIG RF         0.426  0.215             0.774  0.107             0.518  0.233                       7.859  2.782                5.335  2.216     0.368  0.212  0.646  0.187
          ORIG RF-W       0.439  0.200             0.785  0.104             0.540  0.223                       8.261  2.682                5.439  1.917     0.369  0.192  0.664  0.187
          SMOTE GP-M      0.422  0.176             0.790  0.098             0.520  0.232                       7.879  2.780                4.985  1.501     0.335  0.156  0.683  0.186
          SMOTE RF        0.404  0.198             0.780  0.105             0.503  0.232                       7.579  2.671                4.645  1.578     0.323  0.183  0.679  0.186
          UNDER GP-M      0.407  0.199             0.789  0.103             0.529  0.221                       8.109  2.740                4.546  1.646     0.317  0.185  0.704  0.184
          UNDER RF        0.403  0.193             0.789  0.104             0.522  0.221                       7.998  2.766                4.523  1.602     0.311  0.173  0.701  0.194
MOE       ORIG BRF        0.296  0.212             0.720  0.117             0.406  0.255                       5.869  2.814                3.222  1.678     0.241  0.189  0.640  0.183
          ORIG BRF-W      0.264  0.211             0.701  0.126             0.357  0.257                       5.068  2.921                2.841  1.431     0.213  0.178  0.616  0.217
          ORIG RF         0.282  0.207             0.712  0.120             0.387  0.268                       5.419  2.801                3.077  1.539     0.227  0.172  0.629  0.195
          ORIG RF-W       0.304  0.217             0.723  0.126             0.424  0.262                       6.123  2.920                3.326  1.692     0.245  0.179  0.634  0.200
          SMOTE RF        0.322  0.220             0.733  0.125             0.433  0.259                       6.296  2.926                3.554  1.721     0.259  0.186  0.636  0.203
          UNDER RF        0.263  0.182             0.705  0.113             0.374  0.249                       5.318  2.654                2.896  1.422     0.207  0.144  0.629  0.192
```


## 4-2 k-fold AP over base rate per NEK, MFP

```
                NEK2 binding  NEK2 inhibition  NEK3 binding  NEK5 binding  NEK9 binding  NEK9 inhibition
strategy_model                                                                                          
ORIG BRF               10.38            10.61          5.99          7.98          8.61             7.41
ORIG BRF-W              7.26            10.16          4.30          7.42          6.77             7.51
ORIG GP-M              10.40            10.69          5.72          7.87          8.48             7.40
ORIG RF                 9.01            10.58          4.82          7.61          7.74             7.39
ORIG RF-W               9.51            10.70          5.52          7.94          8.41             7.48
SMOTE GP-M              9.67            10.49          5.50          7.73          6.45             7.43
SMOTE RF                8.49            10.63          4.91          7.69          6.67             7.08
UNDER GP-M             10.01            10.34          5.58          7.44          7.82             7.47
UNDER RF                9.78            10.34          5.14          7.50          7.87             7.35
```


## 4-5 error-detection AUROC, mean over NEKs (errors at the balanced-accuracy CV threshold)

```
                     error_rate  ED_AUROC_pred_prob_std_class1  ED_AUROC_pred_entropy  ED_AUROC_ADdist
split    model                                                                                        
external ORIG BRF         0.495                          0.707                  0.707            0.469
         ORIG BRF-W       0.439                          0.349                  0.350            0.486
         ORIG GP-M        0.418                          0.901                  0.904            0.486
         ORIG RF          0.385                          0.908                  0.908            0.494
         ORIG RF-W        0.429                          0.902                  0.902            0.510
         SMOTE GP-M       0.467                          0.898                  0.898            0.323
         SMOTE RF         0.453                          0.888                  0.888            0.360
         UNDER GP-M       0.444                          0.438                  0.450            0.321
         UNDER RF         0.426                          0.398                  0.398            0.309
holdout  ORIG BRF         0.130                          0.915                  0.915            0.482
         ORIG BRF-W       0.150                          0.567                  0.567            0.501
         ORIG GP-M        0.097                          0.906                  0.903            0.577
         ORIG RF          0.094                          0.872                  0.873            0.585
         ORIG RF-W        0.079                          0.873                  0.873            0.546
         SMOTE GP-M       0.100                          0.940                  0.939            0.382
         SMOTE RF         0.102                          0.901                  0.902            0.430
         UNDER GP-M       0.117                          0.651                  0.678            0.421
         UNDER RF         0.117                          0.625                  0.625            0.404
```



# Added: MCC-selected thresholds, k-fold scatter and 95% CIs


## 4-2 k-fold, MCC CV threshold: mean and SD per metric

Fold-level rows at the MCC-optimal threshold (median over iterations of the threshold chosen on the pooled out-of-fold predictions); plots/kfold_results_at_criterion.py.

```
                            MCC        balanced_accuracy        average_precision        average_precision_over_base        enrichment_over_base        precision        recall       
                           mean    std              mean    std              mean    std                        mean    std                 mean    std      mean    std   mean    std
feat_type strategy_model                                                                                                                                                              
MFP       ORIG BRF        0.521  0.207             0.730  0.110             0.550  0.214                       8.497  2.752               10.232  3.744     0.645  0.222  0.477  0.222
          ORIG BRF-W      0.460  0.242             0.694  0.125             0.489  0.246                       7.240  2.643               10.032  5.647     0.615  0.271  0.404  0.252
          ORIG GP-M       0.535  0.196             0.741  0.112             0.546  0.218                       8.426  2.826               10.355  3.511     0.648  0.198  0.502  0.227
          ORIG RF         0.508  0.223             0.735  0.120             0.518  0.233                       7.859  2.782                9.442  3.443     0.603  0.222  0.490  0.240
          ORIG RF-W       0.528  0.203             0.737  0.115             0.540  0.223                       8.261  2.682               10.248  3.452     0.646  0.203  0.493  0.232
          SMOTE GP-M      0.495  0.214             0.734  0.118             0.520  0.232                       7.879  2.780                9.159  4.044     0.584  0.236  0.496  0.240
          SMOTE RF        0.483  0.212             0.724  0.115             0.503  0.232                       7.579  2.671                9.184  4.284     0.575  0.227  0.472  0.231
          UNDER GP-M      0.497  0.215             0.725  0.112             0.529  0.221                       8.109  2.740                9.566  3.868     0.604  0.241  0.472  0.224
          UNDER RF        0.487  0.212             0.712  0.114             0.522  0.221                       7.998  2.766               10.044  4.638     0.619  0.235  0.443  0.232
MOE       ORIG BRF        0.369  0.262             0.653  0.129             0.406  0.255                       5.869  2.814                9.093  6.545     0.530  0.342  0.329  0.261
          ORIG BRF-W      0.324  0.249             0.654  0.120             0.357  0.257                       5.068  2.921                6.845  6.442     0.426  0.324  0.388  0.224
          ORIG RF         0.342  0.262             0.640  0.128             0.387  0.268                       5.419  2.801                8.892  6.279     0.521  0.369  0.318  0.263
          ORIG RF-W       0.379  0.266             0.660  0.135             0.424  0.262                       6.123  2.920                8.879  6.342     0.524  0.323  0.342  0.275
          SMOTE RF        0.384  0.267             0.657  0.139             0.433  0.259                       6.296  2.926                9.952  5.937     0.552  0.329  0.329  0.289
          UNDER RF        0.322  0.237             0.649  0.113             0.374  0.249                       5.318  2.654                6.298  4.376     0.442  0.327  0.356  0.239
```


## 4-2 k-fold AP over base rate per NEK, MFP

```
                NEK2 binding  NEK2 inhibition  NEK3 binding  NEK5 binding  NEK9 binding  NEK9 inhibition
strategy_model                                                                                          
ORIG BRF               10.38            10.61          5.99          7.98          8.61             7.41
ORIG BRF-W              7.26            10.16          4.30          7.42          6.77             7.51
ORIG GP-M              10.40            10.69          5.72          7.87          8.48             7.40
ORIG RF                 9.01            10.58          4.82          7.61          7.74             7.39
ORIG RF-W               9.51            10.70          5.52          7.94          8.41             7.48
SMOTE GP-M              9.67            10.49          5.50          7.73          6.45             7.43
SMOTE RF                8.49            10.63          4.91          7.69          6.67             7.08
UNDER GP-M             10.01            10.34          5.58          7.44          7.82             7.47
UNDER RF                9.78            10.34          5.14          7.50          7.87             7.35
```


## MCC with 95% CI by threshold, holdout (mean over NEKs)

Paired bootstrap over compounds (1000 draws), per NEK on shared resamples, averaged over the 6 NEKs; thresholds held fixed (selected on k-fold OOF, applied unchanged), so the CIs describe test-set sampling noise only. plots/threshold_ci_analysis.py.

```
threshold                       0.5  balanced accuracy                MCC
config                                                                   
MFP BRF-ORIG      0.54 [0.47, 0.60]  0.49 [0.42, 0.54]  0.66 [0.56, 0.73]
MFP BRF_W-ORIG    0.40 [0.35, 0.45]  0.44 [0.37, 0.49]  0.46 [0.40, 0.52]
MFP GP_M-ORIG     0.04 [0.00, 0.07]  0.56 [0.49, 0.61]  0.66 [0.57, 0.74]
MFP GP_M-SMOTE    0.54 [0.44, 0.60]  0.51 [0.44, 0.58]  0.56 [0.47, 0.64]
MFP GP_M-UNDER    0.50 [0.43, 0.55]  0.51 [0.43, 0.56]  0.62 [0.53, 0.69]
MFP GP_RBF-ORIG   0.16 [0.07, 0.22]  0.55 [0.48, 0.60]  0.68 [0.58, 0.75]
MFP GP_RBF-SMOTE  0.57 [0.46, 0.66]  0.53 [0.46, 0.59]  0.55 [0.47, 0.63]
MFP GP_RBF-UNDER  0.48 [0.41, 0.53]  0.51 [0.44, 0.57]  0.59 [0.50, 0.67]
MFP RF-ORIG       0.60 [0.48, 0.68]  0.56 [0.49, 0.61]  0.67 [0.58, 0.74]
MFP RF-SMOTE      0.58 [0.49, 0.67]  0.54 [0.47, 0.60]  0.54 [0.46, 0.62]
MFP RF-UNDER      0.48 [0.41, 0.53]  0.49 [0.42, 0.55]  0.58 [0.46, 0.66]
MFP RF_W-ORIG     0.63 [0.52, 0.71]  0.59 [0.52, 0.65]  0.66 [0.57, 0.74]
MOE BRF-ORIG      0.46 [0.39, 0.52]  0.42 [0.36, 0.47]  0.45 [0.36, 0.52]
MOE BRF_W-ORIG    0.36 [0.30, 0.42]  0.36 [0.31, 0.41]  0.39 [0.30, 0.47]
MOE GP_M-ORIG     0.00 [0.00, 0.00]  0.42 [0.35, 0.47]  0.56 [0.46, 0.65]
MOE GP_M-SMOTE    0.48 [0.37, 0.58]  0.44 [0.37, 0.49]  0.49 [0.41, 0.56]
MOE GP_M-UNDER    0.34 [0.27, 0.39]  0.36 [0.29, 0.42]  0.42 [0.31, 0.49]
MOE GP_RBF-ORIG   0.09 [0.00, 0.14]  0.41 [0.34, 0.46]  0.55 [0.45, 0.64]
MOE GP_RBF-SMOTE  0.54 [0.43, 0.63]  0.45 [0.38, 0.50]  0.52 [0.41, 0.61]
MOE RF-ORIG       0.33 [0.27, 0.38]  0.37 [0.30, 0.43]  0.45 [0.39, 0.51]
MOE RF-SMOTE      0.48 [0.37, 0.57]  0.45 [0.39, 0.51]  0.47 [0.38, 0.55]
MOE RF-UNDER      0.32 [0.26, 0.36]  0.36 [0.30, 0.42]  0.37 [0.28, 0.44]
MOE RF_W-ORIG     0.32 [0.25, 0.38]  0.42 [0.35, 0.47]  0.50 [0.39, 0.58]
```


## recall with 95% CI by threshold, holdout (mean over NEKs)

```
threshold                       0.5  balanced accuracy                MCC
config                                                                   
MFP BRF-ORIG      0.82 [0.73, 0.90]  0.86 [0.78, 0.94]  0.66 [0.57, 0.75]
MFP BRF_W-ORIG    0.90 [0.82, 0.96]  0.79 [0.70, 0.88]  0.46 [0.39, 0.52]
MFP GP_M-ORIG     0.01 [0.00, 0.03]  0.84 [0.76, 0.92]  0.66 [0.56, 0.76]
MFP GP_M-SMOTE    0.43 [0.36, 0.51]  0.83 [0.73, 0.91]  0.61 [0.52, 0.70]
MFP GP_M-UNDER    0.87 [0.79, 0.95]  0.84 [0.76, 0.91]  0.65 [0.55, 0.74]
MFP GP_RBF-ORIG   0.08 [0.03, 0.15]  0.86 [0.78, 0.93]  0.68 [0.59, 0.77]
MFP GP_RBF-SMOTE  0.47 [0.39, 0.56]  0.87 [0.79, 0.94]  0.57 [0.48, 0.66]
MFP GP_RBF-UNDER  0.88 [0.80, 0.95]  0.86 [0.78, 0.94]  0.67 [0.58, 0.75]
MFP RF-ORIG       0.46 [0.38, 0.55]  0.82 [0.73, 0.90]  0.67 [0.58, 0.77]
MFP RF-SMOTE      0.57 [0.48, 0.68]  0.85 [0.77, 0.92]  0.55 [0.46, 0.64]
MFP RF-UNDER      0.88 [0.80, 0.95]  0.82 [0.73, 0.90]  0.51 [0.41, 0.60]
MFP RF_W-ORIG     0.50 [0.40, 0.59]  0.85 [0.76, 0.93]  0.67 [0.58, 0.76]
MOE BRF-ORIG      0.72 [0.62, 0.82]  0.82 [0.72, 0.89]  0.43 [0.35, 0.50]
MOE BRF_W-ORIG    0.67 [0.58, 0.76]  0.77 [0.68, 0.86]  0.46 [0.37, 0.55]
MOE GP_M-ORIG     0.00 [0.00, 0.00]  0.80 [0.69, 0.89]  0.53 [0.43, 0.63]
MOE GP_M-SMOTE    0.41 [0.31, 0.51]  0.79 [0.70, 0.87]  0.49 [0.41, 0.58]
MOE GP_M-UNDER    0.83 [0.74, 0.91]  0.80 [0.71, 0.88]  0.39 [0.31, 0.47]
MOE GP_RBF-ORIG   0.03 [0.00, 0.08]  0.78 [0.68, 0.87]  0.52 [0.42, 0.62]
MOE GP_RBF-SMOTE  0.47 [0.37, 0.57]  0.79 [0.70, 0.87]  0.48 [0.40, 0.57]
MOE RF-ORIG       0.24 [0.15, 0.31]  0.73 [0.63, 0.83]  0.43 [0.35, 0.51]
MOE RF-SMOTE      0.44 [0.34, 0.54]  0.83 [0.74, 0.91]  0.44 [0.35, 0.52]
MOE RF-UNDER      0.84 [0.75, 0.91]  0.76 [0.68, 0.85]  0.36 [0.26, 0.46]
MOE RF_W-ORIG     0.24 [0.16, 0.31]  0.80 [0.71, 0.89]  0.47 [0.38, 0.56]
```


## precision with 95% CI by threshold, holdout (mean over NEKs)

```
threshold                       0.5  balanced accuracy                MCC
config                                                                   
MFP BRF-ORIG      0.43 [0.36, 0.49]  0.35 [0.28, 0.41]  0.71 [0.61, 0.81]
MFP BRF_W-ORIG    0.28 [0.22, 0.33]  0.32 [0.26, 0.38]  0.75 [0.66, 0.84]
MFP GP_M-ORIG     1.00 [1.00, 1.00]  0.45 [0.38, 0.51]  0.71 [0.61, 0.81]
MFP GP_M-SMOTE    0.96 [0.90, 0.99]  0.38 [0.31, 0.45]  0.58 [0.48, 0.68]
MFP GP_M-UNDER    0.37 [0.30, 0.42]  0.38 [0.31, 0.44]  0.63 [0.54, 0.72]
MFP GP_RBF-ORIG   1.00 [1.00, 1.00]  0.43 [0.35, 0.49]  0.75 [0.67, 0.83]
MFP GP_RBF-SMOTE  0.83 [0.67, 0.94]  0.40 [0.32, 0.47]  0.60 [0.49, 0.73]
MFP GP_RBF-UNDER  0.33 [0.27, 0.40]  0.38 [0.30, 0.44]  0.62 [0.48, 0.72]
MFP RF-ORIG       0.88 [0.73, 1.00]  0.46 [0.39, 0.52]  0.72 [0.62, 0.82]
MFP RF-SMOTE      0.65 [0.54, 0.76]  0.41 [0.34, 0.48]  0.59 [0.49, 0.72]
MFP RF-UNDER      0.34 [0.27, 0.40]  0.37 [0.30, 0.43]  0.76 [0.62, 0.87]
MFP RF_W-ORIG     0.88 [0.73, 0.99]  0.48 [0.41, 0.55]  0.72 [0.60, 0.81]
MOE BRF-ORIG      0.38 [0.34, 0.43]  0.32 [0.26, 0.37]  0.56 [0.44, 0.77]
MOE BRF_W-ORIG    0.30 [0.25, 0.35]  0.28 [0.23, 0.33]  0.48 [0.35, 0.56]
MOE GP_M-ORIG        nan [nan, nan]  0.32 [0.26, 0.37]  0.64 [0.54, 0.75]
MOE GP_M-SMOTE    0.66 [0.50, 0.80]  0.34 [0.27, 0.40]  0.56 [0.46, 0.75]
MOE GP_M-UNDER    0.23 [0.17, 0.29]  0.26 [0.20, 0.32]  0.59 [0.43, 0.77]
MOE GP_RBF-ORIG   1.00 [1.00, 1.00]  0.31 [0.25, 0.37]  0.64 [0.53, 0.76]
MOE GP_RBF-SMOTE  0.68 [0.54, 0.82]  0.34 [0.27, 0.40]  0.66 [0.50, 0.81]
MOE RF-ORIG       1.00 [1.00, 1.00]  0.29 [0.23, 0.35]  0.68 [0.62, 0.80]
MOE RF-SMOTE      0.60 [0.45, 0.75]  0.34 [0.27, 0.40]  0.66 [0.54, 0.78]
MOE RF-UNDER      0.21 [0.16, 0.25]  0.26 [0.20, 0.31]  0.50 [0.43, 0.58]
MOE RF_W-ORIG     0.93 [0.80, 1.00]  0.33 [0.27, 0.38]  0.59 [0.46, 0.73]
```


## MCC difference to the best config within each threshold, holdout (Holm-adjusted p)

```
                                               best  diff_vs_best     lo     hi  p_holm
threshold         config                                                               
0.5               MFP BRF-ORIG        MFP RF_W-ORIG        -0.083 -0.171  0.023   0.665
                  MFP BRF_W-ORIG      MFP RF_W-ORIG        -0.224 -0.315 -0.112   0.022
                  MFP GP_M-ORIG       MFP RF_W-ORIG        -0.584 -0.680 -0.478   0.022
                  MFP GP_M-SMOTE      MFP RF_W-ORIG        -0.089 -0.186 -0.007   0.264
                  MFP GP_M-UNDER      MFP RF_W-ORIG        -0.131 -0.219 -0.024   0.135
                  MFP GP_RBF-ORIG     MFP RF_W-ORIG        -0.466 -0.586 -0.349   0.022
                  MFP GP_RBF-SMOTE    MFP RF_W-ORIG        -0.053 -0.161  0.039   0.665
                  MFP GP_RBF-UNDER    MFP RF_W-ORIG        -0.152 -0.246 -0.043   0.030
                  MFP RF-ORIG         MFP RF_W-ORIG        -0.031 -0.119  0.050   0.665
                  MFP RF-SMOTE        MFP RF_W-ORIG        -0.043 -0.100  0.036   0.665
                  MFP RF-UNDER        MFP RF_W-ORIG        -0.152 -0.244 -0.044   0.022
                  MOE BRF-ORIG        MFP RF_W-ORIG        -0.165 -0.247 -0.067   0.022
                  MOE BRF_W-ORIG      MFP RF_W-ORIG        -0.265 -0.358 -0.151   0.022
                  MOE GP_M-ORIG       MFP RF_W-ORIG        -0.627 -0.709 -0.518   0.022
                  MOE GP_M-SMOTE      MFP RF_W-ORIG        -0.145 -0.266 -0.011   0.264
                  MOE GP_M-UNDER      MFP RF_W-ORIG        -0.291 -0.382 -0.184   0.022
                  MOE GP_RBF-ORIG     MFP RF_W-ORIG        -0.541 -0.676 -0.431   0.022
                  MOE GP_RBF-SMOTE    MFP RF_W-ORIG        -0.090 -0.196  0.027   0.665
                  MOE RF-ORIG         MFP RF_W-ORIG        -0.293 -0.401 -0.183   0.022
                  MOE RF-SMOTE        MFP RF_W-ORIG        -0.147 -0.273 -0.009   0.264
                  MOE RF-UNDER        MFP RF_W-ORIG        -0.310 -0.401 -0.203   0.022
                  MOE RF_W-ORIG       MFP RF_W-ORIG        -0.306 -0.407 -0.198   0.022
balanced accuracy MFP BRF-ORIG        MFP RF_W-ORIG        -0.103 -0.145 -0.069   0.022
                  MFP BRF_W-ORIG      MFP RF_W-ORIG        -0.157 -0.211 -0.093   0.022
                  MFP GP_M-ORIG       MFP RF_W-ORIG        -0.037 -0.066 -0.009   0.044
                  MFP GP_M-SMOTE      MFP RF_W-ORIG        -0.079 -0.131 -0.034   0.022
                  MFP GP_M-UNDER      MFP RF_W-ORIG        -0.087 -0.131 -0.050   0.022
                  MFP GP_RBF-ORIG     MFP RF_W-ORIG        -0.045 -0.081 -0.007   0.044
                  MFP GP_RBF-SMOTE    MFP RF_W-ORIG        -0.060 -0.103 -0.014   0.044
                  MFP GP_RBF-UNDER    MFP RF_W-ORIG        -0.080 -0.124 -0.043   0.022
                  MFP RF-ORIG         MFP RF_W-ORIG        -0.034 -0.068 -0.001   0.049
                  MFP RF-SMOTE        MFP RF_W-ORIG        -0.052 -0.091 -0.013   0.025
                  MFP RF-UNDER        MFP RF_W-ORIG        -0.100 -0.147 -0.058   0.022
                  MOE BRF-ORIG        MFP RF_W-ORIG        -0.171 -0.228 -0.115   0.022
                  MOE BRF_W-ORIG      MFP RF_W-ORIG        -0.231 -0.280 -0.182   0.022
                  MOE GP_M-ORIG       MFP RF_W-ORIG        -0.175 -0.230 -0.120   0.022
                  MOE GP_M-SMOTE      MFP RF_W-ORIG        -0.154 -0.207 -0.101   0.022
                  MOE GP_M-UNDER      MFP RF_W-ORIG        -0.233 -0.287 -0.177   0.022
                  MOE GP_RBF-ORIG     MFP RF_W-ORIG        -0.186 -0.246 -0.128   0.022
                  MOE GP_RBF-SMOTE    MFP RF_W-ORIG        -0.145 -0.195 -0.098   0.022
                  MOE RF-ORIG         MFP RF_W-ORIG        -0.223 -0.287 -0.161   0.022
                  MOE RF-SMOTE        MFP RF_W-ORIG        -0.139 -0.187 -0.092   0.022
                  MOE RF-UNDER        MFP RF_W-ORIG        -0.231 -0.301 -0.162   0.022
                  MOE RF_W-ORIG       MFP RF_W-ORIG        -0.173 -0.222 -0.122   0.022
MCC               MFP BRF-ORIG      MFP GP_RBF-ORIG        -0.016 -0.075  0.048   1.000
                  MFP BRF_W-ORIG    MFP GP_RBF-ORIG        -0.212 -0.274 -0.126   0.022
                  MFP GP_M-ORIG     MFP GP_RBF-ORIG        -0.014 -0.053  0.027   1.000
                  MFP GP_M-SMOTE    MFP GP_RBF-ORIG        -0.113 -0.170 -0.051   0.022
                  MFP GP_M-UNDER    MFP GP_RBF-ORIG        -0.059 -0.114  0.004   0.375
                  MFP GP_RBF-SMOTE  MFP GP_RBF-ORIG        -0.121 -0.193 -0.043   0.022
                  MFP GP_RBF-UNDER  MFP GP_RBF-ORIG        -0.082 -0.163 -0.009   0.259
                  MFP RF-ORIG       MFP GP_RBF-ORIG        -0.006 -0.075  0.076   1.000
                  MFP RF-SMOTE      MFP GP_RBF-ORIG        -0.134 -0.203 -0.063   0.022
                  MFP RF-UNDER      MFP GP_RBF-ORIG        -0.099 -0.206 -0.003   0.259
                  MFP RF_W-ORIG     MFP GP_RBF-ORIG        -0.014 -0.063  0.035   1.000
                  MOE BRF-ORIG      MFP GP_RBF-ORIG        -0.222 -0.317 -0.125   0.022
                  MOE BRF_W-ORIG    MFP GP_RBF-ORIG        -0.285 -0.381 -0.190   0.022
                  MOE GP_M-ORIG     MFP GP_RBF-ORIG        -0.118 -0.208 -0.020   0.168
                  MOE GP_M-SMOTE    MFP GP_RBF-ORIG        -0.182 -0.276 -0.090   0.022
                  MOE GP_M-UNDER    MFP GP_RBF-ORIG        -0.258 -0.378 -0.159   0.022
                  MOE GP_RBF-ORIG   MFP GP_RBF-ORIG        -0.121 -0.214 -0.026   0.099
                  MOE GP_RBF-SMOTE  MFP GP_RBF-ORIG        -0.151 -0.261 -0.046   0.030
                  MOE RF-ORIG       MFP GP_RBF-ORIG        -0.224 -0.320 -0.112   0.022
                  MOE RF-SMOTE      MFP GP_RBF-ORIG        -0.204 -0.290 -0.120   0.022
                  MOE RF-UNDER      MFP GP_RBF-ORIG        -0.304 -0.413 -0.200   0.022
                  MOE RF_W-ORIG     MFP GP_RBF-ORIG        -0.180 -0.277 -0.092   0.022
```


## MCC with 95% CI by threshold, external (mean over NEKs)

Paired bootstrap over compounds (1000 draws), per NEK on shared resamples, averaged over the 6 NEKs; thresholds held fixed (selected on k-fold OOF, applied unchanged), so the CIs describe test-set sampling noise only. plots/threshold_ci_analysis.py.

```
threshold                         0.5  balanced accuracy                MCC
config                                                                     
MFP BRF-ORIG        0.25 [0.22, 0.28]  0.22 [0.20, 0.24]  0.11 [0.07, 0.14]
MFP BRF_W-ORIG      0.18 [0.15, 0.20]  0.18 [0.15, 0.21]  0.08 [0.05, 0.12]
MFP GP_M-ORIG       0.00 [0.00, 0.00]  0.28 [0.25, 0.30]  0.13 [0.09, 0.18]
MFP GP_M-SMOTE      0.06 [0.03, 0.10]  0.21 [0.19, 0.24]  0.14 [0.11, 0.18]
MFP GP_M-UNDER      0.24 [0.21, 0.26]  0.24 [0.21, 0.27]  0.10 [0.07, 0.15]
MFP GP_RBF-ORIG    0.01 [-0.01, 0.03]  0.26 [0.24, 0.29]  0.16 [0.12, 0.20]
MFP GP_RBF-SMOTE    0.07 [0.03, 0.11]  0.21 [0.18, 0.23]  0.07 [0.04, 0.11]
MFP GP_RBF-UNDER    0.25 [0.22, 0.27]  0.23 [0.21, 0.26]  0.14 [0.10, 0.18]
MFP RF-ORIG         0.05 [0.01, 0.08]  0.26 [0.23, 0.29]  0.09 [0.06, 0.14]
MFP RF-SMOTE        0.14 [0.10, 0.18]  0.25 [0.23, 0.28]  0.17 [0.13, 0.21]
MFP RF-UNDER        0.23 [0.21, 0.26]  0.24 [0.21, 0.26]  0.08 [0.04, 0.12]
MFP RF_W-ORIG       0.09 [0.05, 0.13]  0.25 [0.23, 0.28]  0.15 [0.12, 0.19]
MOE BRF-ORIG        0.16 [0.12, 0.20]  0.17 [0.14, 0.20]  0.04 [0.01, 0.08]
MOE BRF_W-ORIG      0.08 [0.04, 0.12]  0.08 [0.05, 0.12]  0.05 [0.02, 0.08]
MOE GP_M-ORIG       0.00 [0.00, 0.00]  0.14 [0.10, 0.17]  0.10 [0.05, 0.16]
MOE GP_M-SMOTE      0.07 [0.03, 0.11]  0.14 [0.11, 0.18]  0.07 [0.03, 0.11]
MOE GP_M-UNDER      0.14 [0.12, 0.17]  0.15 [0.12, 0.18]  0.07 [0.02, 0.11]
MOE GP_RBF-ORIG     0.00 [0.00, 0.00]  0.14 [0.10, 0.17]  0.13 [0.08, 0.18]
MOE GP_RBF-SMOTE    0.07 [0.02, 0.10]  0.13 [0.09, 0.16]  0.06 [0.02, 0.10]
MOE RF-ORIG        0.02 [-0.02, 0.04]  0.17 [0.14, 0.20]  0.08 [0.04, 0.12]
MOE RF-SMOTE        0.04 [0.00, 0.09]  0.12 [0.08, 0.15]  0.04 [0.00, 0.09]
MOE RF-UNDER        0.14 [0.10, 0.17]  0.13 [0.09, 0.16]  0.06 [0.02, 0.09]
MOE RF_W-ORIG     -0.01 [-0.03, 0.02]  0.15 [0.11, 0.18]  0.03 [0.00, 0.07]
```


## recall with 95% CI by threshold, external (mean over NEKs)

```
threshold                       0.5  balanced accuracy                MCC
config                                                                   
MFP BRF-ORIG      0.79 [0.75, 0.83]  0.90 [0.87, 0.93]  0.31 [0.26, 0.36]
MFP BRF_W-ORIG    0.86 [0.82, 0.90]  0.76 [0.71, 0.81]  0.21 [0.17, 0.25]
MFP GP_M-ORIG     0.00 [0.00, 0.00]  0.93 [0.90, 0.96]  0.31 [0.26, 0.36]
MFP GP_M-SMOTE    0.11 [0.08, 0.15]  0.86 [0.82, 0.90]  0.42 [0.38, 0.48]
MFP GP_M-UNDER    0.91 [0.88, 0.94]  0.87 [0.84, 0.91]  0.27 [0.22, 0.32]
MFP GP_RBF-ORIG   0.00 [0.00, 0.01]  0.91 [0.87, 0.94]  0.38 [0.33, 0.44]
MFP GP_RBF-SMOTE  0.15 [0.12, 0.19]  0.84 [0.79, 0.88]  0.24 [0.20, 0.29]
MFP GP_RBF-UNDER  0.95 [0.92, 0.98]  0.85 [0.81, 0.88]  0.34 [0.31, 0.39]
MFP RF-ORIG       0.09 [0.06, 0.12]  0.85 [0.81, 0.89]  0.25 [0.20, 0.30]
MFP RF-SMOTE      0.38 [0.32, 0.44]  0.92 [0.89, 0.95]  0.42 [0.37, 0.48]
MFP RF-UNDER      0.88 [0.85, 0.92]  0.83 [0.80, 0.86]  0.19 [0.15, 0.24]
MFP RF_W-ORIG     0.16 [0.13, 0.21]  0.89 [0.86, 0.93]  0.39 [0.35, 0.44]
MOE BRF-ORIG      0.56 [0.50, 0.62]  0.75 [0.70, 0.80]  0.16 [0.12, 0.21]
MOE BRF_W-ORIG    0.41 [0.36, 0.47]  0.55 [0.48, 0.61]  0.22 [0.18, 0.26]
MOE GP_M-ORIG     0.00 [0.00, 0.00]  0.69 [0.64, 0.74]  0.17 [0.13, 0.22]
MOE GP_M-SMOTE    0.10 [0.06, 0.13]  0.65 [0.59, 0.71]  0.15 [0.11, 0.20]
MOE GP_M-UNDER    0.82 [0.78, 0.86]  0.77 [0.72, 0.81]  0.21 [0.16, 0.25]
MOE GP_RBF-ORIG   0.00 [0.00, 0.00]  0.67 [0.62, 0.72]  0.20 [0.15, 0.25]
MOE GP_RBF-SMOTE  0.10 [0.07, 0.14]  0.57 [0.51, 0.62]  0.14 [0.10, 0.18]
MOE RF-ORIG       0.01 [0.00, 0.02]  0.74 [0.69, 0.79]  0.21 [0.16, 0.25]
MOE RF-SMOTE      0.07 [0.04, 0.10]  0.68 [0.62, 0.73]  0.12 [0.08, 0.17]
MOE RF-UNDER      0.79 [0.73, 0.84]  0.66 [0.60, 0.72]  0.22 [0.17, 0.27]
MOE RF_W-ORIG     0.01 [0.00, 0.02]  0.73 [0.67, 0.79]  0.15 [0.11, 0.19]
```


## precision with 95% CI by threshold, external (mean over NEKs)

```
threshold                       0.5  balanced accuracy                MCC
config                                                                   
MFP BRF-ORIG      0.19 [0.17, 0.21]  0.16 [0.15, 0.18]  0.15 [0.13, 0.18]
MFP BRF_W-ORIG    0.15 [0.13, 0.16]  0.16 [0.14, 0.18]  0.15 [0.12, 0.19]
MFP GP_M-ORIG        nan [nan, nan]  0.19 [0.17, 0.21]  0.19 [0.16, 0.24]
MFP GP_M-SMOTE    0.16 [0.12, 0.21]  0.16 [0.15, 0.18]  0.17 [0.15, 0.20]
MFP GP_M-UNDER    0.17 [0.16, 0.19]  0.18 [0.16, 0.20]  0.18 [0.14, 0.23]
MFP GP_RBF-ORIG   0.67 [0.00, 1.00]  0.18 [0.16, 0.20]  0.19 [0.16, 0.22]
MFP GP_RBF-SMOTE  0.17 [0.13, 0.21]  0.17 [0.15, 0.18]  0.15 [0.12, 0.18]
MFP GP_RBF-UNDER  0.17 [0.15, 0.19]  0.18 [0.16, 0.20]  0.21 [0.16, 0.26]
MFP RF-ORIG       0.14 [0.10, 0.22]  0.19 [0.17, 0.21]  0.17 [0.14, 0.22]
MFP RF-SMOTE      0.18 [0.15, 0.21]  0.18 [0.16, 0.20]  0.20 [0.16, 0.24]
MFP RF-UNDER      0.18 [0.16, 0.20]  0.18 [0.16, 0.20]  0.17 [0.13, 0.22]
MFP RF_W-ORIG     0.19 [0.13, 0.25]  0.18 [0.16, 0.20]  0.18 [0.15, 0.21]
MOE BRF-ORIG      0.17 [0.15, 0.20]  0.16 [0.14, 0.18]  0.12 [0.08, 0.16]
MOE BRF_W-ORIG    0.14 [0.12, 0.16]  0.13 [0.11, 0.15]  0.12 [0.10, 0.16]
MOE GP_M-ORIG        nan [nan, nan]  0.14 [0.13, 0.16]  0.24 [0.16, 0.33]
MOE GP_M-SMOTE    0.17 [0.11, 0.23]  0.16 [0.14, 0.18]  0.16 [0.12, 0.25]
MOE GP_M-UNDER    0.14 [0.12, 0.16]  0.15 [0.13, 0.16]  0.17 [0.06, 0.28]
MOE GP_RBF-ORIG      nan [nan, nan]  0.14 [0.13, 0.16]  0.24 [0.18, 0.30]
MOE GP_RBF-SMOTE  0.16 [0.10, 0.21]  0.15 [0.13, 0.17]  0.14 [0.10, 0.19]
MOE RF-ORIG       0.37 [0.00, 0.61]  0.16 [0.14, 0.18]  0.19 [0.12, 0.26]
MOE RF-SMOTE      0.15 [0.09, 0.24]  0.14 [0.12, 0.16]  0.15 [0.09, 0.25]
MOE RF-UNDER      0.14 [0.12, 0.16]  0.14 [0.13, 0.16]  0.11 [0.07, 0.17]
MOE RF_W-ORIG     0.05 [0.00, 0.25]  0.15 [0.14, 0.17]  0.11 [0.08, 0.15]
```


## MCC difference to the best config within each threshold, external (Holm-adjusted p)

```
                                             best  diff_vs_best     lo     hi  p_holm
threshold         config                                                             
0.5               MFP BRF_W-ORIG     MFP BRF-ORIG        -0.078 -0.111 -0.048   0.022
                  MFP GP_M-ORIG      MFP BRF-ORIG        -0.253 -0.282 -0.224   0.022
                  MFP GP_M-SMOTE     MFP BRF-ORIG        -0.190 -0.233 -0.146   0.022
                  MFP GP_M-UNDER     MFP BRF-ORIG        -0.013 -0.038  0.011   0.430
                  MFP GP_RBF-ORIG    MFP BRF-ORIG        -0.242 -0.277 -0.208   0.022
                  MFP GP_RBF-SMOTE   MFP BRF-ORIG        -0.184 -0.223 -0.144   0.022
                  MFP GP_RBF-UNDER   MFP BRF-ORIG        -0.008 -0.037  0.020   0.557
                  MFP RF-ORIG        MFP BRF-ORIG        -0.206 -0.247 -0.162   0.022
                  MFP RF-SMOTE       MFP BRF-ORIG        -0.115 -0.155 -0.070   0.022
                  MFP RF-UNDER       MFP BRF-ORIG        -0.020 -0.044  0.005   0.315
                  MFP RF_W-ORIG      MFP BRF-ORIG        -0.166 -0.213 -0.115   0.022
                  MOE BRF-ORIG       MFP BRF-ORIG        -0.096 -0.135 -0.058   0.022
                  MOE BRF_W-ORIG     MFP BRF-ORIG        -0.174 -0.214 -0.133   0.022
                  MOE GP_M-ORIG      MFP BRF-ORIG        -0.253 -0.282 -0.224   0.022
                  MOE GP_M-SMOTE     MFP BRF-ORIG        -0.183 -0.232 -0.134   0.022
                  MOE GP_M-UNDER     MFP BRF-ORIG        -0.109 -0.141 -0.075   0.022
                  MOE GP_RBF-ORIG    MFP BRF-ORIG        -0.253 -0.282 -0.224   0.022
                  MOE GP_RBF-SMOTE   MFP BRF-ORIG        -0.188 -0.238 -0.139   0.022
                  MOE RF-ORIG        MFP BRF-ORIG        -0.236 -0.287 -0.197   0.022
                  MOE RF-SMOTE       MFP BRF-ORIG        -0.212 -0.258 -0.159   0.022
                  MOE RF-UNDER       MFP BRF-ORIG        -0.117 -0.155 -0.082   0.022
                  MOE RF_W-ORIG      MFP BRF-ORIG        -0.262 -0.297 -0.223   0.022
balanced accuracy MFP BRF-ORIG      MFP GP_M-ORIG        -0.057 -0.077 -0.035   0.022
                  MFP BRF_W-ORIG    MFP GP_M-ORIG        -0.100 -0.131 -0.070   0.022
                  MFP GP_M-SMOTE    MFP GP_M-ORIG        -0.066 -0.092 -0.039   0.022
                  MFP GP_M-UNDER    MFP GP_M-ORIG        -0.037 -0.058 -0.017   0.022
                  MFP GP_RBF-ORIG   MFP GP_M-ORIG        -0.015 -0.031 -0.002   0.046
                  MFP GP_RBF-SMOTE  MFP GP_M-ORIG        -0.073 -0.102 -0.047   0.022
                  MFP GP_RBF-UNDER  MFP GP_M-ORIG        -0.049 -0.073 -0.026   0.022
                  MFP RF-ORIG       MFP GP_M-ORIG        -0.020 -0.040  0.001   0.071
                  MFP RF-SMOTE      MFP GP_M-ORIG        -0.027 -0.046 -0.007   0.022
                  MFP RF-UNDER      MFP GP_M-ORIG        -0.044 -0.065 -0.020   0.022
                  MFP RF_W-ORIG     MFP GP_M-ORIG        -0.027 -0.044 -0.009   0.022
                  MOE BRF-ORIG      MFP GP_M-ORIG        -0.109 -0.142 -0.075   0.022
                  MOE BRF_W-ORIG    MFP GP_M-ORIG        -0.197 -0.234 -0.152   0.022
                  MOE GP_M-ORIG     MFP GP_M-ORIG        -0.144 -0.179 -0.108   0.022
                  MOE GP_M-SMOTE    MFP GP_M-ORIG        -0.137 -0.172 -0.103   0.022
                  MOE GP_M-UNDER    MFP GP_M-ORIG        -0.131 -0.164 -0.098   0.022
                  MOE GP_RBF-ORIG   MFP GP_M-ORIG        -0.145 -0.179 -0.110   0.022
                  MOE GP_RBF-SMOTE  MFP GP_M-ORIG        -0.154 -0.191 -0.116   0.022
                  MOE RF-ORIG       MFP GP_M-ORIG        -0.107 -0.143 -0.070   0.022
                  MOE RF-SMOTE      MFP GP_M-ORIG        -0.163 -0.199 -0.128   0.022
                  MOE RF-UNDER      MFP GP_M-ORIG        -0.155 -0.189 -0.118   0.022
                  MOE RF_W-ORIG     MFP GP_M-ORIG        -0.133 -0.168 -0.098   0.022
MCC               MFP BRF-ORIG       MFP RF-SMOTE        -0.061 -0.101 -0.025   0.022
                  MFP BRF_W-ORIG     MFP RF-SMOTE        -0.085 -0.135 -0.037   0.022
                  MFP GP_M-ORIG      MFP RF-SMOTE        -0.039 -0.081  0.000   0.318
                  MFP GP_M-SMOTE     MFP RF-SMOTE        -0.024 -0.055  0.004   0.475
                  MFP GP_M-UNDER     MFP RF-SMOTE        -0.063 -0.109 -0.019   0.056
                  MFP GP_RBF-ORIG    MFP RF-SMOTE        -0.012 -0.056  0.031   0.820
                  MFP GP_RBF-SMOTE   MFP RF-SMOTE        -0.097 -0.129 -0.063   0.022
                  MFP GP_RBF-UNDER   MFP RF-SMOTE        -0.030 -0.077  0.018   0.820
                  MFP RF-ORIG        MFP RF-SMOTE        -0.075 -0.120 -0.034   0.022
                  MFP RF-UNDER       MFP RF-SMOTE        -0.090 -0.133 -0.049   0.022
                  MFP RF_W-ORIG      MFP RF-SMOTE        -0.015 -0.051  0.018   0.820
                  MOE BRF-ORIG       MFP RF-SMOTE        -0.126 -0.179 -0.080   0.022
                  MOE BRF_W-ORIG     MFP RF-SMOTE        -0.123 -0.172 -0.075   0.022
                  MOE GP_M-ORIG      MFP RF-SMOTE        -0.064 -0.120 -0.004   0.315
                  MOE GP_M-SMOTE     MFP RF-SMOTE        -0.098 -0.153 -0.041   0.027
                  MOE GP_M-UNDER     MFP RF-SMOTE        -0.100 -0.158 -0.049   0.022
                  MOE GP_RBF-ORIG    MFP RF-SMOTE        -0.036 -0.093  0.019   0.820
                  MOE GP_RBF-SMOTE   MFP RF-SMOTE        -0.111 -0.167 -0.056   0.022
                  MOE RF-ORIG        MFP RF-SMOTE        -0.090 -0.141 -0.044   0.022
                  MOE RF-SMOTE       MFP RF-SMOTE        -0.128 -0.183 -0.075   0.022
                  MOE RF-UNDER       MFP RF-SMOTE        -0.109 -0.163 -0.060   0.022
                  MOE RF_W-ORIG      MFP RF-SMOTE        -0.136 -0.180 -0.096   0.022
```


## Effect of the threshold criterion on MCC (paired, per config)

```
                                              mean_diff  n_configs  n_CI_above_0  n_CI_below_0
split    comparison                                                                           
external MCC thr minus 0.5 thr                   -0.005         23            10             9
         MCC thr minus balanced accuracy thr     -0.095         23             0            20
         balanced accuracy thr minus 0.5 thr      0.091         23            14             1
holdout  MCC thr minus 0.5 thr                    0.138         23             9             0
         MCC thr minus balanced accuracy thr      0.073         23             9             0
         balanced accuracy thr minus 0.5 thr      0.065         23             7             1
```
