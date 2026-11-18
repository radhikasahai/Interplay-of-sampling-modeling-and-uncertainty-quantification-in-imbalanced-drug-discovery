# Paper numbers: old (498-compound external set) -> new (387-compound shared set)

External set now = NanoBRET compounds not in any training dataset AND with a
measured pIC50 on all four of NEK2, NEK3, NEK5 and NEK9: n = 387, actives
NEK2 31 / NEK3 27 / NEK5 89 / NEK9 32 (was n = 498; 31 / 32 / 137 / 42).
Models are unchanged. Holdout numbers are unchanged.

Method: every OLD value below was first recomputed from the pre-change
paper_results (core ce0639a) with the paper's conventions, and all of them
reproduced, apart from the L220 ranges noted below. The same code was then
run on the new paper_results.
- §4.3/§5: MFP prod models, mean ± SD across the six datasets (SMOTE splits:
  across the 4 binding or 2 inhibition datasets).
- §4.4: per-dataset mean of pred_prob_std_class1, then mean ± SD across the six.
- §4.5: NEK5 binding ED-AUROC with probability SD as the score, as in
  section_4-5_ED-ROC; "Active" = active compounds only (error = predicted inactive).

| line | old snippet | new snippet | changed? |
|---|---|---|---|
| L125 | "0.32 for the holdout set and 0.56 for the external set, compared with 0.34 among training compounds" | "0.32 for the holdout set and **0.53** for the external set, compared with 0.34 among training compounds" (Fig 3 now uses the scored set, core 1043906) | yes (external only) |
| L161 | "UNDER GP-M and BRF retained high active-class recall of 0.90 ± 0.17 and 0.78 ± 0.33" | "0.89 ± 0.17 and 0.78 ± 0.32" | yes (small) |
| L161 | "their specificity decreased to 0.48 ± 0.18 and 0.61 ± 0.16" | "0.53 ± 0.18 and 0.66 ± 0.14" | yes |
| L161 | "UNDER RF similarly retained recall of 0.85 ± 0.22, while specificity decreased from 0.85 ± 0.09 on the holdout sets to 0.47 ± 0.15 externally" | "0.84 ± 0.24 … from 0.85 ± 0.09 … to 0.52 ± 0.18 externally" | yes |
| L162 | "mean recall decreased from 0.24 ± 0.31 to 0.17 ± 0.13 across the binding datasets" | "from 0.24 ± 0.31 to 0.16 ± 0.09" | yes (small) |
| L162 | "compared with a decrease from 0.89 ± 0.16 to 0.00 ± 0.00 across the inhibition datasets" | "from 0.89 ± 0.16 to 0.00 ± 0.00" | no |
| L162 | "SMOTE GP-M retained an external ROC-AUC of 0.72 ± 0.06 across all six datasets" | "0.76 ± 0.07" | yes |
| L165 | "ORIG GP-M … 0.03 ± 0.01 on the holdout sets and 0.05 ± 0.02 on the external NanoBRET sets" | "0.03 ± 0.01 … 0.05 ± 0.02" | no |
| L165 | "The ORIG RF … holdout sets (0.13 ± 0.03) than on the external sets (0.28 ± 0.04)" | "(0.13 ± 0.03) … (0.26 ± 0.04)" | yes |
| L166 | "0.31 ± 0.06 on the holdout sets to 0.34 ± 0.02 externally for UNDER GP-M and from 0.41 ± 0.06 to 0.44 ± 0.02 for UNDER RF" | same | no |
| L166 | "BRF 0.37 ± 0.07 and 0.44 ± 0.02" | "0.37 ± 0.07 and 0.43 ± 0.02" | yes |
| L166 | "BRF-W 0.42 ± 0.07 and 0.45 ± 0.02" | "0.42 ± 0.07 and 0.45 ± 0.01" | yes (SD only) |
| L166 | "SMOTE GP-M increased from 0.07 ± 0.01 on the holdout sets to 0.15 ± 0.03 externally" | "from 0.07 ± 0.01 … to 0.14 ± 0.03" | yes |
| L181 | NEK5 binding ED-AUROC, holdout: ORIG GP-M 0.96, UNDER GP-M 0.71, UNDER RF 0.74 | 0.96, 0.71, 0.74 | no (holdout) |
| L181 | external: UNDER GP-M 0.52, UNDER RF 0.47 | UNDER GP-M 0.54, UNDER RF 0.46 | yes (small) |
| L182 | external active-only: UNDER GP-M 0.95, BRF-W 0.87 | UNDER GP-M 0.92, BRF-W 0.78 | yes |
| L182 | "0.31–0.59 for several original and SMOTE RF models" | "0.25–0.57". The range is set by ORIG RF (0.31 -> 0.25), ORIG RF-W (0.45 -> 0.40) and SMOTE RF (0.59 -> 0.57). SMOTE GP-M (0.49 -> 0.46) also falls inside it. | yes |
| L182 | ORIG GP-M has no correct active predictions | still true: 0 of 89 external actives (was 0 of 137); its active-only ED-AUROC is still undefined | no |
| L204 | "UNDER RF maintained recall at 0.85 ± 0.22 on NanoBRET data" | "0.84 ± 0.24" | yes (small) |
| L204 | "from 0.85 ± 0.09 on the holdout set to 0.47 ± 0.15 on the external set for UNDER RF" | "from 0.85 ± 0.09 … to 0.52 ± 0.18" | yes |
| L207 | "SMOTE GP-M … recall decreased from 0.46 ± 0.42 on the holdout set to 0.11 ± 0.13 on the external set" | "from 0.46 ± 0.42 to 0.11 ± 0.11" | yes (SD only) |
| L207 | "balanced accuracy decreased from 0.73 ± 0.21 to 0.53 ± 0.05" | "from 0.73 ± 0.21 to 0.53 ± 0.04" | yes (SD only) |
| L207 | "SMOTE RF … recall declining from 0.62 ± 0.31 to 0.37 ± 0.23" | "from 0.62 ± 0.31 to 0.39 ± 0.24" | yes |
| L207 | "balanced accuracy from 0.80 ± 0.15 to 0.59 ± 0.07" | "from 0.80 ± 0.15 to 0.62 ± 0.09" | yes |
| L207 | "averaging 0.90 ± 0.17 for UNDER GP-M and 0.85 ± 0.22 for UNDER RF on the external dataset" | "0.89 ± 0.17 for UNDER GP-M and 0.84 ± 0.24 for UNDER RF" | yes (small) |
| L220 | "The individual holdout sets contain only 8–28 actives and the external sets contain 28–80 actives." | "The individual holdout sets contain only 7–27 actives and the external sets contain 27–89 actives." | yes. See note 2. |

No qualitative statement in these lines changes direction. Every "decreased"
and "retained" still holds, and the holdout to external drops in specificity
and SMOTE recall are all still drops. The changes are in size:
- External specificity of the undersampled models is a little less bad:
  UNDER GP-M 0.48 -> 0.53, ORIG BRF 0.61 -> 0.66, UNDER RF 0.47 -> 0.52.
- SMOTE GP-M external ROC-AUC rises from 0.72 to 0.76.
- SMOTE RF external balanced accuracy rises from 0.59 to 0.62.
- NEK5 BRF-W active-only ED-AUROC falls from 0.87 to 0.78. The sentence
  that pairs UNDER GP-M (0.92) with BRF-W as the high values still reads
  correctly, though the gap is now wider.

Note 1 (L125, Fig 2, Fig 3). plots/compound_diversity.py does not read the
prepared external files. It builds its own external set from the raw NanoBRET
table:
- Fig 3 (NN-distance histograms) uses, per NEK, the compounds with a non-null
  pIC50 for that NEK, minus only that dataset's own compounds. For NEK2
  binding that is 426 compounds with 53 actives, against 498 / 31 for the
  scored set before this change.
- Fig 2 (supervenn) uses all 561 NanoBRET compounds minus any dataset compound
  (498).

So re-running the notebooks leaves Fig 2, Fig 3 and the L125 number
unchanged. Even before this change they did not show the set the models were
scored on. Aligning them with the 387-compound shared set needs a small change
to compound_diversity.py (_load_external and plot_dataset_supervenn). I have
not made that change. NEK2 binding external median NN distance on the scored
set: 0.53 (other datasets: NEK3 0.54, NEK5 0.57, NEK9 0.54, NEK2 inh 0.57,
NEK9 inh 0.66).

Note 2 (L220). The old text did not match the old data either. Holdout
actives were 7–27 (NEK9 inhibition 7, NEK2 binding 11, NEK9 binding 12,
NEK3 16, NEK5 20, NEK2 inhibition 27), and old external actives were 31–137.
New external range: 27 (NEK3) to 89 (NEK5).

## Table 4: NEK5 binding ED-AUROC (probability SD), old -> new

| Model | All, Holdout | All, External | Active, Holdout | Active, External |
|---|---|---|---|---|
| ORIG GP-M | 0.96 -> 0.96 | 0.80 -> 0.82 | n/a -> n/a (0 correct actives) | n/a -> n/a (0 correct actives) |
| ORIG RF | 0.91 -> 0.91 | 0.75 -> 0.82 | 0.71 -> 0.71 | 0.31 -> 0.25 |
| ORIG RF-W | 0.89 -> 0.89 | 0.77 -> 0.82 | 0.62 -> 0.62 | 0.45 -> 0.40 |
| ORIG BRF | 0.87 -> 0.87 | 0.61 -> 0.63 | 0.68 -> 0.68 | 0.79 -> 0.72 |
| SMOTE GP-M | 0.89 -> 0.89 | 0.76 -> 0.80 | 0.52 -> 0.52 | 0.49 -> 0.46 |
| SMOTE RF | 0.86 -> 0.86 | 0.69 -> 0.73 | 0.72 -> 0.72 | 0.59 -> 0.57 |
| UNDER RF | 0.74 -> 0.74 | 0.47 -> 0.46 | 0.63 -> 0.63 | 0.76 -> 0.65 |
| UNDER GP-M | 0.71 -> 0.71 | 0.52 -> 0.54 | 0.79 -> 0.79 | 0.95 -> 0.92 |
| ORIG BRF-W | 0.68 -> 0.68 | 0.41 -> 0.37 | 1.00 -> 1.00 | 0.87 -> 0.78 |

Correct external active predictions, old -> new (of 137 -> 89 actives):
- ORIG RF: 34 -> 10
- ORIG RF-W: 57 -> 30
- ORIG BRF: 132 -> 85
- SMOTE GP-M: 47 -> 22
- SMOTE RF: 103 -> 70
- UNDER RF: 133 -> 86
- UNDER GP-M: 130 -> 85
- ORIG BRF-W: 131 -> 86
- ORIG GP-M: 0 -> 0

The holdout ORIG BRF-W active-only value (1.00) rests on a single error
among 20 actives.


Update (core 1043906): compound_diversity.py now reads the prepared external files, so Fig 2 and Fig 3 show the scored 387-compound set. Supervenn external count 498 -> 387. L80 "1,233 compounds" (in all four binding datasets) and "44 compounds represented across all six datasets" are unchanged.
