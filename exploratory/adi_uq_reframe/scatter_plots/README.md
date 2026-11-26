# ADI / P / SD scatter plots (exploratory)

3 x 3 grids (RF, GP-M, GP-RBF by ORIG, UNDER, SMOTE) of P vs ADI, SD vs P and SD vs ADI for each of the six
datasets, holdout and external compounds together, for MFP and MOE features. Points are coloured by TP / TN / FP / FN.

- ADI is the unclipped z-score applicability domain index (Tanimoto distance for MFP, Euclidean for scaled MOE;
  k = 7; each model's own training set), CSV column `ADdist`. P is `pred_prob_class1`; SD is `pred_prob_std_class1`.
- `fig_6_adi.py` reads the tracked `paper_results/all_{RF,GP}_prod_{holdout,external}_preds.csv`, so it needs no
  gitignored data. Run from this folder with the repo `.venv`: `../../../.venv/bin/python fig_6_adi.py [MFP] [MOE]`.
- `outputs/{MFP,MOE}/` (36 plots, not committed): written by the script, about 14 MB, one minute or so. `fig_6_UQscatter_*.png` is the MFP P vs ADI set. The folder is gitignored.
- Not the paper figures. The paper's Fig 6 is `plots/paper_plots/fig_6.ipynb` on main.
- Moved here from `akp_uq_reframe`, where the plots were last regenerated on 2026-11-18 from the retrained
  `paper_results` (NEK2 and NEK9 inhibition after PR 38). The script reproduced the committed plots byte for byte.
