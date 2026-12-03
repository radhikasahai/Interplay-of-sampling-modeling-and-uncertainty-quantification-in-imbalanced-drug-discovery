# Uncertainty and ADI plotting notebooks (pre-paper exploration)

Early plotting notebooks for the uncertainty (SD, entropy) and applicability-domain (ADI) analyses, before the paper
figures were made in `plots/paper_plots/` (Figs 6 and 8). None is the source of a paper figure or table. Notebooks have
their outputs stripped (that is where most of the old 95 MB sat) and have **not been rerun** since the move;
`error_detection_auc` and `explore_uq` also read the per-model files in `results/`.

| Notebook | What it explores |
| --- | --- |
| `UQ_plots_external.ipynb`, `UQ_plots_external_rs.ipynb` | Combined RF and GP holdout and external UQ scatter plots per NEK, ADI KDEs, and distributions of nearest-neighbour distances from the test set to class-1 training compounds. The `_rs` copy is a variant of the first. |
| `UQ_plots_jp.ipynb` | Correlation matrices of train and test ECFP fingerprints, UQ plots and violin plots per dataset and set, and the UQ values of false negatives with ADI >= 1. |
| `uq_active_inactives.ipynb` | Error-detection ROC with bootstrapped intervals for active and inactive compounds (SD as score). |
| `explore_uq.ipynb`, `error_detection_auc.ipynb` | Entropy vs class probability vs probability SD vs ADI as error scores; error-detection ROC per NEK (external and holdout). |
| `violin_plots.ipynb` | Violin plots of UQ values by prediction type per NEK. |
| `ad_dist_tani_kde.ipynb` | ADI distributions of holdout and external compounds measured from the holdout test set and from the ORIG training set, and nearest-neighbour Tanimoto-distance KDEs. |
| `metric_histogram.ipynb` | Histograms of the k-fold, holdout and external metrics. |
| `dirichlet_gp.md`, `uq_discussions_chatgpt.md` | Notes on a Dirichlet GP and a saved discussion of UQ approaches. |

The error-detection results that are in the paper come from `plots/paper_plots/fig_8_table_4.ipynb` (and
`exploratory/ed_bootstrap/`); the ADI plots from `fig_3_adi.py` and `fig_6.ipynb`. The ADI definition changed (Tanimoto
distance, unclipped, PR 32), so numbers in these notebooks that used the older ADI will differ.

Run from this folder. Figures are written next to the notebook into gitignored folders (`ADI_KDE/`, `violin/`, ...).
