# Dataset EDA (precursor of Table 2 and Fig 2)

`dataset_eda.ipynb` is the exploratory notebook the dataset composition table and the dataset-overlap figure came from
(dataset sizes, number of actives, train/holdout split, external set, and a supervenn plot of molecule overlap across
the six datasets). Both are now produced by `plots/paper_plots/table_2.ipynb` and `fig_2_3.ipynb`, so this is kept for
provenance only. Its outputs are stripped; it reads `datasets/ORIG`, the resampled sets and `datasets/0_external/`.

Not rerun since the move. The inhibition numbers in it predate the 2026-11-18 retrain (PR 38); use the paper notebooks.
