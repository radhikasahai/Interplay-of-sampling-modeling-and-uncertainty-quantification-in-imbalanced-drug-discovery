# plots

Shared analysis helpers, the paper notebooks and a few supporting scripts. Which script or notebook makes each paper
figure and table is mapped in the top-level `README.md`. Run notebooks and scripts from the folder they are in.

## paper_plots/

Everything that makes a paper figure or table. Each notebook reads `../../paper_results/` (and `../../datasets/`),
and writes to `paper_figs/`, which the notebooks create and git ignores: figures and tables are regenerated, not
committed.

| File | Makes |
| --- | --- |
| `table_2.ipynb` | Table 2 |
| `fig_2_3.ipynb` | Figs 2 and 3, Tables S3A and S3B |
| `fig_3_adi.py` | ADI histograms against the ORIG training set (MFP and MOE), used by Fig 3 |
| `fig_4.ipynb` | Fig 4, Tables S4 and S5 |
| `table_3_fig_5.ipynb` | Table 3, Fig 5, Tables S7 and S8 |
| `fig_6.ipynb` | Fig 6, Table S9 |
| `fig_7.ipynb` | Fig 7 (consistent false positives, Butina clusters, t-SNE) |
| `fig_8_table_4.ipynb` | Fig 8, Table 4, Table S10 |
| `fig_8_ED_bootstrap.py` | Fig 8 bootstrap intervals, Table S10, Fig S5 (`python fig_8_ED_bootstrap.py 2000`) |
| `paper_style.py` | Shared figure style (fonts, model colours) |

## Notebooks and scripts in this folder

| File | Role |
| --- | --- |
| `roc_type_plots.ipynb` | K-fold ROC-type plots and the "Prod Model Selection" step: ranks the k-fold configurations per dataset so the final configurations can be chosen. |
| `dataset_agreement.py` | Label agreement between the training datasets (Table S2); `--out` writes the pairwise CSV (`dataset_agreement_pairs.csv`, `dataset_agreement_output.txt`). |
| `recompute_adi.py` | Rewrites the `ADdist` column of existing prediction files (`--inplace` to overwrite `results/`). Run from the repo root. |
| `distance_distributions.py`, `dist_metrics.py` | ADI function (`calc_AD_kmean_dist_new`) and distance helpers, imported by the `run_*` scripts in `main/`. |
| `compound_diversity.py` (`compound_diversity.md`) | Compound diversity analysis, used by `fig_2_3.ipynb`; also runnable on its own, for example `python compound_diversity.py --nek NEK9 --assay inhibition --save`. |

## Not here

Exploratory notebooks (UMAP, UQ and ADI plotting, dataset EDA) and side experiments (SMOTEN) live in `exploratory/` on
the `akp_exploratory_scripts` branch, one folder per analysis with a `README.md`.
