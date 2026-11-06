# plots

Analysis scripts and notebooks. Which script or notebook makes each paper figure and table is mapped in the top-level
`README.md`; run notebooks from their own folder.

## paper_plots/

The notebooks and script that make the paper figures and tables: `table_2.ipynb`, `fig_2_3.ipynb`, `fig_4.ipynb`,
`table_3_fig_5.ipynb`, `fig_6.ipynb`, `fig_7.ipynb`, `fig_8_table_4.ipynb` and `fig_8_ED_bootstrap.py`. PNGs are
written to `paper_figs/`.

## Scripts

| Script | Role |
| --- | --- |
| `dataset_agreement.py` | Label agreement between datasets (Table S2) |
| `recompute_adi.py` | Rewrite `ADdist` in existing prediction files (`--inplace` to overwrite `results/`) |
| `distance_distributions.py`, `dist_metrics.py` | ADI and distance helpers imported by `main/` |
| `compound_diversity.py` (`compound_diversity.md`) | Compound diversity analysis |
| `umap_cluster.py` | UMAP helper for `umap_cluster.ipynb` |

## Exploratory notebooks (not the source of a paper figure or table)

`Compound_Diversity_Example`, `UQ_plots_external`, `UQ_plots_external_rs`, `UQ_plots_jp`, `ad_dist_tani_kde`,
`dataset_eda`, `error_detection_auc`, `explore_uq`, `heatmap_umap`, `metric_histogram`, `roc_type_plots`,
`umap_cluster`, `uq_active_inactives`, `violin_plots`, `visualize_mols`. `roc_type_plots.ipynb` is also used for
choosing which configurations to carry forward after k-fold. Notes: `plots.md`, `dirichlet_gp.md`,
`uq_discussions_chatgpt.md`.
