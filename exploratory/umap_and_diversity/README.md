# UMAP, compound diversity and molecule views

Chemical-space exploration of the training, holdout and external sets, done before the paper's ADI-based figures.
None of it is in the paper. Notebooks have their outputs stripped and have **not been rerun** since the move
(the `plots/` helpers they import are unchanged).

| File | What it looks at |
| --- | --- |
| `heatmap_umap.ipynb` | Nearest-neighbour Tanimoto distance distributions, correlation matrices of train/test fingerprints, and 2D projections based on MCS and Tanimoto distance per dataset. |
| `umap_cluster.ipynb`, `umap_cluster.py` | UMAP of the NEK compounds with the external set embedded and coloured by prediction type (TP, FP, FN, TN) for chosen models; `umap_cluster.py` holds the plotting helper and, run as a script, writes one figure per NEK and model to `outputs/`. |
| `visualize_mols.ipynb` | Holdout and external compounds by ADdist bucket on a UMAP of the external set, plus Murcko scaffolds. |
| `Compound_Diversity_Example.ipynb` | A worked example of the `plots/compound_diversity.py` module (documented in `plots/compound_diversity.md`) on NEK9 inhibition: nearest-neighbour distributions, a 4-panel UMAP, coverage and alignment metrics. |

The notebooks import `compound_diversity`, `dist_metrics` and `distance_distributions` from `plots/` (the path is set
to `../../plots` in each notebook). Run them from this folder. The `compound_diversity` module stays in `plots/`
because the paper notebook `fig_2_3.ipynb` uses it.

Inhibition-dataset results in these notebooks predate the 2026-11-18 retrain (PR 38).
