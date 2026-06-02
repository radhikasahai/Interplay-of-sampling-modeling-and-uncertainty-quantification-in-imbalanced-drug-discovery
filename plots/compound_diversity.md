# compound_diversity.py

Module for compound diversity analysis of NEK datasets. Converted from
`Compound_Diversity_Analysis.ipynb`. No AMPL dependency.

## Public API

| Function | Description |
|---|---|
| `load_combined_dataset(nek, assay, datasets_root, include_external)` | Loads & merges SMOTE MOE+MFP datasets, adds UNDER indicator, assigns `subset='smote'` for synthetic compounds, optionally appends external nanobret hold-out data with on-the-fly ECFP generation |
| `ecfp_array(df)` | Extracts ECFP columns (`ecfp2_2048_0` … `ecfp2_2048_2047`) as a numpy array |
| `fit_nn_jaccard(X, n_neighbors)` | Builds a sklearn kNN index with Jaccard distance for binary ECFP arrays |
| `plot_panel_A_umap_train_test(...)` | UMAP panel A: train + test set; fits mapper and returns it for reuse |
| `plot_panel_B_umap_train_smote(...)` | UMAP panel B: train + SMOTE positives; reuses mapper from panel A |
| `plot_panel_C_umap_undersampled(...)` | UMAP panel C: undersampled training set with an independent UMAP fit |
| `plot_panel_D_umap_external(...)` | UMAP panel D: train + external hold-out; reuses mapper from panel A |
| `plot_umap_panels(nek, assay, df, ...)` | Orchestrates the full 4-panel UMAP figure; returns `(fig, axes, df_with_umap_coords)` |
| `compute_coverage_and_alignment_metrics(...)` | Nearest-neighbour coverage and class-alignment metrics in ECFP/Jaccard space |
| `plot_pos_dist_histograms(metrics, ...)` | Histogram: test/external distance to nearest real vs real+SMOTE positive |
| `plot_nn_dist_histograms(metrics, ...)` | Histogram: train–train, test–train, and external–train NN distances |
| `plot_delta_histograms(metrics, ...)` | Histogram: class-alignment delta (d_neg − d_pos) for real vs SMOTE actives |
| `plot_dataset_supervenn(datasets_root, ...)` | Supervenn diagram showing SMILES overlap across all NEK/assay datasets |
| `run_diversity_analysis(nek, assay, ...)` | Runs the full pipeline (load → UMAP → metrics → plots) and optionally saves PNGs |

## Data dependencies

- `datasets/SMOTE/{NEK}_{assay}_MOE_SMOTE.csv` and `…_MFP_SMOTE.csv` — primary input
- `datasets/UNDER/{NEK}_{assay}_MFP_UNDER.csv` — for undersampled indicator
- `datasets/ORIG/{NEK}_{assay}_MOE_Orig.csv` — used by supervenn
- `datasets/0_external/nanobret_multitask.csv` and `…_with_moe_descriptors.csv` — optional external hold-out

Generate the SMOTE/UNDER/ORIG datasets first by running `main/create_datasets.py`.

## Command-line usage

```bash
# Single NEK/assay analysis
python compound_diversity.py --nek NEK9 --assay inhibition --datasets_root ../datasets

# Without external hold-out data
python compound_diversity.py --nek NEK9 --assay inhibition --datasets_root ../datasets --no_external

# Supervenn overlap diagram across all datasets
python compound_diversity.py --supervenn --datasets_root ../datasets

# Save figures to a directory
python compound_diversity.py --nek NEK9 --assay inhibition --datasets_root ../datasets --save_dir ../paper_results
```

## Dependencies

`dist_metrics`, `distance_distributions` (local), `rdkit`, `sklearn`, `umap-learn`, `supervenn`, `seaborn`, `matplotlib`, `numpy`, `pandas`
