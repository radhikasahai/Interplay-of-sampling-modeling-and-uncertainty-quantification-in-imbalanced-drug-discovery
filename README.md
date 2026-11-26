# ATOM_2026v1

Random forest (RF) and Gaussian process (GP) classifiers for NEK2, NEK3, NEK5 and NEK9 binding and NEK2 and NEK9
inhibition data, with uncertainty quantification (UQ) evaluated on a holdout set and on the external NanoBRET set.
This README covers how to rerun the pipeline and which script or notebook produces each figure and table.
Per-folder detail is in `main/README.md`, `datasets/README.md`, `plots/README.md`, `paper_results/README.md`,
`models/README.md` and `tests/README.md`.

## Layout

| Folder | Holds |
| --- | --- |
| `datasets/` | Input data (`0_original_data/`, `0_external/`) and the dataset files the pipeline generates |
| `main/` | Dataset creation, k-fold, production and external scripts |
| `plots/` | Analysis scripts and notebooks; `plots/paper_plots/` has the paper figures and tables |
| `paper_results/` | Committed result CSVs behind the paper (the final run) |
| `models/` | Pickled models written by the training scripts (not committed) |
| `tests/` | Tests for the applicability-domain index |

`results/`, `models/`, `*.csv` outside `datasets/0_original_data/` and `paper_results/`, `*.pkl` and `*.json` are
gitignored, so a rerun writes to `results/` and does not touch the committed `paper_results/`.

## Environment

Use the repo's own `.venv` (Python 3.10; it is gitignored), not another environment:

```bash
source .venv/bin/activate
```

`environment.yml` lists the dependencies (numpy, pandas, scikit-learn, imbalanced-learn 0.14.1, gpytorch 1.15.2,
rdkit, pytorch, umap-learn, jupyterlab, and so on). The `main/` scripts import each other and the scripts in
`plots/paper_plots/` and the notebooks use relative paths, so run each from its own folder as shown below.

## Running the pipeline

Run the steps in order. Every `run_*` script takes `--test` (a small grid, writing to `models_test/` and
`results_test/`) plus `--neks` and `--feats` to restrict the run; `--help` lists everything.

### 1. Build the datasets (`main/create_datasets.py`)

```bash
cd main
python create_datasets.py
```

Reads `datasets/0_original_data/{NEK}_orig_with_MOE_descriptors.csv`. Removes duplicates, builds MFP features
(radius 2, 2048 bits), makes the 80/20 train/holdout split, scales MOE features, and writes the SMOTE and UNDER
resampled sets. Writes `datasets/1_deduplicated/`, `2_pickled_scalers/`, `3_scaled/`, `ORIG/`, `SMOTE/` and
`UNDER/`. The holdout compounds are meant to be the same in all three sampling strategies.

`main/fix_pkis_conversion.py` is a one-off correction of the GSK_PKIS % inhibition values in the NEK2 and NEK9
inhibition data (see its docstring); it is not part of a fresh build.

### 2. External (NanoBRET) features

```bash
cd datasets/0_external
python prep_external.py
```

Needs step 1 (it reads `../1_deduplicated/` and `../2_pickled_scalers/`) and writes
`{NEK}_{MFP,MOE}_external.csv` next to the NanoBRET input. MOE external files exist for the binding NEKs only.

### 3. K-fold cross-validation (`main/run_RF_kfold.py`, `main/run_GP_kfold.py`)

```bash
cd main
python run_RF_kfold.py
python run_GP_kfold.py
```

Repeated stratified 5-fold cross-validation (10 repeats) on the 80% training partition for 6 datasets, MOE and MFP
features, ORIG/UNDER/SMOTE sampling, and the model specifications RF, RF-W, BRF, BRF-W (RF script) and GP-M, GP-RBF
(GP script). Writes `results/all_{RF,GP}_kfold_val_results.csv` (and `*_kfold_val_preds.csv`,
`*_kfold_oof_coverage.csv`). Pass `--iterations 0 1 2` to run a subset of repeats.

Runtime: GP takes about 6.5 h for the full grid. The RF run time is not recorded in the repo; each script prints
its elapsed time when it finishes.

Choose the configurations to carry forward from these results with `plots/paper_plots/fig_4.ipynb` and
`plots/roc_type_plots.ipynb`. The paper carries 9 MFP configurations forward to the final models.

### 4. Production (final) models (`main/run_prod_RF.py`, `main/run_prod_GP.py`)

```bash
cd main
python run_prod_RF.py
python run_prod_GP.py
```

Fits each configuration on the full 80% training partition and scores it on the training and holdout sets, with
uncertainty and the applicability-domain distance (`ADdist`). Pickles go to `models/` with a feature manifest next
to each one. Writes `results/all_{RF,GP}_prod_{train,holdout}_{results,preds}.csv` and per-model
`{NEK}_{feat}_{samp}_{model}_prod_{train,holdout}_preds.csv`.

The scripts default to the full k-fold grid. To match the paper's narrower final models, restrict them, for example
`python run_prod_GP.py --feats MFP --kernels GP_M` (the `--help` text for those options describes this). Keep
`--n-estimators` (RF) and `--n-samples` (GP) identical to the k-fold run.

### 5. External evaluation (`main/run_external_RF.py`, `main/run_external_GP.py`)

```bash
cd main
python run_external_RF.py
python run_external_GP.py
```

Loads the pickles from step 4 (it stops if a model's feature manifest is missing or does not match; pass
`--skip-manifest-check` to override) and scores the NanoBRET compounds. Defaults are MFP features, and GP-M only for
the GP. Writes `results/all_{RF,GP}_prod_external_{results,preds}.csv` and per-model `*_prod_external_preds.csv`.

### 6. Plots and tables (`plots/`)

Run the notebooks in `plots/paper_plots/` (see Notebooks below), plus these two scripts:

```bash
python plots/dataset_agreement.py --out plots/dataset_agreement_pairs.csv   # Table S2, from the repo root
cd plots/paper_plots && python fig_8_ED_bootstrap.py 2000                  # Fig 8 bootstrap, Table S10, Fig S5
```

`fig_8_ED_bootstrap.py` takes the number of bootstrap resamples as its optional argument (default 2000).
`dataset_agreement.py` reads `datasets/1_deduplicated/`, so it needs step 1.

## Supporting scripts

- `plots/recompute_adi.py` rewrites the `ADdist` column of existing prediction files, so the ADI can be recomputed
  without retraining. It writes to `results_adi_recomputed/` by default; `--inplace` overwrites `results/`.
  Run from the repo root: `python plots/recompute_adi.py`. The prod scripts above already compute the same ADI
  (self-excluded for training compounds), so it is only needed to patch older prediction files.
- `plots/distance_distributions.py` holds the ADI function (`calc_AD_kmean_dist_new`, k = 7, Euclidean) imported by the
  `run_*` scripts, and `plots/dist_metrics.py` holds distance helpers.
- `plots/compound_diversity.py` (see `plots/compound_diversity.md`) is the diversity analysis, for example
  `python compound_diversity.py --nek NEK9 --assay inhibition --save` from `plots/`.
- `plots/umap_cluster.py` is the UMAP helper imported by `plots/umap_cluster.ipynb`.
- `main/check_test_sets.py` prints whether any holdout compound also appears in the training set, per dataset and
  sampling strategy (run it from `main/`).
- `tests/test_adi.py` checks the ADI function against a plain-loop reference. From the repo root:

  ```bash
  python -m pytest tests/test_adi.py
  ```

## Where the outputs land

| Location | Written by | Committed |
| --- | --- | --- |
| `datasets/{1_deduplicated,2_pickled_scalers,3_scaled,ORIG,SMOTE,UNDER}/`, `datasets/0_external/*_external.csv` | steps 1 and 2 | no (CSVs are gitignored) |
| `models/` | steps 3 and 4 | no |
| `results/` | steps 3 to 5 | no |
| `results_test/`, `models_test/` | `--test` runs | no |
| `paper_results/` | the final run's `all_*` CSVs | yes |
| `plots/paper_plots/paper_figs/*.png` | the paper notebooks | yes |
| table CSVs (`plots/paper_plots/table_*.csv`, `paper_figs/table_S*.csv`) | the paper notebooks | no (gitignored); only `plots/dataset_agreement_pairs.csv` is tracked |

The paper notebooks and `fig_8_ED_bootstrap.py` read the committed aggregates in `paper_results/` (`fig_6` selects
each model's rows from `all_{RF,GP}_prod_{holdout,external}_preds.csv`), so after a rerun `paper_results/` has to be
updated from `results/` for figures and committed numbers to change. Fig 3 and Fig S1 read `datasets/`, which is
gitignored: rebuild it before rerunning those cells.

The paper figures' colours and legend order are defined in `plots/paper_plots/paper_style.py` (Fig 7 panel A keeps its
own Butina cluster colours).

## Notebooks

The paper notebooks are in `plots/paper_plots/`; each is named for the figures and tables it makes.

| Notebook | Makes |
| --- | --- |
| `table_2.ipynb` | Table 2 |
| `fig_2_3.ipynb` | Figs 2 and 3, Tables S3A and S3B |
| `fig_4.ipynb` | Fig 4, Tables S4 and S5 |
| `table_3_fig_5.ipynb` | Table 3, Fig 5, Tables S6 and S7 |
| `fig_6.ipynb` | Fig 6, Table S8 |
| `fig_7.ipynb` | Fig 7 (consistent false positives, Butina clusters and t-SNE); see "Figure 7" below |
| `fig_8_table_4.ipynb` | Fig 8, Table 4, Table S9 |

The notebooks in `plots/` itself (`explore_uq.ipynb`, `UQ_plots_*.ipynb`, `error_detection_auc.ipynb`,
`roc_type_plots.ipynb`, `umap_cluster.ipynb`, and similar) are exploratory and are not the source of any paper
figure or table; `plots/README.md` lists them. `datasets/compare.ipynb` and `main/MFP_SMOTE_SMOTEN_rounding.ipynb`
are one-off checks.

Run a notebook from its own folder, for example:

```bash
cd plots/paper_plots
jupyter nbconvert --to notebook --execute --inplace fig_4.ipynb
```

## Figures

All paper figures are written to `plots/paper_plots/paper_figs/`.

| Figure | File(s) | Made by |
| --- | --- | --- |
| Fig 2, dataset overlap | `fig_2_dataset_overlap.png` | `fig_2_3.ipynb` |
| Fig 3 per dataset, ADI histograms (nearest-neighbor Tanimoto histograms are Fig S1, `fig_S1_nn_tanimoto_*.png`) | `fig_3_{binding,inhibition}_{NEK}.png` | `fig_2_3.ipynb` |
| Fig 3 in the paper, NEK5 binding histogram with the median table | `fig_3_adi_NEK5_binding_with_table.png` | `fig_2_3.ipynb` (last cell) |
| Fig 4, k-fold ROC | `fig_4_kfold_roc.png` | `fig_4.ipynb` |
| Fig 5, final-model metric bars | `fig_5_bars_*.png` (`NEK2_combined` plus one per dataset) | `table_3_fig_5.ipynb` |
| Fig 6, UQ scatter | `fig_6_UQscatter_{dataset}.png` | `fig_6.ipynb` |
| Fig 7, consistent false positives (t-SNE) | `fig_7_<assay>_<NEK>.png` | `fig_7.ipynb` |
| Fig 8, error-detection ROC (NEK5 binding in the paper, other datasets in the SI) | `fig_8_{dataset}_ED_ROC_combined.png` | `fig_8_table_4.ipynb` |
| Fig 8, pooled ED ROC with bootstrap bands | `fig_8_pooled_ED_ROC_bootstrap.png` | `fig_8_ED_bootstrap.py` |
| Fig 8, pooled ED-AUROC forest plot | `fig_8_pooled_ED_AUROC_forest.png` | `fig_8_ED_bootstrap.py` |
| Fig S5, per-dataset ED-AUROC forest plot | `fig_S5_per_dataset_ED_AUROC_forest.png` | `fig_8_ED_bootstrap.py` |

## Tables

| Table | File | Made by |
| --- | --- | --- |
| Table 2, dataset sizes and active ratios | `plots/paper_plots/table_2_NEK_ratios{,_holdout,_external}.csv` | `table_2.ipynb` |
| Table 3, final-model results | `plots/paper_plots/table_3_all_final_results.csv`, `table_3_metrics_all_final_mean.csv` | `table_3_fig_5.ipynb` |
| Table 4, ED-AUROC | `plots/paper_plots/table_4_ED_AUROC_all.csv`, `table_4_ED_AUROC_mean_over_NEKs.csv` | `fig_8_table_4.ipynb` |
| Table S2, label agreement | `plots/dataset_agreement_pairs.csv` | `plots/dataset_agreement.py` |
| Tables S3A and S3B, nearest-neighbor distances | `paper_figs/table_S3A_nn_tanimoto_medians.csv`, `table_S3B_nn_actives_{summary,per_compound}.csv` | `fig_2_3.ipynb` |
| Table S4, k-fold per dataset | `paper_figs/table_S4_kfold_per_dataset.csv` | `fig_4.ipynb` |
| Table S5, k-fold pooled | `paper_figs/table_S5_kfold_pooled.csv` | `fig_4.ipynb` |
| Table S6, final models per dataset | `paper_figs/table_S6_final_per_dataset.csv` | `table_3_fig_5.ipynb` |
| Table S7, final models, binding vs inhibition | `plots/paper_plots/table_S7_final_binding_vs_inhibition.csv` | `table_3_fig_5.ipynb` |
| Table S8, uncertainty per dataset | `paper_figs/table_S8_uncertainty_per_dataset.csv` | `fig_6.ipynb` |
| Table S9, ED-AUROC per dataset | `paper_figs/table_S9_ed_auroc_per_dataset.csv` | `fig_8_table_4.ipynb` |
| Table S10, ED-AUROC bootstrap intervals | `paper_figs/table_S10_per_dataset_ED_bootstrap.csv` | `fig_8_ED_bootstrap.py` |

(`paper_figs/` means `plots/paper_plots/paper_figs/`.) The Google Sheet "UQ Paper SI and Tables" is the source of
truth for the typeset tables.

## Figure 7: consistent false positives (NEK3 binding external set)

Notebook: `plots/paper_plots/fig_7.ipynb` (run from `plots/paper_plots/`; all settings are in the config cell at the top, section names below refer to the notebook headings).

1. **Pool** the compounds of one assay dataset: ORIG train + ORIG holdout (`subset == 'test'` in `datasets/ORIG/<dataset>_MFP_ORIG.csv`) + the external compounds of that dataset (from the stored production predictions). For NEK3 binding this is 1123 + 281 + 387 = 1791 compounds.
2. **Butina clustering, Tanimoto distance cutoff 0.6**, label-free (no activity labels), Morgan radius 2, 2048 bits, RDKit `Butina.ClusterData` on the pooled set.
3. **Joint t-SNE** (scikit-learn, precomputed Tanimoto distance, perplexity 30, `random_state` 42, random init) of ORIG train + external compounds (holdout compounds are clustered but not embedded; set `EMBED_HOLDOUT = True` to embed them too).
4. **Consistent false positives**: external true inactives called active by at least 8 of the 9 final MFP models (ORIG RF, RF-W, GP-M, BRF, BRF-W; SMOTE RF, GP-M; UNDER RF, GP-M) at the stored default call (`prediction` column of `paper_results/all_{RF,GP}_prod_external_preds.csv`; BRF and BRF_W count as UNDER models). NEK3 binding gives 23 FPs in Butina clusters 0 / 1 / 21 (14 / 8 / 1).
5. **Plot** (two square panels, 6.5 in wide, 300 dpi, paper style cell copied from `fig_6.ipynb`): A = every embedded compound coloured by its Butina cluster (clusters with fewer than 3 members grey), consistent FPs outlined in black; B = zoom on the FP-containing clusters with class colours (consistent FP, ORIG train active / inactive; every other external cluster member in white; `FIG7_CLASS_COLORS` in `paper_style.py`), one marker shape per FP cluster. The FP-containing clusters (up to `MAX_FP_CLUSTERS`, ranked by FP count) get fixed light colours from `FP_CLUSTER_COLOURS`; all other clusters use a shuffled, 20% darkened Spectral scale (`COLOUR_SEED` = 3809, `DARKEN`). Legend positions are chosen automatically (`LEGEND_LOC_A`, `LEGEND_LOC_B` = `'auto'`).
6. **Tables E and F**: Table E is the composition of each FP-containing cluster (train / external actives and inactives, FPs, holdout members that are not embedded). Table F is the fingerprint distance (1 - Tanimoto) of the FPs, the other external inactives and the external actives to their nearest ORIG train active, and the same distance in the t-SNE map.
7. **`make_fig7(cfg)`**: runs steps 1-6 for one dataset from the config; for another dataset change `DATASET` (for example `make_fig7(dict(CFG, DATASET='NEK5_binding', OUT_DIR='paper_figs/other/'))`). A dataset without consistent FPs gets panel A and a note in panel B.
8. **Consistent errors** (last section): mean ADI and mean Tanimoto distance (1 - Tanimoto similarity, Morgan r2 2048, to the nearest real ORIG train active; the mean similarity is shown as an extra column) of the consistent FPs or FNs at `K_MODELS` of the 9 final MFP models. `ERROR_TYPE = 'FP'` (true inactives called active) or `'FN'` (true actives called inactive), `K_MODELS` (default 8), `SUMMARY_DATASETS` (default all six datasets) and `SUMMARY_SPLITS` (default external and holdout). A check cell asserts that K = 8 FP gives the 23 NEK3 binding external FPs and that K = 8 FN gives n = 4 / 10 and distance 0.67 / 0.64 for NEK2 binding / NEK9 inhibition external.

Config names: `DATASET`, `BUTINA_CUTOFF` (0.6), `TSNE` (perplexity 30, `random_state` 42), `FP_FEATURE` ('MFP'), `FP_MIN_MODELS` (10), `COLOUR_SEED` (3809), `CLASS_COLOURS`, `FP_CLUSTER_COLOURS`, `FIG_SIZE`, `DPI`, `OUT_DIR`, `ERROR_TYPE`, `K_MODELS`.

Prerequisites:
- `datasets/ORIG/<dataset>_MFP_ORIG.csv` is git-ignored; generate it locally first with `main/create_datasets.py` (see `main/README.md`).
- The ADI numbers (last section) need the recomputed `ADdist` columns in `paper_results/all_{RF,GP}_prod_{external,holdout}_preds.csv`; these come from `plots/recompute_adi.py`. Steps 1-6 do not use `ADdist`.
- Python packages: RDKit, scikit-learn, SciPy, pandas, matplotlib, Jupyter (the repo environment).

Outputs written to `OUT_DIR` (default `paper_figs/`, not committed; the figures are added separately): `fig_7_<assay>_<NEK>.png` (for example `fig_7_binding_NEK3.png`), `fig_7_table_E_<dataset>.csv` / `.png`, `fig_7_table_F_<dataset>.csv` / `.png`, `fig_7_pooled_clusters_<dataset>.csv` (pooled compounds with cluster id and FP flag), `fig_7_consistent_<ERROR_TYPE>_K<K>_ADI_distance.csv`.
