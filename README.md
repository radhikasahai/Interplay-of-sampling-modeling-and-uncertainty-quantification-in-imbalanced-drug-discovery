# ATOM_2026v1

1. Create the environment by running: 
```conda env create -f environment.yml```
2. 

## Figure 7: consistent false positives (NEK3 binding external set)

Notebook: `plots/paper_plots/fig_7.ipynb` (run from `plots/paper_plots/`; all settings are in the config cell at the top, section names below refer to the notebook headings).

1. **Pool** the compounds of one assay dataset: ORIG train + ORIG holdout (`subset == 'test'` in `datasets/ORIG/<dataset>_MFP_ORIG.csv`) + the external compounds of that dataset (from the stored production predictions). For NEK3 binding this is 1123 + 281 + 387 = 1791 compounds.
2. **Butina clustering, Tanimoto distance cutoff 0.6**, label-free (no activity labels), Morgan radius 2, 2048 bits, RDKit `Butina.ClusterData` on the pooled set.
3. **Joint t-SNE** (scikit-learn, precomputed Tanimoto distance, perplexity 30, `random_state` 42, random init) of ORIG train + external compounds (holdout compounds are clustered but not embedded; set `EMBED_HOLDOUT = True` to embed them too).
4. **Consistent false positives**: external true inactives called active by at least 10 of the 12 MFP production models at the stored default call (`prediction` column of `paper_results/all_{RF,GP}_prod_external_preds.csv`; BRF and BRF_W count as UNDER models). NEK3 binding gives 23 FPs in Butina clusters 0 / 1 / 21 (14 / 8 / 1).
5. **Plot** (two square panels, 6.5 in wide, 300 dpi, paper style cell copied from `fig_6.ipynb`): A = every embedded compound coloured by its Butina cluster (clusters with fewer than 3 members grey), consistent FPs outlined in black; B = zoom on the FP-containing clusters with class colours (consistent FP, ORIG train active / inactive, external active / inactive), one marker shape per FP cluster. The FP-containing clusters (up to `MAX_FP_CLUSTERS`, ranked by FP count) get fixed light colours from `FP_CLUSTER_COLOURS`; all other clusters use a shuffled, 20% darkened Spectral scale (`COLOUR_SEED` = 3809, `DARKEN`). Legend positions are chosen automatically (`LEGEND_LOC_A`, `LEGEND_LOC_B` = `'auto'`).
6. **Tables E and F**: Table E is the composition of each FP-containing cluster (train / external actives and inactives, FPs, holdout members that are not embedded). Table F is the fingerprint distance (1 - Tanimoto) of the FPs, the other external inactives and the external actives to their nearest ORIG train active, and the same distance in the t-SNE map.
7. **`make_fig7(cfg)`**: runs steps 1-6 for one dataset from the config; for another dataset change `DATASET` (for example `make_fig7(dict(CFG, DATASET='NEK5_binding', OUT_DIR='paper_figs/other/'))`). A dataset without consistent FPs gets panel A and a note in panel B.
8. **Consistent errors** (last section): mean ADI and mean Tanimoto distance (1 - Tanimoto similarity, Morgan r2 2048, to the nearest real ORIG train active; the mean similarity is shown as an extra column) of the consistent FPs or FNs at `K_MODELS` of the 12 MFP models. `ERROR_TYPE = 'FP'` (true inactives called active) or `'FN'` (true actives called inactive), `K_MODELS` (default 8), `SUMMARY_DATASETS` (default all six datasets) and `SUMMARY_SPLITS` (default external and holdout). A check cell asserts that K = 10 FP gives the 23 NEK3 binding external FPs and that K = 8 FN gives n = 24 / 17 and distance 0.63 / 0.59 for NEK2 binding / NEK9 inhibition external.

Config names: `DATASET`, `BUTINA_CUTOFF` (0.6), `TSNE` (perplexity 30, `random_state` 42), `FP_FEATURE` ('MFP'), `FP_MIN_MODELS` (10), `COLOUR_SEED` (3809), `CLASS_COLOURS`, `FP_CLUSTER_COLOURS`, `FIG_SIZE`, `DPI`, `OUT_DIR`, `ERROR_TYPE`, `K_MODELS`.

Prerequisites:
- `datasets/ORIG/<dataset>_MFP_ORIG.csv` is git-ignored; generate it locally first with `main/create_datasets.py` (see `main/README.md`).
- The ADI numbers (last section) need the recomputed `ADdist` columns in `paper_results/all_{RF,GP}_prod_{external,holdout}_preds.csv`; these come from `plots/recompute_adi.py` and are only on this branch family (not on `main`). Steps 1-6 do not use `ADdist`.
- Python packages: RDKit, scikit-learn, SciPy, pandas, matplotlib, Jupyter (the repo environment).

Outputs written to `OUT_DIR` (default `paper_figs/`, not committed; the figures are added separately): `fig_7_<assay>_<NEK>.png` (for example `fig_7_binding_NEK3.png`), `fig_7_table_E_<dataset>.csv` / `.png`, `fig_7_table_F_<dataset>.csv` / `.png`, `fig_7_pooled_clusters_<dataset>.csv` (pooled compounds with cluster id and FP flag), `fig_7_consistent_<ERROR_TYPE>_K<K>_ADI_distance.csv`.
