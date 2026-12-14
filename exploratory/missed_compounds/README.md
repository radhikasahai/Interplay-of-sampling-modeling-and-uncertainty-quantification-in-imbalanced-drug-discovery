# missed-compounds: exploratory analysis

**Exploratory, supporting analysis for the UQ paper.** Only Fig 7 and Sec 4.5 (consistent false positives, `plots/fig_7.ipynb`) are in the paper; everything else here is background and case studies. Small test sets throughout, so all trends are descriptive and nothing is tested.

## What is in the paper and what is not

| In the paper (main) | Exploratory only (this folder) |
|---|---|
| Fig 7 and Sec 4.5: consistent false positives (FPs), NEK3 binding t-SNE, Tables E/F, mean ADI and Tanimoto distance of consistent FPs/FNs. Definition: **9 final models** (12 MFP production models minus the 3 GP_RBF), error in **at least 8 of 9** | Questions 1 to 8 below, the older 12-model numbers, the MOE vs MFP comparison, the picks/threshold analysis, the kNN baseline, the NEK5 weak-actives follow-up |

Numbers from the earlier **12-model definition (FP at >= 10 of 12, FN at >= 8 of 12) are superseded** by the 9-model / 8-of-9 numbers wherever both are given; the 12-model counts are kept only as comparison columns in `consistent_fn_fp.py` and where a script still uses 12 models (marked below). NEK3 binding is unchanged by the switch: the same 23 FPs, 14 / 8 / 1 in Butina 0.6 clusters 0 / 1 / 21.

## Setup and requirements

- Predictions: `paper_results/all_{RF,GP}_prod_{holdout,external}_preds.csv` on **current main** (after the inhibition retrain), column `prediction` (stored default 0.5 call). 24 models per NEK dataset; MFP follow-ups use the 12 MFP models, BRF and BRF_W are labelled UNDER.
- Training data: `datasets/ORIG/*_MFP_ORIG.csv` (git-ignored; create with `create_datasets.py` on main). External set: `datasets/0_external` (387 NanoBRET compounds, labels differ per NEK).
- Threshold-dependent scripts (`thr_maps.py`, `picks_thresholded.py`, `picks_combined_table.py`, `nek5_weak_actives.py`, and the BA/MCC rows of `moe_vs_mfp/*`) need `paper_results/{RF,GP}_kfold_thresholds.csv`, which are **not on main** (they live on branch `akp_threshold_analysis`). Without them `moe_vs_mfp_performance.py` and `moe_collapse_and_ed.py` run with the default rule only.
- Butina: Morgan radius 2, 2048 bits, distance = 1 - Tanimoto. ADI = stored `ADdist` (unclipped z-score Tanimoto-distance ADI, k = 7, each model relative to its own training set; higher = farther from training).
- Generated tables, PNGs and caches are git-ignored (see `.gitignore`); every script writes into this folder (or `--out-dir`). Run from this folder with the repo `.venv`.

## Questions, findings, scripts

### 1. Does one compound or series get missed by every model?
- **Found:** no. Almost no active is missed by all 24 models (0-1 per set) and none is caught by all; ORIG models rarely call anything active at 0.5. UNDER, BRF and SMOTE catch the most actives (UNDER/BRF recall about 0.82-0.94) but also make the most FPs. Holdout misses are 1-3 per dataset in different small clusters. External misses are new series: NEK9 inhibition (7 of 9 missed actives in one pyrazolo[3,4-d]pyrimidine chemotype without train neighbours) and the NEK2 binding actives the GP_M-SMOTE model misses. The kdb_3747-3775 series (29 compounds) is learned well.
- **Script:** `missed_compounds.py` (per-compound consensus, Butina 0.4 with 0.6 as sensitivity, heatmaps, grids). `python missed_compounds.py`; writes `tables/per_compound_calls_clusters.csv`, which `common_p.py` and later scripts read.
- **Caveats:** cluster assignment depends on the cutoff (Fig 7 uses 0.6); the "single series" statement is a trace against Butina clusters, not a test.

### 2. Do cluster "marks" (clusters with >= 2 actives) explain model calls?
- **Found:** marked compounds are called active more often, but similarity to the nearest train active explains most of it; on the external set the mark adds nothing beyond similarity.
- **Script:** `marks_analysis.py`. **Caveat:** marks use evaluation labels, so this is descriptive.

### 3. Which metric selects the hand-picked best models, and under which decision rule?
- **Found:** no single metric explains the picks at the 0.5 default; recall and balanced accuracy come closest, and under the k-fold thresholds even more closely. Picks at 0.5 lean UNDER (10/17) and RF family (12/17); under the thresholds ORIG leads. Holdout picks transfer to NanoBRET at 0.5 and MCC, less under BA.
- **Scripts:** `picks_metrics.py` (12 MFP models, default call), `picks_thresholded.py` then `picks_combined_table.py` (BA/MCC thresholds; need the kfold threshold files), `thr_maps.py` (threshold-centred clustermaps, imported by the picks scripts).
- **Caveat:** thresholding is not in the paper draft, so this is background. The 0.5 NanoBRET picks were inferred from earlier comments.

### 4. Are model calls driven by similarity to training actives? Does a plain kNN do as well?
- **Found:** active calls track Tanimoto similarity to the nearest train active (AUROC 0.90-0.99). A Tanimoto kNN is close on holdout (AUC about 0.90-0.92 vs 0.94 for the picks) but behind on NanoBRET (0.70-0.72 vs 0.78). Model p tracks similarity only moderately (R2 about 0.3).
- **Script:** `knn_baseline.py`. **Caveat:** no paper states this exact claim for classifiers; closest support is Sheridan 2004 (doi 10.1021/ci049782w) and 2012 (doi 10.1021/ci300004n).

### 5. MOE vs MFP
- **Found:** MOE ROC-AUC is lower by about 0.07 (holdout -0.065, external -0.076, k-fold CV -0.084); MOE features separate classes less well, and MOE models only weakly track MOE-space distance. The holdout-to-external AUC collapse is the same for MOE and MFP (0.164 vs 0.153, paired difference +0.011, CI -0.017 to +0.039). MOE is not better at error detection (SD ED-AUROC -0.03); the apparent ADI advantage comes from MFP ADI being more inverted.
- **Scripts (in `moe_vs_mfp/`, run in this order):** `moe_vs_mfp_performance.py` (writes `perf_prod_models_long.csv`), `moe_space_similarity.py`, `moe_fp_series.py` (needs `tables/consistent_FP_combined.csv` from `consistent_fn_fp.py`), `moe_collapse_and_ed.py` (reads the performance table).
- **Caveat:** the older longer write-up was deleted; BA/MCC rows appear only when the kfold threshold files are present.

### 6. What do the consistent false positives look like? (the paper's Fig 7 / Sec 4.5)
- **Definition (paper):** true inactive called active (stored default call) by >= 8 of the 9 final models. External counts: NEK2 binding 9, NEK3 binding 23, NEK5 binding 13, NEK9 binding 1, NEK2 inhibition 0, NEK9 inhibition 0; holdout 3 across datasets.
- **Found:** FPs sit **inside** the applicability domain, so ADI does not flag them (mean ADI -1.52 NEK2 binding, -0.85 NEK3, -0.92 NEK5). Their mean Tanimoto distance to the nearest train active is 0.24 / 0.24 / 0.31, against 0.65 / 0.63 / 0.65 for the other external inactives (range 0.62-0.71 across all six datasets). They belong to series whose train neighbours are mostly active while the external set holds many weak or inactive analogues; the NEK3 FPs form 3 Butina 0.6 clusters (14 / 8 / 1). Two NEK3 FPs at distance 0 are stereoisomers of train actives, so their labels are worth checking.
- **Script:** `consistent_fn_fp.py` (replaces `fp_all_datasets.py`, `consistent_fn.py` and the one-off ADI/distance tables). `python consistent_fn_fp.py [--k 8] [--out-dir DIR]`. Writes per dataset x split: consistent FP and FN n, mean ADI (stored `ADdist` averaged over the 9 models), mean distance to the nearest ORIG train active, the other-inactives comparison (distance to nearest train active and train inactive), plus 12-model comparison columns.
- **Fig 7 itself:** `plots/fig_7.ipynb` on main (pool train + holdout + external, label-free Butina 0.6, joint t-SNE). The notebook already uses the 9 final models at >= 8 of 9; `make_fig7(cfg)` runs any dataset (one config change, or the all-datasets cell) and section 8 gives the same FP/FN ADI and distance table as `consistent_fn_fp.py`.
- **Caveats:** the NEK9 inhibition label definition is unresolved; n < 3 cells are flagged in the output.

### 7. Are the consistent false negatives the mirror image?
- **Found:** no core set; counts rise smoothly with the agreement threshold. Missed actives are farther from train actives than FPs (FN Tanimoto distance about 0.64-0.78 vs about 0.24-0.31 for FPs), and the ADI sign flips by class (mean ADI of external FNs is positive: NEK2 binding 0.68, NEK5 1.42, NEK9 inhibition 1.44). External FN counts at 8 of 9: NEK2 binding 4, NEK5 binding 3, NEK9 inhibition 10. By model group (external, fraction of actives missed on average): ORIG models (RF, RF_W, GP_M) 0.80-1.00, SMOTE (RF, GP_M) 0.48-0.97, UNDER (RF, GP_M, BRF, BRF_W) 0.01-0.49 across the six datasets; all 9 models 0.41-0.71.
- **Script:** `consistent_fn_fp.py` (same run as question 6). Three outputs added at 9 models, all written to the (git-ignored) `--out-dir`:
  - `fn_vs_fp_matched_threshold.csv`: for k = 5..9 of 9, consistent FN and FP counts per dataset and split with mean Tanimoto similarity, ADI and distance to the nearest train active for each class, and their FN minus FP differences (only filled when both classes are non-empty; `flag_n_lt_3` marks small n).
  - `fraction_of_actives_missed_by_group.csv`: fraction of true actives called inactive, averaged over the models of each group (ORIG = RF, RF_W, GP_M; UNDER = RF, GP_M, BRF, BRF_W; SMOTE = RF, GP_M; plus all 9), per dataset and split.
  - `histogram_models_missing_each_active.csv`: for each dataset and split, how many actives are missed by 0, 1, ..., 9 models (all 9 and by group); counts only, no SMILES.
- **Caveat:** small n; the sentence "missed actives cluster in a few chemotypes (data not shown)" has not been re-checked at 8 of 9.

### 8. NEK5 weak actives: why do the NEK5 FPs score so high?
- **Found (9 final MFP models at >= 8 of 9):** 17 NEK5 binding external inactives are called active at both the BA and MCC thresholds (13 of them also at the default 0.5), and 74 more at the BA threshold only (the MCC set is a subset of the BA set). They are mostly 2-anilino-pyrimidine series whose nearest train neighbours are almost all active and whose external pIC50 is weak (BA set: median 5.05, all below the 6 cutoff; 36 of 91 are censored below the assay limit). Close external pyrazolopyridazine analogues are potent, consistent with the models following real SAR rather than failing. Using the older 12 models at >= 10/12 gave 18 at both thresholds (13 at 0.5) and 73 BA-only, so the conclusion is unchanged.
- **Script:** `nek5_weak_actives.py` (merges the five earlier nek5_* scripts; the marked-clustermap, shared-18 and shared-13-neighbour variants were dropped as superseded). Needs the kfold threshold files.

### 9. Are the consistent FPs one chemotype or several? (scaffold / MCS / fingerprint clustering)
- **Scripts:** `fp_scaffold_analysis.py` (NEK3 binding) and `fp_scaffold_generic.py DATASET` (any dataset, e.g. `NEK2_binding`), restored from commit `e340edf` with only the data-loading changed: the FP set and the pooled Butina 0.6 clusters now come from `consistent_fn_fp.consistent_fp_table`, which uses the 9 final models at >= 8 of 9. No training; read-only. Each prints SMARTS/SMILES to stdout, so redirect it (`python fp_scaffold_generic.py NEK2_binding > run.txt`). Outputs go to `fp_scaffold_analysis_out/<dataset>/` (git-ignored, created by the script): Murcko scaffolds per cluster, pairwise MCS-fraction and Tanimoto matrices, silhouette / ARI by k, within / between-cluster similarity, per-cluster MCS, clustermaps and a grid image. The pairwise MCS takes about 0.5-2 min per dataset. The old 0.4 sub-cluster annotation is not recomputed (set to -1).
- **NEK3 binding:** the 23 consistent FPs fall in 3 Butina 0.6 clusters (14 / 8 / 1). Average-linkage clustering cut at k = 3 reproduces them exactly (ARI 1.0) for both the MCS-fraction and the Morgan-Tanimoto matrices, and k = 3 has the highest silhouette in both (0.71 for MCS, 0.52 for Tanimoto). There are 13 exact Murcko scaffolds (11 generic), none shared between clusters.
- **NEK2 binding:** the 9 FPs are all in one Butina cluster, with 8 exact Murcko scaffolds.
- **NEK5 binding:** the 13 FPs are in 2 clusters (9 and 4); k = 2 matches them (ARI 1.00) for both matrices.
- **Provenance:** these were first computed with the 12 models (>= 10 of 12); the FP sets and cluster splits were verified identical at the 9 final models (>= 8 of 9), and the numbers above are from the 9-model rerun.

### 10. Which compounds do the 9 final models call positive or negative? (clustered heatmap)
- **Script:** `prediction_heatmap.py [DATASET]` (default `NEK2_binding`): `../../.venv/bin/python prediction_heatmap.py`. Compounds x 9 final MFP models at each model's stored default call, rows and columns clustered (Hamming, average linkage), with side bars for the true label and consistent FP / FN (>= 8 of 9). External and holdout PNGs (300 dpi) go to `call_heatmaps/` (git-ignored). No ids or SMILES are drawn. Exploratory only.

## Removed in the missed_compounds cleanup

Deleted as superseded by Fig 7 / `consistent_fn_fp.py`, or as exploratory dead ends (all remain in git history): the Fig 7 prototypes and embedding variants (`fig7_*`, `umap_nek3_fp.py`), `fp_series_checks.py`, `cluster_first.py`, the FP chemotype and pooled scripts (`fp_chemotypes.py`, `fp_pooled.py`; the scaffold scripts were later restored, see question 9), `mfp_focus.py`, `full_clustermaps.py`, `clustermaps_p.py`, the other nek5_* scripts, the old `consistent_fn.py` and `fp_all_datasets.py`, `CLEANUP_PLAN.md`, `SUMMARY.md` (merged into this file), the committed result `.md` files under `umap_fp/` and the old copy of the Fig 7 notebook there. Two results from the deleted scripts are worth knowing, both at the older 12-model definition:
- **FP chemotypes:** the 44 unique external FPs fall into 6 series (Tanimoto 0.6, average linkage); they are not absent from ORIG (FPs are closer to ORIG than typical external compounds, mean max-Tanimoto 0.75 vs 0.56) but the series are sampled differently (30% of the external set vs 2.3% of ORIG train rows, with mostly active ORIG members).
- **Cluster-first analysis:** with clusters defined without using FPs (Butina on pooled train + holdout + external), the consensus FPs lie in clusters shared with ORIG, whereas consensus FNs lie almost entirely in external-only clusters (novel chemotypes). Of 31 clusters with ORIG members and >= 3 external members (0.4), 7 are label-shift clusters, 9 are threshold-driven, 1 is a model miss and 14 show no mismatch.

## Run order

`missed_compounds` -> `marks_analysis`, `picks_metrics`, `knn_baseline`, `consistent_fn_fp` -> `fp_scaffold_analysis`, `fp_scaffold_generic` -> (kfold thresholds available) `thr_maps`, `picks_thresholded`, `picks_combined_table`, `nek5_weak_actives` -> `moe_vs_mfp/{moe_vs_mfp_performance, moe_space_similarity, moe_fp_series, moe_collapse_and_ed}`. Last verified against current main data; see the pull request for what ran.

Older scripts and results removed from this folder can be read from the archive tag: `git show archive/akp_missed_compounds_analysis:<path>`.
