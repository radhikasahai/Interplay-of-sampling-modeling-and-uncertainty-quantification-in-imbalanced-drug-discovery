# Missed compounds: exploratory analysis summary

Status: **exploratory, not in the paper text**, except Fig 7 (see "Paper vs exploratory"). Work was done 2026-10-30 to 2026-11-05 in the thread "Find compounds all models miss". Setup unless noted: core predictions `paper_results/all_{RF,GP}_prod_{holdout,external}_preds.csv`, 24 models per NEK dataset (RF, RF_W, BRF, BRF_W, GP_M, GP_RBF x MFP/MOE x ORIG/UNDER/SMOTE as applicable), stored default call. BRF and BRF_W count as strategy UNDER, not ORIG. Where a statement is about "similarity" or "distance" it says which: Tanimoto distance = 1 - Tanimoto similarity.

## 1. Question: is there a compound (or series) that every model misses?
- **Method (early scripts, since deleted):** per-compound count of models calling it correctly; Butina clusters (Morgan r2, 2048 bits, 1 - Tanimoto; cutoff 0.4 primary, 0.6 as sensitivity) on train+test, with external compounds assigned to the nearest member's cluster if within the cutoff.
- **Found:** no active is missed by all 24 models. ORIG models call few positives at the default call, so they miss most actives; UNDER/BRF have the highest recall (0.82-0.94) but the most false positives. Holdout misses are not clustered. External misses are new series: NEK2 binding has one external series with no training analogue (GP_M-SMOTE misses 30 of 31 actives); NEK9 inhibition misses are mostly a pyrazolo[3,4-d]pyrimidine chemotype (SMDC_11912xx), 7 of 9, with no training analogue. The kdb_3747-3775 series (29 compounds) is easy and well learned.
- **Caveats:** cluster assignment depends on the cutoff; the 0.4 cutoff was later dropped for Fig 7 in favour of 0.6. The "single series" statement is a trace against Butina clusters, not a formal test.

## 2. Question: do cluster "marks" (clusters with >=2 actives) explain model calls?
- **Method (scripts and clustermap figures since deleted):** clustermaps of predicted probability by compound and model; marked compounds vs calls.
- **Found:** marked compounds are called active more often, but similarity to the nearest training active explains most of that; marks add little on the external set.
- **Caveat:** marks use evaluation labels, so this is descriptive, not a predictor.

## 3. Question: how do Amanda's hand-picked best models relate to thresholded metrics?
- **Method (`picks_metrics.py`):** the 26 picks tables (holdout, by metric and threshold).
- **Found:** no single metric explains the picks; recall and balanced accuracy are closest (partly circular). Picks at the 0.5 call lean UNDER/RF; thresholded picks lean ORIG.
- **Caveat:** thresholding is not part of this paper draft (decision 2026-10-26), so this is background only.

## 4. Question: are model calls driven by similarity to training actives?
- **Found:** active calls track Tanimoto similarity to the nearest training active (AUROC 0.90-0.99 across models); UNDER reaches further. There is no mathematical gap at Tanimoto distance 0.5.
- **Caveat:** no paper states this exact claim for classifiers. Closest literature support is Sheridan 2004 (doi 10.1021/ci049782w) and 2012 (doi 10.1021/ci300004n), plus Wallach and Heifets on analogue bias; the claim is supported by our data, not by a direct citation.

## 5. Question: MOE vs MFP
- **Found:** MOE ROC-AUC is lower by about 0.07; MOE features separate the classes less well; MOE models only weakly track MOE-space similarity; MOE collapses from holdout to external about as much as MFP; MOE SD ED-AUROC is not better.
- **Caveat:** the longer `moe_vs_mfp/SUMMARY.md` write-up was deleted in the 2026-11-05 cleanup; only the README section survives.

## 6. Question: what do consistent false positives look like? (Fig 7)
- **Definition:** consistent FP = external true inactive (pIC50 < 6) called active by >= 10 of 12 MFP production models. Counts: NEK2 binding 9, NEK2 inhibition 0, NEK3 binding 23, NEK5 binding 13, NEK9 binding 1, NEK9 inhibition 1.
- **Found:** all 48 consistent FPs have ADI <= 1 (inside the applicability domain), so ADI does not flag them; the one exception to "mean ADI at or below 0" is the NEK9 inhibition FP (+0.59). FP mean Tanimoto distance to the nearest ORIG train active is 0.24-0.31 in the binding sets against about 0.63 for other external inactives (AUROC 0.94-1.00), and FPs are nearer to train actives than to train inactives in every dataset. In NEK3 the 23 FPs fall in three 0.6-Butina clusters (0/1/21 = 14/8/1).
- **Source:** `plots/paper_plots/fig_7.ipynb` (PR #31). Pipeline: pool NEK3 binding train+holdout+external (1791), Butina at Tanimoto distance 0.6 (492 clusters), joint t-SNE on train+external (1510), plot subsets, Tables E/F, then section 10 (mean ADI and Tanimoto distance for consistent FP/FN; `make_fig7(cfg)` for other datasets).
- **Caveats:** two NEK3 FPs at distance 0 are stereoisomers of train actives (SMDC_1191216/kdb_3023, SMDC_972932/kdb_191), so their labels are worth checking; the NEK9 inhibition FP has pIC50 6.57 above the 6.0 cutoff, so the inhibition label definition is unresolved.

## 7. Question: are consistent false negatives the mirror image?
- **Found:** no core set of consistent FNs; counts rise smoothly between 6 and 9 models. At matched thresholds, missed actives are less similar to train actives (similarity 0.24-0.44) than FPs (0.69-0.76), i.e. FNs are farther away (Tanimoto distance 0.57-0.77 at k >= 8). ADI sign flips by class: missed actives are far, FPs near. ORIG models miss about 83% of actives, the UNDER group (with BRF) about 12%.
- **Table:** `fn_vs_fp_matched_threshold` (60 rows, k = 6..10, 6 datasets, holdout and external); also `fig_7_consistent_FN_K8_ADI_distance.csv` and `fig_7_consistent_FP_K10_ADI_distance.csv`.
- **Caveats:** small n at high k (n < 3 flagged in the table); an earlier comparison used unmatched thresholds and was corrected.

## Paper vs exploratory
- **In the paper / paper branches:** Fig 7 (NEK3 consistent FP t-SNE with Tables E/F), PR #31 stacked on PR #32 (ADI recompute). The ADI recompute and ED-AUROC figures are separate work, not from this analysis.
- **Exploratory only:** sections 1-5 and 7 above, the 0.4 sub-cluster, MCS/scaffold and member-grid analyses, and the per-dataset t-SNE grids.
- **Superseded by Fig 7:** the early 0.4 Butina primary cutoff, the clustermap and prototype t-SNE figures, per-cluster compound grids, and the per-variant FP tables. Amanda chose Butina 0.6 and the slim workflow, and those exploratory outputs were deleted on 2026-11-05 (repo, local `missed-compounds/`, Drive).

## What is in this folder
The analysis scripts, deleted in the 2026-11-05 cleanup, were restored on 2026-11-25 from Google Drive trash
(`consistent_fn.py` was never on Drive and was rebuilt from the command that wrote it). Result CSVs and PNGs are not
committed: the scripts write them into this folder. Mentions above of kept tables or deleted scripts predate the restore.
The only change to the restored code is that hard-coded local paths are now relative to the repo, plus creation of the
output folders. `README.md` has the full conclusions; `umap_fp/fig7_notebook/fig_7.ipynb` is an earlier copy of the Fig 7
notebook (outputs stripped).

## Running
From this folder, with the repo's `.venv`, in this order (later scripts read earlier outputs):
`missed_compounds, mfp_focus, full_clustermaps, common_p, clustermaps_p, marks_analysis, picks_metrics, thr_maps,
picks_thresholded, picks_combined_table, knn_baseline, nek5_hi_p_inactives, nek5_marked_clustermap, nek5_shared18,
nek5_shared18_marked, nek5_shared13_neighbors, fp_all_datasets, fp_chemotypes, fp_pooled, cluster_first, umap_nek3_fp,
moe_vs_mfp/moe_space_similarity, moe_vs_mfp/moe_fp_series, moe_vs_mfp/moe_collapse_and_ed`.

Tested 2026-11-25 on main's `paper_results/`: these 24 ran to completion. The threshold-based ones need
`paper_results/{RF,GP}_kfold_thresholds.csv`, which are not on main; the test used the copies on
`akp_threshold_analysis`. Outputs were not compared with the old results, and `paper_results/` has changed since the
analysis (inhibition retrain), so numbers in this file and `README.md` may not reproduce.

Not running as is:
- `fig7_proto_NEK3_binding.py` (KeyError) and `fig7_proto_NEK3_binding_variants.py` (IndexError), and therefore
  `fig7_embeddings*.py`, `fig7_relax.py`, `fig7_sweep.py`, `fp_series_checks.py`, which read their outputs.
- `consistent_fn.py`, `fp_scaffold_generic.py`, `fp_scaffold_analysis.py`: need per-dataset outputs of the Fig 7 notebook
  under `plots/paper_plots/paper_figs/` that are not committed.
- `moe_vs_mfp/moe_vs_mfp_performance.py`: expects a `threshold_source` column the available threshold files lack.

Some earlier results (ADI of false positives, nearest-train-active distances, FN-vs-FP threshold tables) came from
one-off commands, not saved scripts; their CSVs are in git history (branch `akp_missed_compounds_analysis`).
