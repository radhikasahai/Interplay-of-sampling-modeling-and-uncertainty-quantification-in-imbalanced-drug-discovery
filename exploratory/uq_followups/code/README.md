Exploratory UQ follow-ups (see ../SUMMARY.md). Scripts can be run from any folder.
Predictions are read by path from `<repo>/paper_results/all_{RF,GP}_prod_{holdout,external}_preds.csv`
(`PRED_DIR` in per_dataset.py); the numbers in ../SUMMARY.md came from paper_results at main commit 5488adf.
Pure pandas/numpy (no sklearn/scipy needed).
- per_dataset.py: ED-AUROC (prob. SD) per dataset x model, all compounds and actives only; also the shared loader.
- pooled_bootstrap.py: actives pooled across datasets, plain bootstrap (superseded by cluster_bootstrap.py).
- cluster_bootstrap.py: pooled ED-AUROC with compound-level bootstrap; subsets active / all / pred_inactive / pred_active.
- addist_vs_uq.py: ADdist vs SD correlation and error detection of SD, ADdist and a rank average.
- gp_sd_vs_p_addist.py: GP SD vs sqrt(p(1-p)); ADdist vs SD after removing p; ED among predicted actives, SD vs p.
Running cluster_bootstrap.py writes ed_cluster_bootstrap.csv and addist_vs_uq.py writes addist_vs_uq.csv into the current directory (fixed seed 0).
