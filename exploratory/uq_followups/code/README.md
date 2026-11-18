Exploratory UQ follow-ups (see ../SUMMARY.md). Run from the ATOM_2026v1 repo root, or set GIT_DIR=<repo>/.git.
Predictions are read with `git show 5488adf:paper_results/all_{RF,GP}_prod_{holdout,external}_preds.csv`
(PRED_REF in per_dataset.py). Pinned to the commit, not to `akp_retrain_all`, which pointed here on
18 Nov 2026 and was then deleted as a merged branch; 5488adf stays reachable via main.
Pure pandas/numpy (no sklearn/scipy needed).
- per_dataset.py: ED-AUROC (prob. SD) per dataset x model, all compounds and actives only; also the shared loader.
- pooled_bootstrap.py: actives pooled across datasets, plain bootstrap (superseded by cluster_bootstrap.py).
- cluster_bootstrap.py: pooled ED-AUROC with compound-level bootstrap; subsets active / all / pred_inactive / pred_active.
- addist_vs_uq.py: ADdist vs SD correlation and error detection of SD, ADdist and a rank average.
- gp_sd_vs_p_addist.py: GP SD vs sqrt(p(1-p)); ADdist vs SD after removing p; ED among predicted actives, SD vs p.
Running cluster_bootstrap.py writes ed_cluster_bootstrap.csv and addist_vs_uq.py writes addist_vs_uq.csv into the current directory (fixed seed 0).
