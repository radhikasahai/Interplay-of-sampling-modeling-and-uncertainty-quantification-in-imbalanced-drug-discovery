# Error-detection AUROC bootstrap

Dropped from the paper: pooled (all NEK datasets) error-detection ROC curves and ED-AUROC with bootstrap 95% CIs added
little over the per-dataset figures. Moved here from `plots/paper_plots/`.

`fig_8_ED_bootstrap.py` reads `../../paper_results/all_{RF,GP}_prod_{holdout,external}_preds.csv` and writes the pooled
ROC and forest figures, the per-dataset forest figure (formerly SI Fig S5) and the per-dataset interval table (formerly
SI Table S10) to `outputs/`, which is not committed. The unit of resampling is the compound.

```bash
cd exploratory/ed_bootstrap
../../.venv/bin/python fig_8_ED_bootstrap.py 2000        # SD as the score
../../.venv/bin/python fig_8_ED_bootstrap.py 2000 ADI    # ADI as the score
```
