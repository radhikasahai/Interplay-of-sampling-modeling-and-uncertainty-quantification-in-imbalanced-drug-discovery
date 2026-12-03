# SMOTEN and rounded-SMOTE side experiment

A side experiment on whether a different over-sampler changes the final-model results: SMOTEN and a "rounded"
SMOTE (synthetic fingerprint bits rounded back to 0/1) against the SMOTE used in the paper. Moved here from `main/`
(`run_SMOTEN_RF.py`, `run_SMOTEN_GP.py`) and from the notebook
`MFP_SMOTE_SMOTEN_rounding.ipynb`. It is not part of the pipeline and nothing here is in the paper.

> **Status.** The original author did not write up what this found, and these files have **not been rerun** since
> the move (rerunning trains models; see the note on the retrain below). The notebook has its outputs stripped.
> Treat the contents as provenance, not as results.

## Files

- `MFP_SMOTE_SMOTEN_rounding.ipynb`: builds SMOTEN and rounded-SMOTE versions of the training sets, compares them with
  the paper's SMOTE (UMAP of real vs synthetic compounds, for NEK2 inhibition and NEK9 binding), and at the end
  compares the SMOTEN holdout results (read from `outputs/`) with the SMOTE rows of `paper_results/`. The lines that
  write the resampled sets (`datasets/testing_SMOTE/{nek}_MFP_SMOTEN.csv`, `..._SMOTE_rounded.csv`) are commented out;
  uncomment them to create the inputs the scripts read.
- `run_SMOTEN_RF.py`: random-forest production models (RF, RF-W, BRF, BRF-W) trained on the SMOTEN sets; scores the
  holdout set. `--test` runs NEK2 binding only.
- `run_SMOTEN_GP.py`: the GP version (GP-M and GP-RBF).

Run the scripts from this folder. They import `create_datasets`, `RF_functions` and `GP_functions` from `main/` and the
ADI helpers from `plots/` (the path is set at the top of each script) and write to the gitignored `outputs/`.

## Caveats

- The datasets were regenerated and the NEK2 and NEK9 inhibition models retrained on 2026-11-18 (the split now follows
  `create_datasets.py` on the corrected labels, PR 38), so the SMOTEN inputs and any old SMOTEN outputs for the
  inhibition datasets predate the retrain. The notebook compares against `paper_results/`, which is current.
- Nothing is regenerable-and-committed: outputs, resampled sets and figures are gitignored.
