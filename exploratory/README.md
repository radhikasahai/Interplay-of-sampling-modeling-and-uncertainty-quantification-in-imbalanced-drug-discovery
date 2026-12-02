# Exploratory work

One-off analyses behind claims in the UQ paper, kept for provenance. Each analysis lives in its own folder
with a `README.md` (what was asked, what was found, what each script does, what is still open). Every folder follows the same layout: scripts find their inputs relative to their own location,
write everything to a gitignored `outputs/` folder, and no file a script can regenerate is committed. External
exports that are not in the repo go in a gitignored `inputs/` folder. They are not part of the pipeline.
Analysis that appears in the paper belongs in a labeled notebook on main, not here.

- `nek_agreement_pkis_fix/`: agreement of active calls across the NEK datasets, the PKIS Hill-slope fix, and
  checks of the inhibition and binding labels. See its `README.md`.
- `adi_uq_reframe/`: how the ADI is computed, the self-distance fix, ADI vs SD ED-AUROC by predicted class,
  and rebuilt checks (nearest-active similarity, SD+ADI combination, ADI vs NN Tanimoto, reference spread).
  See its `README.md`.
- `smoten/`: SMOTEN and rounded-SMOTE side experiment (moved from `main/`). See its `README.md`.
- `dataset_eda/`: the notebook behind the dataset composition table and overlap figure, now superseded by the paper
  notebooks. See its `README.md`.
- `umap_and_diversity/`: UMAP, compound diversity and molecule views of chemical space (moved from `plots/`). See its
  `README.md`.
- `uq_plot_notebooks/`: early uncertainty and ADI plotting notebooks (moved from `plots/`). See its `README.md`.
