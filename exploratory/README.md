# Exploratory work

One-off analyses behind claims in the UQ paper, kept for provenance. Each analysis lives in its own folder
with a `SUMMARY.md` (what was asked, what was found, what each script does, what is still open). Scripts were
written for a specific checkout and may need path edits before re-running; they are not part of the pipeline.
Analysis that appears in the paper belongs in a labeled notebook on main, not here.

- `nek_agreement_pkis_fix/`: agreement of active calls across the NEK datasets, the PKIS Hill-slope fix, and
  checks of the inhibition and binding labels. See its `SUMMARY.md`.
- `adi_uq_reframe/`: how the ADI is computed, the self-distance fix, ADI vs SD ED-AUROC by predicted class,
  and rebuilt checks (nearest-active similarity, SD+ADI combination, ADI vs NN Tanimoto, reference spread).
  See its `summary.md`.
