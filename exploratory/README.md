# Exploratory scripts

One-off analyses behind claims in the UQ paper, kept for provenance. They were written for a specific
checkout and ChEMBL export, so file paths may need editing before re-running; they are not part of the pipeline.

- `binding_agreement/`: agreement of active calls across the four binding datasets (`agree.py`, output in
  `agree_output.txt`), and checks of the NEK2/NEK9 inhibition data against ChEMBL/PKIS values.
- `inhibition_fix/`: verification of the PKIS Hill-slope fix for NEK2 (`nek2_chembl_source_match.py`,
  `nek2_reconstruct_values.py`) and the binding censored-Kd check (`binding_kd_check.py`, with the
  compounds whose actives are masked by averaging in `binding_masked_actives_*.csv`).

The fix itself is `main/fix_pkis_conversion.py`; the agreement code is `plots/dataset_agreement.py`.
