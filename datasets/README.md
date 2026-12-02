# datasets

Seven input datasets with MOE descriptors are tracked in git: six in `0_original_data/` and one in `0_external/`.

`0_original_data/` holds the six tracked input files:

- `NEK2_binding_orig_with_MOE_descriptors.csv`
- `NEK2_inhibition_orig_with_MOE_descriptors.csv`
- `NEK3_binding_orig_with_MOE_descriptors.csv`
- `NEK5_binding_orig_with_MOE_descriptors.csv`
- `NEK9_binding_orig_with_MOE_descriptors.csv`
- `NEK9_inhibition_orig_with_MOE_descriptors.csv`

`0_external/` holds three tracked files:

- `20260306_round1_final_pIC50s_for_ML.csv`, the NanoBRET input
- `20260306_round1_final_pIC50s_for_ML_with_moe_descriptors.csv`, its matched table with MOE descriptors
- `prep_external.py`, which reads both (run it from that folder after `main/create_datasets.py`) and writes
  `{NEK}_{MFP,MOE}_external.csv` there; those outputs are generated and gitignored

`main/create_datasets.py` generates the rest (gitignored CSVs): `1_deduplicated/`, `2_pickled_scalers/` (MOE scalers
fit on the training set), `3_scaled/`, and `ORIG/`, `SMOTE/`, `UNDER/` (the training sets under each sampling
strategy plus the holdout rows, marked in the `subset` column). Holdout compounds are meant to be the same for all
sampling strategies. See `dataset.md` for the original notes, and the top-level `README.md` for the run order.
