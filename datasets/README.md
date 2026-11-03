# datasets

`0_original_data/` holds the six input datasets (`{NEK}_orig_with_MOE_descriptors.csv`) and
`pkis_conversion_corrections.csv`. `0_external/` holds the NanoBRET input; `prep_external.py` (run from that folder
after `main/create_datasets.py`) writes `{NEK}_{MFP,MOE}_external.csv` there.

`main/create_datasets.py` generates the rest (gitignored CSVs): `1_deduplicated/`, `2_pickled_scalers/` (MOE scalers
fit on the training set), `3_scaled/`, and `ORIG/`, `SMOTE/`, `UNDER/` (the training sets under each sampling
strategy plus the holdout rows, marked in the `subset` column). Holdout compounds are meant to be the same for all
sampling strategies. See `dataset.md` for the original notes, and the top-level `README.md` for the run order.
