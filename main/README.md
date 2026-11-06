# main

Dataset creation and model training scripts. The full run order, commands and outputs are in the top-level
`README.md`; run every script here from this folder (they import each other).

| Script | Role | Writes |
| --- | --- | --- |
| `create_datasets.py` | Deduplicate, featurize (MFP, scaled MOE), 80/20 split, SMOTE and UNDER resampling | `datasets/{1_deduplicated,2_pickled_scalers,3_scaled,ORIG,SMOTE,UNDER}/` |
| `run_RF_kfold.py`, `run_GP_kfold.py` | Repeated stratified 5-fold cross-validation (10 repeats); GP takes about 6.5 h | `results/all_{RF,GP}_kfold_val_*.csv`, `models/` |
| `run_prod_RF.py`, `run_prod_GP.py` | Final models on the full 80% training partition, scored on train and holdout | `results/all_{RF,GP}_prod_{train,holdout}_*.csv`, `models/` |
| `run_external_RF.py`, `run_external_GP.py` | Score the NanoBRET external set with the production pickles | `results/all_{RF,GP}_prod_external_*.csv` |
| `RF_functions.py`, `GP_functions.py`, `model_utils.py` | Model fitting, prediction and metric helpers imported by the run scripts | |
| `fix_pkis_conversion.py` | One-off correction of GSK_PKIS % inhibition values (NEK2 and NEK9 inhibition) | updates `datasets/` |
| `check_test_sets.py` | Prints whether any holdout compound also appears in the training set | stdout |
| `run_SMOTEN_RF.py`, `run_SMOTEN_GP.py`, `run_prod_GP-Copy1.py`, `MFP_SMOTE_SMOTEN_rounding.ipynb` | Side experiments (SMOTEN) and an older copy of the GP production script; not part of the pipeline | `results/` |

All `run_*` scripts accept `--test` (small grid, writes to `models_test/` and `results_test/`), `--neks` and
`--feats`; run `python <script> --help` for the rest.
