"""Correct the GSK_PKIS Hill-slope conversion in the NEK2/NEK9 inhibition data.

For PKIS compounds, pct_inhibition is the mean of the measured % inhibition at
1 uM and the 0.1 uM value converted to 1 uM assuming Hill slope = 1:
    p_1uM = 100 * p / (0.9 * p + 10)
With p < 0 this conversion is undefined (it implies a negative IC50) and blows
up near p = -11.1, producing values such as 10530% and false actives. The
corrected value clips p to [0, 100] before converting.

This is a one-off that has already been applied to the shipped data; it is kept
as a record and is not part of a fresh build.

The corrected values were computed from ChEMBL assays CHEMBL1962088/
CHEMBL1962089 (NEK2) and CHEMBL1962094/CHEMBL1962095 (NEK9). The script reads
them from datasets/0_original_data/pkis_conversion_corrections.csv, which is no
longer tracked, and no script in this repository rebuilds it. The file remains
in git history; to restore it, run from the repository root:
    git restore --source=203e9d4 -- datasets/0_original_data/pkis_conversion_corrections.csv

When run, the script updates pct_inhibition and active by compound_id in
    datasets/0_original_data, 1_deduplicated, 3_scaled and ORIG
and keeps every compound's train/test subset unchanged, so before/after model
results differ only by the corrected labels. It then regenerates the SMOTE and
UNDER files for the inhibition datasets the same way create_datasets.py does.

Usage (after restoring the corrections file; the other files it updates must
already exist):
    cd main
    python fix_pkis_conversion.py
"""
from pathlib import Path

import pandas as pd

from create_datasets import over_sampling, under_sampling

RANDOM_STATE = 42  # same as create_datasets.py
NEKS = ['NEK2_inhibition', 'NEK9_inhibition']
FEATS = ['MFP', 'MOE']


def apply_corrections(path, corr, label_only=False):
    """Overwrite pct_inhibition/active for corrected compounds in one CSV. Returns number of rows changed."""
    df = pd.read_csv(path)
    new_pct = df['compound_id'].map(corr['new_pct_inhibition'])
    new_active = df['compound_id'].map(corr['new_active'])
    hit = new_active.notna()
    if 'pct_inhibition' in df.columns and not label_only:
        df.loc[hit, 'pct_inhibition'] = new_pct[hit]
    df.loc[hit, 'active'] = new_active[hit].astype(int)
    df.to_csv(path, index=False)
    return int(hit.sum())


def main():
    datasets_root = Path(__file__).resolve().parents[1] / 'datasets'
    corrections = pd.read_csv(datasets_root / '0_original_data' / 'pkis_conversion_corrections.csv')

    for nek in NEKS:
        corr = corrections[corrections['dataset'] == nek].set_index('compound_id')
        print(f'\n{nek}: {len(corr)} corrected values, '
              f'{int((corr.old_active != corr.new_active).sum())} label changes')

        files = [datasets_root / '0_original_data' / f'{nek}_orig_with_MOE_descriptors.csv',
                 datasets_root / '1_deduplicated' / f'{nek}_assay.csv',
                 datasets_root / '1_deduplicated' / f'{nek}_assay_MOE_descriptors.csv',
                 datasets_root / '1_deduplicated' / f'{nek}_assay_MFP_descriptors.csv',
                 datasets_root / '3_scaled' / f'{nek}_MOE_scaled.csv',
                 datasets_root / '3_scaled' / f'{nek}_MFP_unscaled.csv']
        files += [datasets_root / 'ORIG' / f'{nek}_{feat}_ORIG.csv' for feat in FEATS]
        for path in files:
            print(f'  {path.relative_to(datasets_root)}: {apply_corrections(path, corr)} rows updated')

        # SMOTE / UNDER are built from the ORIG (split, scaled) file, as in create_datasets.py
        for feat in FEATS:
            orig_df = pd.read_csv(datasets_root / 'ORIG' / f'{nek}_{feat}_ORIG.csv')
            over_sampling(df=orig_df.copy(), random_state=RANDOM_STATE).to_csv(
                datasets_root / 'SMOTE' / f'{nek}_{feat}_SMOTE.csv', index=False)
            under_sampling(df=orig_df.copy(), random_state=RANDOM_STATE).to_csv(
                datasets_root / 'UNDER' / f'{nek}_{feat}_UNDER.csv', index=False)
            print(f'  SMOTE/UNDER regenerated for {nek} {feat}')


if __name__ == '__main__':
    main()
