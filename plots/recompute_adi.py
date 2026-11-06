"""Recompute the ADdist column of the prediction files with the Tanimoto/Euclidean ADI.

ADdist does not depend on the classifier, only on (NEK_assay, feature set, sampling
strategy): it is the unclipped z-score AD index (calc_AD_kmean_dist_new, k=7; Jaccard/Tanimoto
distance on the binary MFP, Euclidean on the scaled MOE descriptors) of each compound relative
to the training partition that model saw (the resampled set for SMOTE and UNDER), with the
compound's own row excluded when it is a training compound. So it is computed once per dataset and written into every matching
*_prod_{train,holdout}_preds.csv and *_external_preds.csv.

Default output goes to results_adi_recomputed/ so old and new can be compared;
pass --inplace to overwrite results/.
Run from the repo root: python plots/recompute_adi.py
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root / 'plots'))
from distance_distributions import calc_AD_kmean_dist_new, ad_dist_metric

ID_COLS = ['NEK', 'compound_id', 'base_rdkit_smiles', 'subset', 'active']
LABEL_COLS = ['pct_binding', 'pct_inhibition']
K = 7


def features(df):
    return df.drop(columns=[c for c in ID_COLS + LABEL_COLS if c in df.columns]).to_numpy(dtype=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default=str(repo_root / 'results'))
    ap.add_argument('--datasets', default=str(repo_root / 'datasets'))
    ap.add_argument('--out', default=str(repo_root / 'results_adi_recomputed'))
    ap.add_argument('--inplace', action='store_true', help='overwrite --results instead of writing --out')
    args = ap.parse_args()
    out_dir = Path(args.results) if args.inplace else Path(args.out)
    out_dir.mkdir(exist_ok=True)

    cache = {}
    summary = []

    def adi_for(nek, feat, samp):
        """ADI per compound id for the train, holdout and external sets of one dataset."""
        key = (nek, feat, samp)
        if key not in cache:
            df = pd.read_csv(Path(args.datasets) / samp / f'{nek}_{feat}_{samp}.csv')
            tr, te = df[df['subset'] == 'train'], df[df['subset'] == 'test']
            train_X = features(tr)
            metric = ad_dist_metric(feat)
            res = {'train': calc_AD_kmean_dist_new(train_X, train_X, k=K, dist_metric=metric, exclude_self=True)[0],
                   'holdout': calc_AD_kmean_dist_new(train_X, features(te), k=K, dist_metric=metric)[0]}
            ids = {'train': tr['compound_id'].to_numpy(), 'holdout': te['compound_id'].to_numpy()}
            ext = Path(args.datasets) / '0_external' / f'{nek}_{feat}_external.csv'
            if ext.exists():
                ext_df = pd.read_csv(ext)
                res['external'] = calc_AD_kmean_dist_new(train_X, features(ext_df), k=K, dist_metric=metric)[0]
                ids['external'] = ext_df['compound_id'].to_numpy()
            cache[key] = (res, ids)
        return cache[key]

    for f in sorted(Path(args.results).glob('NEK*_preds.csv')):
        parts = f.name.split('_')
        nek, feat, samp = '_'.join(parts[:2]), parts[2], parts[3]
        if f.name.endswith('_prod_train_preds.csv'):
            which = 'train'
        elif f.name.endswith('_prod_holdout_preds.csv'):
            which = 'holdout'
        elif f.name.endswith('_external_preds.csv'):
            which = 'external'
        else:
            continue
        new = adi_for(nek, feat, samp)[0].get(which)
        if new is None:
            continue
        pred = pd.read_csv(f)
        if len(pred) != len(new):
            raise ValueError(f'{f.name}: {len(pred)} rows but {len(new)} ADI values')
        old = pred['ADdist'].to_numpy()
        pred['ADdist'] = new
        pred.to_csv(out_dir / f.name, index=False)
        summary.append((nek, feat, samp, which, old.mean(), new.mean(), spearmanr(old, new)[0]))

    # aggregated all_{RF,GP}_prod_{train,holdout,external}_preds.csv: look the value up by compound id
    for f in sorted(Path(args.results).glob('all_*_prod_*_preds.csv')):
        agg = pd.read_csv(f)
        old = agg['ADdist'].to_numpy().copy()
        new = np.full(len(agg), np.nan)
        for (nek, feat, samp, which), grp in agg.groupby(['NEK', 'feat_type', 'strategy', 'set']):
            res, ids = adi_for(nek, feat, samp)
            lookup = pd.Series(res[which], index=ids[which])
            if not lookup.index.is_unique:
                raise ValueError(f'{f.name}: compound ids not unique in {nek} {feat} {samp} {which}')
            new[grp.index.to_numpy()] = lookup.reindex(grp['compound_id']).to_numpy()
        if np.isnan(new).any():
            raise ValueError(f'{f.name}: {int(np.isnan(new).sum())} rows without a recomputed ADI')
        agg['ADdist'] = new
        agg.to_csv(out_dir / f.name, index=False)
        summary.append((f.name, '', '', 'aggregate', old.mean(), new.mean(), spearmanr(old, new)[0]))

    s = pd.DataFrame(summary, columns=['nek', 'feat', 'samp', 'set', 'old_mean', 'new_mean', 'spearman'])
    s = s.drop_duplicates(['nek', 'feat', 'samp', 'set'])
    s.to_csv(out_dir / 'adi_recompute_summary.csv', index=False)
    print(s[s['set'] != 'aggregate'].groupby(['samp', 'set'])[['old_mean', 'new_mean', 'spearman']].agg(['mean', 'min']).round(3).to_string())
    print(s[s['set'] == 'aggregate'].round(3).to_string(index=False))
    print(f'wrote {len(summary)} files to {out_dir}')


if __name__ == '__main__':
    main()
