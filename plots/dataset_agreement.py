"""Agreement between NEK datasets on which compounds are active.

The four binding datasets come from the same compound panel run against four
kinases, so overlap of actives reflects shared activity (selectivity), not
assay replicate agreement.

Reports, per pair of datasets on the compounds both contain:
    Jaccard of the active sets (ignores compounds inactive in both),
    Cohen's kappa and MCC on the binary labels, raw agreement,
    Spearman correlation of the continuous % values.
And across all datasets in a group, on the compounds every dataset contains:
    Fleiss' kappa (bootstrap 95% CI) and how many datasets each active is active in.

Do NOT compute kappa on the subset of compounds active in at least one
dataset: removing the joint negatives forces kappa negative by construction.

Usage:
    cd plots
    python dataset_agreement.py
"""
import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, matthews_corrcoef

GROUPS = {
    'binding': ['NEK2_binding', 'NEK3_binding', 'NEK5_binding', 'NEK9_binding'],
    'inhibition': ['NEK2_inhibition', 'NEK9_inhibition'],
}


def load_labels(datasets_root, names):
    """Return (active, pct) dataframes indexed by base_rdkit_smiles, one column per dataset."""
    active, pct = {}, {}
    for name in names:
        df = pd.read_csv(Path(datasets_root) / '1_deduplicated' / f'{name}_assay.csv')
        df = df.set_index('base_rdkit_smiles')
        pct_col = 'pct_binding' if 'binding' in name else 'pct_inhibition'
        active[name] = df['active']
        pct[name] = df[pct_col]
    return pd.concat(active, axis=1), pd.concat(pct, axis=1)


def fleiss_kappa(n_active, n_raters):
    """Fleiss' kappa for binary labels; n_active = per-compound count of datasets calling it active."""
    counts = np.stack([n_raters - n_active, n_active], axis=1)
    p_i = ((counts ** 2).sum(axis=1) - n_raters) / (n_raters * (n_raters - 1))
    p_j = counts.sum(axis=0) / counts.sum()
    p_e = (p_j ** 2).sum()
    return (p_i.mean() - p_e) / (1 - p_e)


def pairwise_agreement(active, pct):
    rows = []
    for a, b in itertools.combinations(active.columns, 2):
        labels = active[[a, b]].dropna().astype(int)
        x, y = labels[a].values, labels[b].values
        both = int(((x == 1) & (y == 1)).sum())
        either = int(((x == 1) | (y == 1)).sum())
        rows.append({
            'pair': f'{a} vs {b}', 'n_shared': len(labels),
            'n_active_a': int(x.sum()), 'n_active_b': int(y.sum()), 'n_active_both': both,
            'jaccard': both / either if either else np.nan,
            'raw_agreement': float(np.mean(x == y)),
            'cohen_kappa': cohen_kappa_score(x, y),
            'mcc': matthews_corrcoef(x, y),
            'spearman_pct': pct.loc[labels.index, a].corr(pct.loc[labels.index, b], method='spearman'),
        })
    return pd.DataFrame(rows)


def group_agreement(active, n_boot=2000, seed=0):
    shared = active.dropna().astype(int)
    n_active = shared.sum(axis=1).values
    n_raters = shared.shape[1]
    rng = np.random.default_rng(seed)
    boot = [fleiss_kappa(n_active[rng.integers(0, len(n_active), len(n_active))], n_raters)
            for _ in range(n_boot)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    summary = {
        'n_shared_all': len(shared),
        'fleiss_kappa': float(fleiss_kappa(n_active, n_raters)),
        'fleiss_ci_low': float(lo), 'fleiss_ci_high': float(hi),
        'n_active_any': int((n_active > 0).sum()), 'n_active_all': int((n_active == n_raters).sum()),
    }
    dist = pd.Series(n_active[n_active > 0]).value_counts().sort_index()
    return summary, dist


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets-root', default=str(Path(__file__).resolve().parents[1] / 'datasets'))
    parser.add_argument('--out', default=None, help='optional CSV path for the pairwise table')
    args = parser.parse_args()

    tables = []
    for group, names in GROUPS.items():
        active, pct = load_labels(args.datasets_root, names)
        pairs = pairwise_agreement(active, pct)
        pairs.insert(0, 'group', group)
        tables.append(pairs)
        summary, dist = group_agreement(active)
        print(f'\n== {group}')
        print(pairs.drop(columns='group').round(3).to_string(index=False))
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in summary.items()})
        print('actives by number of datasets they are active in:', dist.to_dict())

    if args.out:
        pd.concat(tables).to_csv(args.out, index=False)


if __name__ == '__main__':
    main()
