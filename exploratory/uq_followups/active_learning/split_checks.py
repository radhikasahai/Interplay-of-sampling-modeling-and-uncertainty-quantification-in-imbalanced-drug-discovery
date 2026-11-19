"""Checks behind the per-NEK notes in ../SUMMARY.md (Q4): is the pool/test draw
biased in prevalence, and do the per-NEK differences track active counts?

Reads only committed inputs: al_rounds.csv beside this file, and the external
feature files under datasets/0_external/ for the labels. Prints the three tables
quoted in SUMMARY.md; writes nothing. Run from the repo root or anywhere:

    python split_checks.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
REPO = next(q for q in (HERE, *HERE.parents) if (q / 'main').is_dir() and (q / 'plots').is_dir())
DATASETS = ['NEK2_binding', 'NEK2_inhibition', 'NEK3_binding',
            'NEK5_binding', 'NEK9_binding', 'NEK9_inhibition']
SEEDS = range(5)


def labels(nek):
    f = REPO / 'datasets' / '0_external' / f'{nek}_MFP_external.csv'
    return pd.read_csv(f, usecols=['compound_id', 'active'])


def split(y, seed):
    """Exactly the split run_active_learning.split_external makes."""
    idx = np.arange(len(y))
    return train_test_split(idx, test_size=0.5, stratify=y, random_state=seed)


def main():
    lab = {n: labels(n) for n in DATASETS}
    ids = lab[DATASETS[0]].compound_id.values
    same = all((lab[n].compound_id.values == ids).all() for n in DATASETS)
    print(f'same 387 compounds, same order, in every dataset: {same}')

    # Table 1: composition of the drawn subsets, per dataset over the seeds.
    rows = []
    for n in DATASETS:
        y = lab[n].active.values
        for s in SEEDS:
            p, t = split(y, s)
            rows.append(dict(dataset=n, seed=s, n_pool=len(p), n_test=len(t),
                             pool_actives=int(y[p].sum()), test_actives=int(y[t].sum()),
                             test_frac=y[t].mean(), dataset_frac=y.mean()))
    comp = pd.DataFrame(rows)
    t1 = comp.groupby('dataset').agg(
        n_pool=('n_pool', 'first'), n_test=('n_test', 'first'),
        pool_act_min=('pool_actives', 'min'), pool_act_max=('pool_actives', 'max'),
        test_act_min=('test_actives', 'min'), test_act_max=('test_actives', 'max'),
        dataset_pct=('dataset_frac', lambda v: round(100 * v.iloc[0], 1)),
        test_pct_min=('test_frac', lambda v: round(100 * v.min(), 1)),
        test_pct_max=('test_frac', lambda v: round(100 * v.max(), 1)))
    print('\n== Table 1: drawn subsets (min == max over seeds means exact stratification)')
    print(t1.to_string())

    # How much of the pool is shared between datasets (seed 0).
    pools = {n: set(split(lab[n].active.values, 0)[0]) for n in DATASETS}
    ov = pd.DataFrame([[len(pools[a] & pools[b]) for b in DATASETS] for a in DATASETS],
                      index=DATASETS, columns=DATASETS)
    print('\n== pool overlap at seed 0, out of 193')
    print(ov.to_string())

    # Per-seed round 0 vs round 5, from the committed simulation output.
    r = pd.read_csv(HERE / 'al_rounds.csv')
    k = ['dataset', 'model', 'strategy', 'seed']
    r0 = r[r['round'] == 0].set_index(k)
    r5 = r[r['round'] == 5].set_index(k)
    per = pd.DataFrame({'roc_r0': r0.test_ROC_AUC, 'd_roc': r5.test_ROC_AUC - r0.test_ROC_AUC,
                        'd_pr': r5.test_PR_AUC - r0.test_PR_AUC,
                        'actives': r5.cum_actives_acquired}).reset_index()
    rand = per[per.strategy == 'random'].set_index(['dataset', 'model', 'seed'])
    key = list(zip(per.dataset, per.model, per.seed))
    for m in ['d_roc', 'd_pr']:
        per[f'{m}_vs_rand'] = per[m].to_numpy() - rand.loc[key, m].to_numpy()
    acts = t1.test_act_min.to_dict()
    per['test_actives'] = per.dataset.map(acts)

    # Table 2: seed noise against the between-dataset spread.
    print('\n== Table 2: delta vs random -- seed SD within a cell vs between-dataset SD')
    rows = []
    for m in ['d_roc_vs_rand', 'd_pr_vs_rand']:
        for strat in ['uncertainty', 'ADI', 'exploit']:
            sub = per[per.strategy == strat]
            w = sub.groupby(['dataset', 'model'])[m].std().mean()
            b = sub.groupby('dataset')[m].mean().std()
            g = sub.groupby('dataset').agg(v=(m, 'mean'), a=('test_actives', 'first'))
            rows.append(dict(metric=m, strategy=strat, within_seed_sd=round(w, 3),
                             between_dataset_sd=round(b, 3), ratio=round(b / w, 2),
                             spearman_vs_test_actives=round(g.v.rank().corr(g.a.rank()), 2)))
    print(pd.DataFrame(rows).to_string(index=False))

    # Table 3: headroom, pooled over strategies and models.
    print('\n== Table 3: starting point vs raw gain (all strategies and models pooled)')
    h = per.groupby('dataset').agg(round0_roc=('roc_r0', 'mean'), mean_gain_roc=('d_roc', 'mean'),
                                   test_actives=('test_actives', 'first')).round(3)
    print(h.to_string())
    print(f'  Spearman(round-0 ROC-AUC, gain) = {h.round0_roc.rank().corr(h.mean_gain_roc.rank()):+.2f}'
          f'   Spearman(test actives, gain) = {h.test_actives.rank().corr(h.mean_gain_roc.rank()):+.2f}')
    acq = per[per.strategy != 'random'].groupby('strategy').apply(
        lambda g: round(g.groupby('dataset').actives.mean().rank().corr(
            g.groupby('dataset').test_actives.first().rank()), 2))
    print('  Spearman(test actives, actives acquired):', acq.to_dict())


if __name__ == '__main__':
    main()
