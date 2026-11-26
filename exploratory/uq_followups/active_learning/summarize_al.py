"""Summarise al_rounds.csv from run_active_learning.py (threshold-free metrics only).

Writes:
    al_summary.csv         per dataset x model x strategy
    al_summary_pooled.csv  per model x strategy, pooled over the six datasets
    al_holdout_check.csv   original biochemical holdout, round 0 vs round 5
    al_per_seed.csv        one row per dataset x model x strategy x seed
"""
from pathlib import Path
import pandas as pd
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
_OUT = _HERE / 'outputs'
_OUT.mkdir(exist_ok=True)

HERE = Path(__file__).resolve().parent
KEYS = ['dataset', 'model', 'strategy', 'seed']

df = pd.read_csv(HERE / 'al_rounds.csv')
assert len(df) == 360 * 6, len(df)

r0 = df[df['round'] == 0].set_index(KEYS)
r5 = df[df['round'] == 5].set_index(KEYS)
per_seed = pd.DataFrame({
    'test_ROC_AUC_r0': r0['test_ROC_AUC'], 'test_ROC_AUC_r5': r5['test_ROC_AUC'],
    'test_PR_AUC_r0': r0['test_PR_AUC'], 'test_PR_AUC_r5': r5['test_PR_AUC'],
    'holdout_ROC_AUC_r0': r0['holdout_ROC_AUC'], 'holdout_ROC_AUC_r5': r5['holdout_ROC_AUC'],
    'cum_actives': r5['cum_actives_acquired'],
}).reset_index()
for m in ['test_ROC_AUC', 'test_PR_AUC', 'holdout_ROC_AUC']:
    per_seed[f'd_{m}'] = per_seed[f'{m}_r5'] - per_seed[f'{m}_r0']

# Paired vs random: same dataset, model, seed (same pool/test split, same round-0 model).
rand = per_seed[per_seed.strategy == 'random'].set_index(['dataset', 'model', 'seed'])
for m in ['d_test_ROC_AUC', 'd_test_PR_AUC', 'cum_actives']:
    per_seed[f'{m}_vs_random'] = (per_seed[m].to_numpy()
                                  - rand.loc[list(zip(per_seed.dataset, per_seed.model, per_seed.seed)), m].to_numpy())


def summarise(g):
    out = {'n_seeds': len(g)}
    for m in ['d_test_ROC_AUC', 'd_test_PR_AUC', 'test_ROC_AUC_r5', 'test_PR_AUC_r5', 'cum_actives',
              'd_test_ROC_AUC_vs_random', 'd_test_PR_AUC_vs_random', 'cum_actives_vs_random']:
        out[f'{m}_mean'] = g[m].mean()
        out[f'{m}_sd'] = g[m].std()
    out['n_beat_random_ROC'] = int((g['d_test_ROC_AUC_vs_random'] > 0).sum())
    out['n_beat_random_PR'] = int((g['d_test_PR_AUC_vs_random'] > 0).sum())
    return pd.Series(out)


summary = per_seed.groupby(['dataset', 'model', 'strategy']).apply(summarise).reset_index()
summary.to_csv(_OUT / 'al_summary.csv', index=False)

pooled = per_seed.groupby(['model', 'strategy']).apply(summarise).reset_index()
pooled = pooled.rename(columns={'n_seeds': 'n_dataset_seeds'})
pooled.to_csv(_OUT / 'al_summary_pooled.csv', index=False)

hold = (per_seed.groupby(['dataset', 'model', 'strategy'])
        [['holdout_ROC_AUC_r0', 'holdout_ROC_AUC_r5', 'd_holdout_ROC_AUC']].agg(['mean', 'std']))
hold.columns = ['_'.join(c) for c in hold.columns]
hold.reset_index().to_csv(_OUT / 'al_holdout_check.csv', index=False)

per_seed.to_csv(_OUT / 'al_per_seed.csv', index=False)

pd.set_option('display.width', 250)
fmt = lambda m, s: m.map('{:+.3f}'.format) + ' ± ' + s.map('{:.3f}'.format)
show = pooled[['model', 'strategy']].copy()
show['dROC'] = fmt(pooled.d_test_ROC_AUC_mean, pooled.d_test_ROC_AUC_sd)
show['dPR'] = fmt(pooled.d_test_PR_AUC_mean, pooled.d_test_PR_AUC_sd)
show['ROC_r5'] = pooled.test_ROC_AUC_r5_mean.round(3)
show['PR_r5'] = pooled.test_PR_AUC_r5_mean.round(3)
show['actives'] = pooled.cum_actives_mean.round(1)
show['dROC_vs_rand'] = fmt(pooled.d_test_ROC_AUC_vs_random_mean, pooled.d_test_ROC_AUC_vs_random_sd)
show['dPR_vs_rand'] = fmt(pooled.d_test_PR_AUC_vs_random_mean, pooled.d_test_PR_AUC_vs_random_sd)
show['beatROC/30'] = pooled.n_beat_random_ROC
show['beatPR/30'] = pooled.n_beat_random_PR
print('=== pooled over datasets (30 dataset-seeds) ===')
print(show.to_string(index=False))

s = summary
d = s[['dataset', 'model', 'strategy']].copy()
d['dROC'] = fmt(s.d_test_ROC_AUC_mean, s.d_test_ROC_AUC_sd)
d['dPR'] = fmt(s.d_test_PR_AUC_mean, s.d_test_PR_AUC_sd)
d['act'] = s.cum_actives_mean.round(1)
d['ROCvsR'] = fmt(s.d_test_ROC_AUC_vs_random_mean, s.d_test_ROC_AUC_vs_random_sd)
d['PRvsR'] = fmt(s.d_test_PR_AUC_vs_random_mean, s.d_test_PR_AUC_vs_random_sd)
d['beat R/P'] = s.n_beat_random_ROC.astype(str) + '/' + s.n_beat_random_PR.astype(str)
print('\n=== per dataset (5 seeds) ===')
print(d.to_string(index=False))

print('\n=== holdout ROC-AUC change r0->r5, mean over seeds, by model x strategy ===')
print(per_seed.pivot_table(index='model', columns='strategy', values='d_holdout_ROC_AUC').round(3).to_string())
print('\nround-0 test ROC-AUC by dataset x model (mean over seeds):')
print(per_seed[per_seed.strategy == 'random'].pivot_table(index='dataset', columns='model',
                                                           values='test_ROC_AUC_r0').round(3).to_string())
