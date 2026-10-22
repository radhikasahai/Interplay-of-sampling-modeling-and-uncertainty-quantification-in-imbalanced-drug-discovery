"""Which compounds do RF vs GP and ORIG / UNDER / SMOTE learn or miss, per NEK?

Six MFP configurations: RF and GP_M x {ORIG, UNDER, SMOTE}; a call is positive when
prediction_cv == 1 (the CV-selected threshold). Per NEK, pooling holdout and external:
  * how many true actives are caught by all six, by some, by none
  * heatmap of caught / missed for every active (rows) x configuration (columns)
  * how similar the caught-active sets (and false-positive sets) are: sampling strategy
    changing (same model type) vs model type changing (same strategy)
Run from the repo root:  .venv/bin/python plots/model_type_strategy_agreement.py
"""
import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NEKS = ['NEK2_binding', 'NEK2_inhibition', 'NEK3_binding', 'NEK5_binding', 'NEK9_binding', 'NEK9_inhibition']
CFG = ['RF-ORIG', 'RF-UNDER', 'RF-SMOTE', 'GP_M-ORIG', 'GP_M-UNDER', 'GP_M-SMOTE']
cols = ['NEK', 'compound_id', 'feat_type', 'strategy', 'model_spec', 'true_label', 'prediction_cv']
parts = []
for split in ('holdout', 'external'):
    d = pd.concat([pd.read_csv(f"results/all_{f}_prod_{split}_preds.csv", usecols=cols) for f in ('RF', 'GP')])
    d['split'] = split
    parts.append(d)
d = pd.concat(parts)
d = d[(d.feat_type == 'MFP')].copy()
d['config'] = d.model_spec + '-' + d.strategy
d = d[d.config.isin(CFG)]
call = d.pivot_table(index=['NEK', 'split', 'compound_id'], columns='config', values='prediction_cv', aggfunc='first')[CFG]
truth = d.drop_duplicates(['NEK', 'split', 'compound_id']).set_index(['NEK', 'split', 'compound_id']).true_label.reindex(call.index)


def jac(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)


def kind(a, b):
    ta, sa = a.split('-')[0][:2], a.split('-')[1]
    tb, sb = b.split('-')[0][:2], b.split('-')[1]
    if ta == tb and sa != sb:
        return 'same model type, different sampling'
    if ta != tb and sa == sb:
        return 'different model type, same sampling'
    return 'different model type and sampling'


rows, jrows = [], []
fig, axes = plt.subplots(2, 3, figsize=(16, 11))
for ax, nek in zip(axes.ravel(), NEKS):
    c = call.loc[nek]
    y = truth.loc[nek]
    act = c[y == 1].astype(bool)
    n_caught = act.sum(axis=1)
    rows.append(dict(NEK=nek, actives=len(act), caught_by_all_6=int((n_caught == 6).sum()),
                     caught_by_some=int(((n_caught > 0) & (n_caught < 6)).sum()), caught_by_none=int((n_caught == 0).sum()),
                     **{f"only_{k}": int(((n_caught == 1) & act[k]).sum()) for k in CFG}))
    for a, b in itertools.combinations(CFG, 2):
        pa, pb = c[a].astype(bool), c[b].astype(bool)
        fa, fb = pa & (y == 0), pb & (y == 0)
        jrows.append(dict(NEK=nek, a=a, b=b, kind=kind(a, b), jaccard_caught_actives=jac(pa & (y == 1), pb & (y == 1)),
                          jaccard_false_positives=jac(fa, fb)))
    # heatmap: actives sorted by number of configurations catching them
    order = act.assign(n=n_caught, s=act.apply(lambda r: ''.join(r.astype(int).astype(str)), axis=1)) \
        .sort_values(['n', 's'], ascending=False)
    M = order[CFG].values.astype(int)
    ax.imshow(M, aspect='auto', cmap='Greys', vmin=0, vmax=1.4, interpolation='nearest')
    ax.set_xticks(range(6), CFG, rotation=45, ha='right', fontsize=8)
    ax.axvline(2.5, c='#d62728', lw=1.5)
    ax.set_yticks([])
    ax.set_title(f"{nek}: {len(act)} actives\nall 6: {rows[-1]['caught_by_all_6']}, some: {rows[-1]['caught_by_some']}, none: {rows[-1]['caught_by_none']}", fontsize=9)
    ax.set_ylabel('true actives (holdout + external), sorted by # configs catching them', fontsize=7)
fig.suptitle("Which actives are caught (dark) or missed (white) by RF (left of red line) and GP_M (right), "
             "ORIG / UNDER / SMOTE; MFP, CV threshold", fontsize=11)
fig.tight_layout()
fig.savefig("plots/model_agreement/model_type_strategy_heatmaps.png", dpi=110)

S = pd.DataFrame(rows)
J = pd.DataFrame(jrows)
S.to_csv("plots/model_agreement/model_type_strategy_summary.csv", index=False)
J.to_csv("plots/model_agreement/model_type_strategy_pairwise.csv", index=False)
pd.set_option('display.width', 220)
print(S.to_string(index=False), "\n")
t = J.groupby(['NEK', 'kind'])[['jaccard_caught_actives', 'jaccard_false_positives']].mean().unstack('kind')
print("Mean Jaccard of the CAUGHT-ACTIVE sets by what changes between the two configurations:")
print(t['jaccard_caught_actives'].round(2).to_string(), "\n")
print("Mean Jaccard of the FALSE-POSITIVE sets:")
print(t['jaccard_false_positives'].round(2).to_string(), "\n")
print("Averaged over NEKs:")
print(J.groupby('kind')[['jaccard_caught_actives', 'jaccard_false_positives']].mean().round(3).to_string())
