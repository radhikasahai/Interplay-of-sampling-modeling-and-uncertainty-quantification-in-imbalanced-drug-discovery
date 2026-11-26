"""Training active fraction vs ROC-AUC per NEK dataset and sampling strategy (MFP): cross-validation, holdout
and external side by side, one point per dataset and strategy (mean ROC-AUC over that strategy's final models,
error bars min to max; ORIG has 6 models, UNDER and SMOTE 3 each). Circles are binding, squares inhibition.
Prints Spearman rho against the active fraction and the number of training actives, over all 12 models and per
strategy.
Run from this folder: python plot_active_fraction_vs_auc.py"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
_OUT = _HERE / 'outputs'
_OUT.mkdir(exist_ok=True)

FIG_W = 6.5
plt.rcParams.update({
    'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'legend.fontsize': 7, 'legend.title_fontsize': 8, 'figure.titlesize': 10,
    'lines.linewidth': 1.2, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
})

neks = ['NEK2_binding', 'NEK3_binding', 'NEK5_binding', 'NEK9_binding', 'NEK2_inhibition', 'NEK9_inhibition']
nek_palette = {'NEK2_binding': 'pink', 'NEK2_inhibition': 'gold', 'NEK3_binding': '#d62728',
               'NEK5_binding': '#ff7f0e', 'NEK9_binding': 'green', 'NEK9_inhibition': 'maroon'}
nek_marker = {n: ('s' if 'inhibition' in n else 'o') for n in neks}

# training split of the ORIG (not rebalanced) datasets: the confusion matrix of any ORIG final model on the
# training partition gives the number of training compounds and actives
RES = str(_HERE.parents[1] / 'paper_results')
tr = pd.concat([pd.read_csv(f'{RES}/all_{m}_prod_train_results.csv') for m in ['GP', 'RF']])
tr = tr[(tr.feat_type == 'MFP') & (tr.strategy == 'ORIG')].drop_duplicates('NEK').set_index('NEK')
n_act = (tr.TP + tr.FN)[neks]
frac = (n_act / (tr.TN + tr.FP + tr.TP + tr.FN)[neks])

strategies = ['ORIG', 'UNDER', 'SMOTE']
# Fig 4 sampling-strategy colors
strat_colors = {'ORIG': 'cornflowerblue', 'UNDER': 'orange', 'SMOTE': 'hotpink'}
nek_short = {'NEK2_binding': 'NEK2 b', 'NEK3_binding': 'NEK3 b', 'NEK5_binding': 'NEK5 b',
             'NEK9_binding': 'NEK9 b', 'NEK2_inhibition': 'NEK2 i', 'NEK9_inhibition': 'NEK9 i'}

sets = ['kfold', 'holdout', 'external']
set_title = {'kfold': 'Cross-validation', 'holdout': 'Holdout', 'external': 'External'}
df = pd.concat([pd.read_csv(f'{RES}/all_{m}_prod_{s}_results.csv') for m in ['GP', 'RF']
                for s in ['holdout', 'external']])
kf = pd.concat([pd.read_csv(f'{RES}/all_{m}_kfold_val_results.csv') for m in ['GP', 'RF']])
kf = kf[(kf.feat_type == 'MFP')]
# same 12 configurations as the final models: mean over the 5 folds x 10 repeats
kf = kf.groupby(['NEK', 'strategy', 'model_spec'], as_index=False).ROC_AUC.mean().assign(set='kfold')
df = pd.concat([df[df.feat_type == 'MFP'], kf])
final = set(map(tuple, df[df.set == 'holdout'][['strategy', 'model_spec']].drop_duplicates().values))
df = df[[(a, b) in final for a, b in zip(df.strategy, df.model_spec)]]
assert len(final) == 12 and df.groupby(['set', 'NEK']).size().eq(12).all()

rows = []
for s in sets:
    sub = df[df.set == s]
    for strat in ['all'] + strategies:
        ss = sub if strat == 'all' else sub[sub.strategy == strat]
        g = ss.groupby('NEK').ROC_AUC
        m, lo, hi = g.mean().loc[neks], g.min().loc[neks], g.max().loc[neks]
        rho = spearmanr(frac[neks], m)[0]
        print(f'{s:9s} {strat:6s}: rho(active fraction) = {rho:.2f}, rho(n actives) = {spearmanr(n_act[neks], m)[0]:.2f}')
        for n in neks:
            rows.append({'set': s, 'strategy': strat, 'NEK': n, 'train_active_fraction': round(frac[n], 4),
                         'train_n_actives': n_act[n], 'roc_auc_mean': round(m[n], 3),
                         'roc_auc_min': round(lo[n], 3), 'roc_auc_max': round(hi[n], 3),
                         'spearman_rho_fraction': round(rho, 2)})
out = pd.DataFrame(rows)
out.to_csv(_OUT / 'active_fraction_vs_roc_auc.csv', index=False)

# one point per dataset and sampling strategy (mean over that strategy's models), error bars span the min to
# max over those models
label_nudge = {'NEK2_binding': -0.2, 'NEK9_binding': 0.2}
order = frac[neks].sort_values().index
fig, axs = plt.subplots(1, 3, figsize=(FIG_W, 2.9), sharex=True, layout='constrained')
for ax, s in zip(axs, sets):
    for strat in strategies:
        o = out[(out.set == s) & (out.strategy == strat)].set_index('NEK').loc[order]
        for n in order:
            y = o.loc[n, 'roc_auc_mean']
            ax.errorbar(100 * frac[n], y,
                        yerr=[[y - o.loc[n, 'roc_auc_min']], [o.loc[n, 'roc_auc_max'] - y]],
                        fmt=nek_marker[n], color=strat_colors[strat], markersize=4, markeredgecolor='gray',
                        markeredgewidth=0.4, elinewidth=0.8, capsize=1.5)
    rho = out[out.set == s].groupby('strategy').spearman_rho_fraction.first()
    ax.text(0.97, 0.03, '\n'.join(f'{k}  \u03c1 = {rho[k]:.2f}' for k in ['all'] + strategies),
            transform=ax.transAxes, ha='right', va='bottom', fontsize=6.5, linespacing=1.4)
    ax.set_title(set_title[s])
    ax.set_xlabel('Training set actives (%)')
    ax.grid(color='0.92', linewidth=0.6)
    # dataset names on a top axis at each dataset's active fraction
    top = ax.secondary_xaxis('top')
    top.set_xticks([100 * frac[n] + label_nudge.get(n, 0) for n in neks], [nek_short[n] for n in neks],
                   rotation=90, fontsize=6, color='0.35')
    top.tick_params(length=0, pad=1)
axs[0].set_ylabel('Mean ROC-AUC')
axs[0].set_xlim(3, 11.5)
handles = [plt.Line2D([0], [0], color=strat_colors[k], marker='o', markersize=4, markeredgecolor='gray',
                      markeredgewidth=0.4, linestyle='None', label=k) for k in strategies]
handles += [plt.Line2D([0], [0], color='0.6', marker=mk, markersize=4, linestyle='None', label=lab)
            for mk, lab in [('o', 'binding'), ('s', 'inhibition')]]
fig.legend(handles=handles, loc='outside lower center', ncol=5, frameon=False)
fig.suptitle('Training active fraction vs ROC-AUC per NEK dataset and sampling strategy (MFP)')
fig.savefig(_OUT / 'active_fraction_vs_roc_auc.png')
