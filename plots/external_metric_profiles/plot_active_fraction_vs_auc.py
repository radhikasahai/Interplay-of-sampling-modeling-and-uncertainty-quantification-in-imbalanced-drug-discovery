"""Training active fraction vs ROC-AUC per NEK dataset: one dot per dataset, ROC-AUC averaged over the
12 final models (MFP), holdout and external side by side. Error bars span the min to max over the 12 models.
Also prints Spearman rho for the mean over all models and for each sampling strategy separately, and for the
number of training actives. Run from this folder: python plot_active_fraction_vs_auc.py"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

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

# training split of the ORIG (not rebalanced) datasets
train = {}
for n in neks:
    d = pd.read_csv(f'../../datasets/ORIG/{n}_MFP_ORIG.csv', usecols=['active', 'subset'])
    d = d[d.subset == 'train']
    train[n] = (d.active.mean(), int(d.active.sum()))
frac = pd.Series({n: v[0] for n, v in train.items()})
n_act = pd.Series({n: v[1] for n, v in train.items()})

sets = ['holdout', 'external']
df = pd.concat([pd.read_csv(f'../../results/all_{m}_prod_{s}_results.csv') for m in ['GP', 'RF'] for s in sets])
df = df[df.feat_type == 'MFP']
assert df.groupby(['set', 'NEK']).size().eq(12).all()

rows = []
for s in sets:
    sub = df[df.set == s]
    g = sub.groupby('NEK').ROC_AUC
    summ = pd.DataFrame({'mean': g.mean(), 'min': g.min(), 'max': g.max()}).loc[neks]
    rho_frac = spearmanr(frac[neks], summ['mean'])[0]
    rho_n = spearmanr(n_act[neks], summ['mean'])[0]
    print(f'{s}: rho(active fraction) = {rho_frac:.2f}, rho(n actives) = {rho_n:.2f}')
    for strat in ['ORIG', 'UNDER', 'SMOTE']:
        m = sub[sub.strategy == strat].groupby('NEK').ROC_AUC.mean().loc[neks]
        print(f'   {strat}: rho(active fraction) = {spearmanr(frac[neks], m)[0]:.2f}')
    for n in neks:
        rows.append({'set': s, 'NEK': n, 'train_active_fraction': round(frac[n], 4), 'train_n_actives': n_act[n],
                     'roc_auc_mean': round(summ.loc[n, 'mean'], 3), 'roc_auc_min': round(summ.loc[n, 'min'], 3),
                     'roc_auc_max': round(summ.loc[n, 'max'], 3), 'spearman_rho_fraction': round(rho_frac, 2)})
out = pd.DataFrame(rows)
out.to_csv('active_fraction_vs_roc_auc.csv', index=False)
print(out.to_string(index=False))

fig, axs = plt.subplots(1, 2, figsize=(FIG_W, 2.6), sharex=True, layout='constrained')
for ax, s in zip(axs, sets):
    o = out[out.set == s].set_index('NEK')
    for n in neks:
        y = o.loc[n, 'roc_auc_mean']
        ax.errorbar(100 * o.loc[n, 'train_active_fraction'], y,
                    yerr=[[y - o.loc[n, 'roc_auc_min']], [o.loc[n, 'roc_auc_max'] - y]],
                    fmt=nek_marker[n], color=nek_palette[n], markersize=6, markeredgecolor='gray',
                    markeredgewidth=0.5, ecolor='0.6', elinewidth=0.8, capsize=2, label=n.replace('_', ' '))
    ax.set_title(f'{s.capitalize()}  (Spearman ρ = {o.spearman_rho_fraction.iloc[0]:.2f}, n = 6)')
    ax.set_xlabel('Training set actives (%)')
    ax.grid(color='0.92', linewidth=0.6)
axs[0].set_ylabel('ROC-AUC (mean of 12 models)')
axs[0].set_xlim(3, 11.5)
fig.legend(*axs[0].get_legend_handles_labels(), loc='outside right center', frameon=False)
fig.suptitle('Training active fraction vs ROC-AUC per NEK dataset (MFP)')
fig.savefig('active_fraction_vs_roc_auc.png')
