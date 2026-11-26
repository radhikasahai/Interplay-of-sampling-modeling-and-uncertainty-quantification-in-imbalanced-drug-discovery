"""Spread of each metric across final models: one panel per metric, the 12 models on x,
one dot per NEK dataset with the dataset mean as a black bar. External and holdout side by side.
MFP features, default 0.5 threshold. Also prints the mean ROC-AUC and mean rank per model."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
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

spec_label = {'GP_M': 'GP-M', 'GP_RBF': 'GP-RBF', 'RF': 'RF', 'RF_W': 'RF-W', 'BRF': 'BRF', 'BRF_W': 'BRF-W'}
frames = []
for s in ['external', 'holdout']:
    for m in ['GP', 'RF']:
        frames.append(pd.read_csv(f'{_HERE.parents[1]}/paper_results/all_{m}_prod_{s}_results.csv'))
df = pd.concat(frames)
df = df[df.feat_type == 'MFP']
assert (df.threshold == 0.5).all()
df['model'] = df['strategy'] + ' ' + df['model_spec'].map(spec_label)

models = ['ORIG GP-RBF', 'UNDER GP-RBF', 'SMOTE GP-RBF', 'ORIG GP-M', 'UNDER GP-M', 'SMOTE GP-M',
          'ORIG RF', 'UNDER RF', 'SMOTE RF', 'ORIG RF-W', 'ORIG BRF', 'ORIG BRF-W']
model_colors = {'ORIG GP-RBF': 'cornflowerblue', 'ORIG GP-M': 'cornflowerblue', 'ORIG RF': 'steelblue',
                'UNDER GP-RBF': 'orange', 'UNDER GP-M': 'orange', 'UNDER RF': 'orange',
                'SMOTE GP-RBF': 'hotpink', 'SMOTE GP-M': 'hotpink', 'SMOTE RF': 'hotpink',
                'ORIG RF-W': 'darkcyan', 'ORIG BRF': 'blue', 'ORIG BRF-W': 'black'}
neks = ['NEK2_binding', 'NEK3_binding', 'NEK5_binding', 'NEK9_binding', 'NEK2_inhibition', 'NEK9_inhibition']
nek_palette = {'NEK2_binding': 'pink', 'NEK2_inhibition': 'gold', 'NEK3_binding': '#d62728',
               'NEK5_binding': '#ff7f0e', 'NEK9_binding': 'green', 'NEK9_inhibition': 'maroon'}
nek_style = {n: ('--' if 'inhibition' in n else '-') for n in neks}

x = np.arange(len(models))
handles = [Line2D([0], [0], color=nek_palette[n], linestyle=nek_style[n], marker='o', markersize=3,
                  markeredgecolor='gray', markeredgewidth=0.4, label=n.replace('_', ' ')) for n in neks]
handles.append(Line2D([0], [0], color='black', marker='_', markersize=10, linestyle='None', label='mean of 6'))


def panel(ax, sub, metric, title):
    piv = sub.pivot(index='model', columns='NEK', values=metric).reindex(models)
    for nek in neks:
        ax.plot(x, piv[nek].values, color=nek_palette[nek], linestyle=nek_style[nek], marker='o', markersize=3,
                markeredgecolor='gray', markeredgewidth=0.4, linewidth=0.8, alpha=0.85)
    ax.scatter(x, piv.mean(axis=1).values, marker='_', s=150, color='black', linewidths=1.6, zorder=5)
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=60, ha='right')
    for lab, m in zip(ax.get_xticklabels(), models):
        lab.set_color(model_colors[m])
    ax.grid(axis='x', color='0.92', linewidth=0.6)


# Figure 1: ROC-AUC only, external vs holdout
fig, axs = plt.subplots(1, 2, figsize=(FIG_W, 3.4), sharey=True, layout='constrained')
for ax, s in zip(axs, ['external', 'holdout']):
    panel(ax, df[df.set == s], 'ROC_AUC', s.capitalize())
    ax.axhline(0.5, color='lightgray', linestyle=':', linewidth=0.8, zorder=0)
axs[0].set_ylabel('ROC-AUC')
fig.legend(handles=handles, loc='outside lower center', ncol=4, frameon=False, handlelength=2.2)
fig.suptitle('ROC-AUC per final model across the six NEK datasets (MFP)')
fig.savefig(_OUT / 'roc_auc_by_model.png')

# Figure 2: one row per metric, external | holdout
metrics = ['ROC_AUC', 'average_precision', 'balanced_accuracy', 'MCC']
names = ['ROC-AUC', 'PR-AUC', 'Balanced accuracy', 'MCC']
fig, axs = plt.subplots(len(metrics), 2, figsize=(FIG_W, 9.0), sharex=True, sharey='row', layout='constrained')
for r, (metric, name) in enumerate(zip(metrics, names)):
    for c, s in enumerate(['external', 'holdout']):
        panel(axs[r, c], df[df.set == s], metric, s.capitalize() if r == 0 else '')
    axs[r, 0].set_ylabel(name)
fig.legend(handles=handles, loc='outside lower center', ncol=4, frameon=False, handlelength=2.2)
fig.suptitle('Metric spread per final model across the six NEK datasets (MFP, threshold 0.5)')
fig.savefig(_OUT / 'metrics_by_model.png')

# ROC-AUC summary: mean, sd, min and mean rank (1 = best within a dataset)
for s in ['external', 'holdout']:
    piv = df[df.set == s].pivot(index='model', columns='NEK', values='ROC_AUC').reindex(models)
    ranks = piv.rank(ascending=False)
    out = pd.DataFrame({'mean': piv.mean(1), 'sd': piv.std(1), 'min': piv.min(1), 'mean_rank': ranks.mean(1),
                        'n_best': (ranks == 1).sum(1)}).sort_values('mean', ascending=False).round(3)
    out.to_csv(_OUT / f'roc_auc_summary_{s}.csv')
    print(s); print(out)

# Is any model "best" on ROC-AUC? Friedman test over the 6 datasets (blocks) x 12 models
from scipy.stats import friedmanchisquare
for s in ['external', 'holdout']:
    piv = df[df.set == s].pivot(index='model', columns='NEK', values='ROC_AUC').reindex(models)
    stat, p = friedmanchisquare(*[piv.loc[m].values for m in models])
    print(f'{s}: Friedman chi2={stat:.2f}, p={p:.3g} (12 models, 6 datasets)')
