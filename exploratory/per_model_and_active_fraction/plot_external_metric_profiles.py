"""Metric profile per final model on the external (NanoBRET) set: one panel per model,
metrics on x, one line per NEK dataset. MFP features, default 0.5 threshold.
Run from this folder: python plot_external_metric_profiles.py [external|holdout]"""
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
_OUT = _HERE / 'outputs'
_OUT.mkdir(exist_ok=True)

SET = sys.argv[1] if len(sys.argv) > 1 else 'external'

FIG_W = 6.5
plt.rcParams.update({
    'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'legend.fontsize': 7, 'legend.title_fontsize': 8, 'figure.titlesize': 10,
    'lines.linewidth': 1.2, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
})

df = pd.concat([pd.read_csv(f'{_HERE.parents[1]}/paper_results/all_{m}_prod_{SET}_results.csv') for m in ['GP', 'RF']])
df = df[df.feat_type == 'MFP']
assert (df.threshold == 0.5).all()
spec_label = {'GP_M': 'GP-M', 'GP_RBF': 'GP-RBF', 'RF': 'RF', 'RF_W': 'RF-W', 'BRF': 'BRF', 'BRF_W': 'BRF-W'}
df['model'] = df['strategy'] + ' ' + df['model_spec'].map(spec_label)

metrics = ['ROC_AUC', 'average_precision', 'balanced_accuracy', 'recall', 'specificity', 'precision', 'f1', 'MCC']
metric_names = ['ROC-AUC', 'PR-AUC', 'Bal. acc.', 'Recall', 'Specificity', 'Precision', 'F1', 'MCC']

# Fig 4 (section_4-2_kfoldroc) model colors, used for the panel titles
model_colors = {'ORIG GP-RBF': 'cornflowerblue', 'ORIG GP-M': 'cornflowerblue', 'ORIG RF': 'steelblue',
                'UNDER GP-RBF': 'orange', 'UNDER GP-M': 'orange', 'UNDER RF': 'orange',
                'SMOTE GP-RBF': 'hotpink', 'SMOTE GP-M': 'hotpink', 'SMOTE RF': 'hotpink',
                'ORIG RF-W': 'darkcyan', 'ORIG BRF': 'blue', 'ORIG BRF-W': 'black'}
# same layout as the Fig 4 legend: columns = sampling strategy, rows = model type
grid = [['ORIG GP-RBF', 'UNDER GP-RBF', 'SMOTE GP-RBF'],
        ['ORIG GP-M', 'UNDER GP-M', 'SMOTE GP-M'],
        ['ORIG RF', 'UNDER RF', 'SMOTE RF'],
        ['ORIG RF-W', 'ORIG BRF', 'ORIG BRF-W']]

# NEK palette from the paper notebooks; binding solid, inhibition dashed
neks = ['NEK2_binding', 'NEK3_binding', 'NEK5_binding', 'NEK9_binding', 'NEK2_inhibition', 'NEK9_inhibition']
nek_palette = {'NEK2_binding': 'pink', 'NEK2_inhibition': 'gold', 'NEK3_binding': '#d62728',
               'NEK5_binding': '#ff7f0e', 'NEK9_binding': 'green', 'NEK9_inhibition': 'maroon'}
nek_style = {n: ('--' if 'inhibition' in n else '-') for n in neks}

x = np.arange(len(metrics))
fig, axs = plt.subplots(4, 3, figsize=(FIG_W, 8.2), sharex=True, sharey=True, layout='constrained')
for r, row in enumerate(grid):
    for c, model in enumerate(row):
        ax = axs[r, c]
        sub = df[df.model == model].set_index('NEK')
        for nek in neks:
            ax.plot(x, sub.loc[nek, metrics].astype(float).values, color=nek_palette[nek], linestyle=nek_style[nek],
                    marker='o', markersize=3, markeredgecolor='gray', markeredgewidth=0.4, linewidth=1.0, alpha=0.9)
        ax.axhline(0, color='lightgray', linewidth=0.6, zorder=0)
        ax.set_title(model, color=model_colors[model], fontweight='bold')
        ax.grid(axis='x', color='0.92', linewidth=0.6)
        ax.set_ylim(-0.25, 1.05)
        ax.set_yticks(np.arange(0, 1.01, 0.25))
        ax.set_xticks(x)
        ax.set_xticklabels(metric_names, rotation=45, ha='right')
for ax in axs[:, 0]:
    ax.set_ylabel('Metric value')

handles = [Line2D([0], [0], color=nek_palette[n], linestyle=nek_style[n], marker='o', markersize=3,
                  markeredgecolor='gray', markeredgewidth=0.4, label=n.replace('_', ' ')) for n in neks]
fig.legend(handles=handles, loc='outside lower center', ncol=6, frameon=False, handlelength=2.2, columnspacing=1.0)
fig.suptitle(f'Final model performance on the {SET} set (MFP, threshold 0.5)')
fig.savefig(_OUT / f'final_model_metric_profiles_{SET}.png')
