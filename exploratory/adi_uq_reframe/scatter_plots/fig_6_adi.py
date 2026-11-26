"""Fig 6 and companions: ADI / P / SD scatters, 3 models x 3 sampling strategies per dataset.

ADI = unclipped z-score applicability domain index (Tanimoto distance for MFP, Euclidean for
scaled MOE; k=7; each model's own training set), CSV column ADdist.
P = predicted probability of class 1 (pred_prob_class1); SD = std of the class-1 probability
across trees / MC draws (pred_prob_std_class1). Holdout and external compounds are shown together.
Writes outputs/{feat}/{plot}_{nek}_{feat}.png; fig_6_UQscatter_* = P vs ADI for MFP.
Reads the tracked aggregates paper_results/all_{RF,GP}_prod_{holdout,external}_preds.csv, so it does not depend
on the (gitignored) per-model files in results/.
Run from exploratory/adi_uq_reframe/scatter_plots: ../../../.venv/bin/python fig_6_adi.py [MFP] [MOE]
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D

FIG_W = 6.5
plt.rcParams.update({
    'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'legend.fontsize': 7, 'legend.title_fontsize': 8, 'figure.titlesize': 10,
    'lines.linewidth': 1.2, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
})

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../../paper_results/')
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs')
NEKS = ['NEK2_binding', 'NEK2_inhibition', 'NEK3_binding', 'NEK5_binding', 'NEK9_binding', 'NEK9_inhibition']
SAMPS = ['ORIG', 'UNDER', 'SMOTE']
MODELS = [('RF', 'RF'), ('GP_M', 'GP-M'), ('GP_RBF', 'GP-RBF')]  # columns; sampling strategies are rows
PLOTS = {  # name: (x column, y column, x label, y label)
    'P_vs_ADI': ('ADdist', 'pred_prob_class1', 'ADI', 'P'),
    'SD_vs_P': ('pred_prob_class1', 'pred_prob_std_class1', 'P', 'SD'),
    'SD_vs_ADI': ('ADdist', 'pred_prob_std_class1', 'ADI', 'SD'),
}
pred_markers = {'holdout': 's', 'external': 'X'}
pred_palette = {'TP': 'black', 'TN': '#9792E3', 'FP': '#ED9B40', 'FN': '#DC493A'}
outcome_handles = [Line2D([0], [0], marker='o', linestyle='None', markersize=6, markerfacecolor=c,
                          markeredgecolor='white', label=k) for k, c in pred_palette.items()]
set_handles = [Line2D([0], [0], marker=m, linestyle='None', markersize=6, markerfacecolor='gray',
                      markeredgecolor='white', label=k.capitalize()) for k, m in pred_markers.items()]


_AGG = {}


def _aggregate(kind, split):
    if (kind, split) not in _AGG:
        _AGG[(kind, split)] = pd.read_csv(f'{RESULTS}all_{kind}_prod_{split}_preds.csv')
    return _AGG[(kind, split)]


def load(nek, feat, samp, model):
    parts = []
    for s in ['holdout', 'external']:
        df = _aggregate('RF' if model == 'RF' else 'GP', s)
        df = df[(df.NEK == nek) & (df.feat_type == feat) & (df.strategy == samp) & (df.model_spec == model)].copy()
        df['subset'] = s
        parts.append(df)
    df = pd.concat(parts)
    return df.sort_values('prediction_type', key=lambda x: x.ne('TN'))


def main(feats):
    for feat in feats:
        os.makedirs(f'{OUT}/{feat}', exist_ok=True)
        for nek in NEKS:
            data = {(s, m): load(nek, feat, s, m) for s in SAMPS for m, _ in MODELS}
            nek_label = nek.replace('_', ' ').replace('binding', 'Binding').replace('inhibition', 'Inhibition')
            for name, (xc, yc, xl, yl) in PLOTS.items():
                fig, axes = plt.subplots(3, 3, figsize=(FIG_W, 5.6), sharex=True, sharey=True)
                for r, samp in enumerate(SAMPS):
                    for c, (m, mlabel) in enumerate(MODELS):
                        ax = axes[r, c]
                        sns.scatterplot(data=data[(samp, m)], x=xc, y=yc, hue='prediction_type',
                                        palette=pred_palette, style='subset', markers=pred_markers,
                                        s=14, alpha=0.75, legend=False, ax=ax)
                        ax.set_title(f'{samp} {mlabel}')
                        ax.set_xlabel('')
                        ax.set_ylabel('')
                fig.supxlabel(xl, fontsize=plt.rcParams['axes.labelsize'])
                fig.supylabel(yl, fontsize=plt.rcParams['axes.labelsize'])
                fig.suptitle(f'{nek_label} ({feat}): {yl} vs. {xl}')
                plt.tight_layout(rect=[0, 0, 0.84, 1])
                leg1 = fig.legend(handles=outcome_handles, title='Prediction', loc='center left',
                                  bbox_to_anchor=(0.84, 0.58), frameon=False)
                fig.legend(handles=set_handles, title='Set', loc='center left',
                           bbox_to_anchor=(0.84, 0.38), frameon=False)
                fig.add_artist(leg1)
                fname = f'{name}_{nek}_{feat}.png'
                if name == 'P_vs_ADI' and feat == 'MFP':
                    fname = f'fig_6_UQscatter_{nek}.png'
                fig.savefig(f'{OUT}/{feat}/{fname}')
                plt.close(fig)
            print('done', feat, nek, flush=True)


if __name__ == '__main__':
    main(sys.argv[1:] or ['MFP', 'MOE'])
