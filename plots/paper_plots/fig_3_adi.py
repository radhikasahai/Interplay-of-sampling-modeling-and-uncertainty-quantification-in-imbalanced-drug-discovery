"""Fig 3 companion: ADI histograms relative to the ORIG training set, one figure per dataset.

ADI = unclipped z-score applicability domain index (Tanimoto distance for MFP, Euclidean for
scaled MOE; k=7), computed against the ORIG training partition of each dataset:
  Train-Train  training compounds, each excluding itself (the reference distribution)
  Test-Train   holdout compounds
  Ext-Train    external NanoBRET compounds
The reference is the ORIG training set for every panel, so the three distributions share one scale
whatever the sampling strategy of a model. Models are scored against their own (resampled) training
sets in fig_6.ipynb and the CSV column ADdist.
Writes paper_figs/fig_3_{assay}_{NEK}.png for MFP (the Fig 3 files; the NN Tanimoto histograms are now
paper_figs/fig_S1_nn_tanimoto_*; MOE: paper_figs/uq_adi/MOE/, same names) and
paper_figs/uq_adi/adi_hist_medians.csv; datasets without an external file for a feature type are skipped.
Run from plots/paper_plots: ../../.venv/bin/python fig_3_adi.py [MFP] [MOE]
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import mannwhitneyu

sys.path.append('../')
from distance_distributions import ad_dist_metric, calc_AD_kmean_dist_new
from recompute_adi import features
from paper_style import SET_COLORS, snug

FIG_W = 6.5
plt.rcParams.update({
    'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'legend.fontsize': 7, 'legend.title_fontsize': 8, 'figure.titlesize': 10,
    'lines.linewidth': 1.2, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
})

DATASETS_ROOT = '../../datasets'
OUT = 'paper_figs'
K = 7
DATASETS = [('NEK2', 'binding'), ('NEK3', 'binding'), ('NEK5', 'binding'), ('NEK9', 'binding'),
            ('NEK2', 'inhibition'), ('NEK9', 'inhibition')]
COLORS = SET_COLORS  # same colors as the NN Tanimoto histograms (Fig S1)
SETS = ['Train-Train', 'Test-Train', 'Ext-Train']
BINS = {'MFP': np.arange(-3, 3.26, 0.25), 'MOE': np.arange(-3, 11.1, 0.5)}  # cover all observed ADI (MFP -2.6 to 2.9, MOE -2.9 to 10.7)


def adi_vs_orig(nek, assay, feat):
    """ADI of train (self excluded), holdout and external compounds against the ORIG training set."""
    tag = f'{nek}_{assay}_{feat}'
    orig = pd.read_csv(f'{DATASETS_ROOT}/ORIG/{tag}_ORIG.csv')
    ext_path = f'{DATASETS_ROOT}/0_external/{tag}_external.csv'
    if not os.path.exists(ext_path):
        return None
    train_X = features(orig[orig['subset'] == 'train'])
    met = ad_dist_metric(feat)
    return {
        'Train-Train': calc_AD_kmean_dist_new(train_X, train_X, K, dist_metric=met, exclude_self=True)[0],
        'Test-Train': calc_AD_kmean_dist_new(train_X, features(orig[orig['subset'] == 'test']), K, dist_metric=met)[0],
        'Ext-Train': calc_AD_kmean_dist_new(train_X, features(pd.read_csv(ext_path)), K, dist_metric=met)[0],
    }


def plot_adi_histogram(adi, nek, assay, feat, path):
    """Same layout as the NN Tanimoto histogram (compound_diversity.plot_nn_dist_histograms in fig_2_3.ipynb):
    density histograms of the three sets, legend with medians at the upper left, suptitle, 6.5" x 3.0"."""
    fig, ax = plt.subplots(figsize=(FIG_W, 3.0))
    labels = []
    for key, lbl, color in zip(SETS, ['Train–Train ADI', 'Test–Train ADI', 'Ext–Train ADI'], COLORS):
        sns.histplot(adi[key], stat='density', bins=BINS[feat], ax=ax, color=color)
        labels.append(f'{lbl} (med {np.median(adi[key]):.2f})')
    ax.set_xlabel('ADI')
    ax.set_ylabel('Density')
    ax.set_title('')
    ax.legend(labels, loc='upper left', fontsize=plt.rcParams['legend.fontsize'])
    fig.suptitle(f'{nek} {assay.capitalize()}: ADI Relative to Training Set' + ('' if feat == 'MFP' else f' ({feat})'))
    plt.tight_layout()
    snug(fig)
    fig.savefig(path)
    plt.close(fig)


def main(feats):
    rows = []
    for feat in feats:
        out_dir = OUT if feat == 'MFP' else f'{OUT}/uq_adi/{feat}'
        os.makedirs(out_dir, exist_ok=True)
        for nek, assay in DATASETS:
            adi = adi_vs_orig(nek, assay, feat)
            if adi is None:
                print(f'skip {nek} {assay} {feat}: no external file')
                continue
            plot_adi_histogram(adi, nek, assay, feat, f'{out_dir}/fig_3_{assay}_{nek}.png')
            hold, ext = adi['Test-Train'], adi['Ext-Train']
            rows.append({
                'feat': feat, 'dataset': f'{nek} {assay}',
                'n_train': len(adi['Train-Train']), 'n_holdout': len(hold), 'n_external': len(ext),
                'median_train': np.median(adi['Train-Train']), 'median_holdout': np.median(hold),
                'median_external': np.median(ext),
                'frac_external_below0': float((ext < 0).mean()),
                'p_external_gt_holdout': float((ext[:, None] > hold[None, :]).mean()),
                'mannwhitney_p_one_sided': mannwhitneyu(ext, hold, alternative='greater').pvalue,
            })
            print('done', feat, nek, assay, flush=True)
    os.makedirs(f'{OUT}/uq_adi', exist_ok=True)
    df = pd.DataFrame(rows)
    pcols = ['p_external_gt_holdout', 'mannwhitney_p_one_sided']  # keep full precision: tiny p-values must not round to 0
    num = [c for c in df.select_dtypes('number').columns if c not in pcols]
    df[num] = df[num].round(4)
    df.to_csv(f'{OUT}/uq_adi/adi_hist_medians.csv', index=False)


if __name__ == '__main__':
    main(sys.argv[1:] or ['MFP', 'MOE'])
