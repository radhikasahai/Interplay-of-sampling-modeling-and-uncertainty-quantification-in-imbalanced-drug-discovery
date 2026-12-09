"""Clustered heatmap of the positive/negative calls (compounds x the 9 final MFP models) for one dataset.

Adapted from full_clustermaps.py / clustermaps_p.py (commit e340edf), narrowed to one dataset. Exploratory only; no training.

Rows are compounds, columns are models, cells are each model's stored default call (`prediction`).
Rows and columns are clustered together over all compounds: Hamming distance on the 0/1 calls, average linkage, optimal leaf order.
Side bars: stored true label; consistent errors (>= 8 of the 9 models wrong: FP = true inactive called active, FN = true active called inactive).
BRF and BRF_W are balanced-random-forest undersampling models (stored under strategy ORIG), so they are labelled UNDER.
No compound ids or SMILES are drawn or printed.

Inputs: paper_results/all_{RF,GP}_prod_{external,holdout}_preds.csv (read through consistent_fn_fp.load_predictions).
Output: call_heatmaps/<dataset>_<split>_calls.png (300 dpi; git-ignored, created by the script).
Run (from this folder, repo .venv):  ../../.venv/bin/python prediction_heatmap.py [DATASET]      (default NEK2_binding)
"""
import sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import linkage

from consistent_fn_fp import DATASETS, MC, SPLITS, load_predictions, model_group

K = 8
ORDER = [('ORIG', 'RF'), ('ORIG', 'RF_W'), ('ORIG', 'GP_M'), ('UNDER', 'RF'), ('UNDER', 'GP_M'), ('UNDER', 'BRF'), ('UNDER', 'BRF_W'),
         ('SMOTE', 'RF'), ('SMOTE', 'GP_M')]
CALL = ['#eeeeee', '#1f4e79']                                  # predicted inactive, predicted active
LABEL = {1: '#e07b00', 0: '#9e9e9e'}                           # true active, true inactive
ERROR = {'consistent FP': '#c51b7d', 'consistent FN': '#1b9e77', '': '#ffffff'}
GROUP = {'ORIG': '#8da0cb', 'UNDER': '#66c2a5', 'SMOTE': '#fc8d62'}


def calls(preds, dataset):
    d = preds[(preds.NEK == dataset) & (preds.model_spec != 'GP_RBF')]
    d = d.assign(model=[f'{m} {model_group(s, m)}' for s, m in zip(d.strategy, d.model_spec)])
    X = d.pivot(index='compound_id', columns='model', values='prediction')
    X = X[[f'{m} {g}' for g, m in ORDER]]
    assert not X.isna().any().any()
    return X.astype(int), d.groupby('compound_id').true_label.first().loc[X.index]


def plot(dataset, split, out):
    X, y = calls(load_predictions(split), dataset)
    n = X.sum(axis=1)
    err = pd.Series('', index=X.index)
    err[(y == 0) & (n >= K)] = 'consistent FP'
    err[(y == 1) & (9 - n >= K)] = 'consistent FN'
    rows, cols = (linkage(a.values.astype(float), 'average', metric='hamming', optimal_ordering=True) for a in (X, X.T))
    side = pd.DataFrame({'true label': y.map(LABEL), 'consistent error': err.map(ERROR)})
    top = pd.Series([GROUP[c.split()[-1]] for c in X.columns], index=X.columns, name='strategy')
    g = sns.clustermap(X, row_linkage=rows, col_linkage=cols, row_colors=side, col_colors=top, cmap=CALL, vmin=0, vmax=1, figsize=(7.5, 9),
                       xticklabels=True, yticklabels=False, cbar_pos=None, dendrogram_ratio=(0.2, 0.1), rasterized=True)
    g.ax_heatmap.set_xlabel(''); g.ax_heatmap.set_ylabel(f'{len(X)} compounds')
    g.ax_heatmap.tick_params(axis='x', labelsize=8)
    handles = ([Patch(color=CALL[1], label='predicted active'), Patch(facecolor=CALL[0], edgecolor='k', label='predicted inactive'),
                Patch(color=LABEL[1], label=f'true active ({int((y == 1).sum())})'), Patch(color=LABEL[0], label=f'true inactive ({int((y == 0).sum())})')]
               + [Patch(color=ERROR[k], label=f'{k}, >= {K}/9 ({int((err == k).sum())})') for k in ('consistent FP', 'consistent FN')]
               + [Patch(color=c, label=f'{k} models') for k, c in GROUP.items()])
    g.fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(1.0, 0.9), fontsize=8, frameon=False)
    g.fig.suptitle(f'{dataset.replace("_", " ")}, {split}: calls of the 9 final MFP models', y=1.01, fontsize=11)
    path = out / f'{dataset}_{split}_calls.png'
    g.savefig(path, dpi=300, bbox_inches='tight'); plt.close(g.fig)
    print(f'{split}: {len(X)} compounds ({int((y == 1).sum())} active, {int((y == 0).sum())} inactive) x {X.shape[1]} models; '
          f'consistent FP {int((err == "consistent FP").sum())}, FN {int((err == "consistent FN").sum())}; {path}')


if __name__ == '__main__':
    dataset = sys.argv[1] if len(sys.argv) > 1 else 'NEK2_binding'
    assert dataset in DATASETS, dataset
    out = MC / 'call_heatmaps'; out.mkdir(exist_ok=True)
    for split in SPLITS:
        plot(dataset, split, out)
