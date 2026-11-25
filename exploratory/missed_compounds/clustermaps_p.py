"""Clustermaps of class-1 probability p (columns NOT clustered, ordered logically; rows clustered within true class)."""
import os
import numpy as np, pandas as pd, seaborn as sns
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.patheffects as pe
from scipy.cluster.hierarchy import linkage, leaves_list
from common_p import *

C, Pw, MODELS = load()
print("p range per model (min, max):"); print(Pw.agg(['min', 'max']).T.round(4).to_string())
assert Pw.min().min() >= 0 and Pw.max().max() <= 1
SETS = {'mfp12': [m for m in MODELS if '-MFP-' in m], 'all24': MODELS}
SC = {'ORIG': '#8da0cb', 'UNDER': '#66c2a5', 'SMOTE': '#fc8d62'}
TC = {'RF': '#a6761d', 'RF_W': '#e6ab02', 'BRF': '#e7298a', 'BRF_W': '#f1a0c8', 'GP_M': '#1b9e77', 'GP_RBF': '#7570b3'}
def ordered(X):
    if len(X) < 3: return list(X.index)
    return list(X.index[leaves_list(linkage(X.values.astype(float), 'average', metric='euclidean'))])
for tag, cols in SETS.items():
    os.makedirs(f"{OUT}/clustermaps_p_{tag}", exist_ok=True)
    ccol = pd.DataFrame({'strategy': [SC[m.split('-')[2]] for m in cols], 'model type': [TC[m.split('-')[0]] for m in cols]}, index=cols)
    for (nek, st), g in C.groupby(level=['NEK', 'set']):
        g = g.droplevel(['NEK', 'set']); p = Pw.loc[(nek, st)].loc[g.index, cols]
        act = g.true_label == 1
        order = ordered(p[act]) + ordered(p[~act])
        sh = g.loc[order]; X = p.loc[order]; na = int(act.sum()); ni = len(sh) - na
        cl = sh['cluster_0.4']; multi = cl[(cl >= 0) & sh.true_label.eq(1)].value_counts(); multi = multi[multi >= 2].index
        pal = dict(zip(multi, sns.color_palette('tab20', max(len(multi), 1))))
        rc = pd.DataFrame({'true label': sh.true_label.map({1: '#e07b00', 0: '#bbbbbb'}), 'Butina 0.4 cluster (>=2 actives)': [pal.get(c, '#ffffff') for c in cl]}, index=sh.index)
        cm = sns.clustermap(X, row_cluster=False, col_cluster=False, row_colors=rc, col_colors=ccol, cmap='viridis', vmin=0, vmax=1,
                            figsize=(10 if tag == 'all24' else 8, 11), xticklabels=True, yticklabels=False, cbar_pos=(0.93, 0.45, 0.015, 0.15), dendrogram_ratio=(0.0001, 0.0001), rasterized=True)
        cm.ax_heatmap.tick_params(axis='x', labelsize=7); cm.ax_heatmap.set_ylabel(''); cm.ax_heatmap.set_xlabel(''); cm.ax_heatmap.axhline(na, color='k', lw=0.8)
        n = len(cols); fs = 6 if n > 12 else 8
        for pos, m in enumerate(cols):
            for lo, hi, rot in ((0, na, 0), (na, len(sh), 90 if n > 12 else 0)):
                k = int(sh[m].iloc[lo:hi].sum())
                cm.ax_heatmap.text(pos + 0.5, (lo + hi) / 2, f"{k}/{hi - lo}", ha='center', va='center', rotation=rot, fontsize=fs, fontweight='bold', color='white',
                                   path_effects=[pe.withStroke(linewidth=2, foreground='black')])
        cm.fig.suptitle(f"{nek} {st}: all {len(sh)} compounds, p(class 1) for {n} {'MFP ' if tag == 'mfp12' else ''}models (colour 0-1, raw p; columns not clustered)\n"
                        f"actives ({na}) on top of black line, inactives ({ni}) below; rows clustered within class (euclidean on p, average linkage); overlaid k/n = called active (default 0.5 call) / compounds in block", fontsize=7, y=1.015)
        cm.savefig(f"{OUT}/clustermaps_p_{tag}/clustermap_p_{nek}_{st}.png", dpi=120, bbox_inches='tight'); plt.close(cm.fig)
print('done')
