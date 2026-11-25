"""Clustermaps with EVERY compound (no rows dropped): MFP 12 models and all 24 models.
True label is the first clustering level: actives and inactives are clustered separately (hamming, average linkage)
and stacked, actives on top; columns (models) are clustered on all rows. Run with the repo .venv."""
import os
import pandas as pd, seaborn as sns
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from scipy.cluster.hierarchy import linkage, leaves_list

OUT = os.path.dirname(os.path.abspath(__file__))
C = pd.read_csv(f"{OUT}/tables/per_compound_calls_clusters.csv")
# BRF / BRF_W use bootstrap undersampling, so label their strategy UNDER (stored as ORIG in the results files)
C = C.rename(columns={'BRF-MFP-ORIG': 'BRF-MFP-UNDER', 'BRF_W-MFP-ORIG': 'BRF_W-MFP-UNDER', 'BRF-MOE-ORIG': 'BRF-MOE-UNDER', 'BRF_W-MOE-ORIG': 'BRF_W-MOE-UNDER'})
ALL = [c for c in C.columns if c.split('-')[-1] in ('ORIG', 'UNDER', 'SMOTE') and c.count('-') == 2]
SETS = {'mfp12': [m for m in ALL if '-MFP-' in m], 'all24': ALL}
assert len(ALL) == 24

def ordered(X):
    if len(X) < 3: return list(X.index)
    return list(X.index[leaves_list(linkage(X.values.astype(float), 'average', metric='hamming'))])

SC = {'ORIG': '#8da0cb', 'UNDER': '#66c2a5', 'SMOTE': '#fc8d62'}
TC = {'RF': '#a6761d', 'RF_W': '#e6ab02', 'BRF': '#e7298a', 'BRF_W': '#f1a0c8', 'GP_M': '#1b9e77', 'GP_RBF': '#7570b3'}
for tag, cols in SETS.items():
    os.makedirs(f"{OUT}/clustermaps_full_{tag}", exist_ok=True)
    ccol = pd.DataFrame({'strategy': [SC[m.split('-')[2]] for m in cols], 'model type': [TC[m.split('-')[0]] for m in cols]}, index=cols)
    for (nek, st), g in C.groupby(['NEK', 'set']):
        g = g.set_index('compound_id')
        order = ordered(g[g.true_label == 1][cols]) + ordered(g[g.true_label == 0][cols])
        sh = g.loc[order]; X = sh[cols].astype(int)
        cl = sh['cluster_0.4']; multi = cl[(cl >= 0) & sh.true_label.eq(1)].value_counts(); multi = multi[multi >= 2].index
        pal = dict(zip(multi, sns.color_palette('tab20', max(len(multi), 1))))
        rc = pd.DataFrame({'true label': sh.true_label.map({1: '#e07b00', 0: '#bbbbbb'}),
                           'Butina 0.4 cluster (>=2 actives)': [pal.get(c, '#ffffff') for c in cl]}, index=sh.index)
        cm = sns.clustermap(X, row_cluster=False, col_cluster=True, row_colors=rc, col_colors=ccol, metric='hamming', method='average',
                            cmap=['#f2f2f2', '#1f4e79'], vmin=0, vmax=1, figsize=(10 if tag == 'all24' else 8, 11),
                            xticklabels=True, yticklabels=False, cbar_pos=None, dendrogram_ratio=(0.0001, 0.08), rasterized=True)
        cm.ax_heatmap.tick_params(axis='x', labelsize=7); cm.ax_heatmap.set_ylabel('')
        na = int((sh.true_label == 1).sum())
        cm.ax_heatmap.axhline(na, color='k', lw=0.8)
        # overlay per-column k/n (compounds called active) inside the true-active and true-inactive blocks
        ni = len(sh) - na; col_order = cm.dendrogram_col.reordered_ind; n = len(col_order)
        fs = 6 if n > 12 else 8
        for pos, j in enumerate(col_order):
            m = cols[j]
            for (lo, hi, rot) in ((0, na, 0), (na, len(sh), 90 if n > 12 else 0)):
                cm.ax_heatmap.text(pos + 0.5, (lo + hi) / 2, f"{int(X[m].iloc[lo:hi].sum())}/{hi - lo}", ha='center', va='center', rotation=rot,
                                   fontsize=fs, fontweight='bold', color='white', path_effects=[pe.withStroke(linewidth=2, foreground='black')])
        cm.fig.suptitle(f"{nek} {st}: all {len(sh)} compounds, {len(cols)} {'MFP ' if tag=='mfp12' else ''}models (actives {na} on top of black line, then {len(sh)-na} inactives)\n"
                        "dark = predicted active; rows clustered within true class, columns on calls (hamming, average); overlaid k/n = compounds called active / compounds in that true block (top: actives, below line: inactives)", fontsize=7.5, y=1.0)
        cm.savefig(f"{OUT}/clustermaps_full_{tag}/clustermap_full_{nek}_{st}.png", dpi=120, bbox_inches='tight'); plt.close(cm.fig)
print('done')
