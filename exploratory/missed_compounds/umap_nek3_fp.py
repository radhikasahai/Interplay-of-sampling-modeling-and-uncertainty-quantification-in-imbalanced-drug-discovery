"""Prototype Fig 7 alternative: NEK3 binding. UMAP fitted on ORIG train only (Jaccard on Morgan r2 2048 bits, n_neighbors 30, min_dist 0.1, random_state 42), external projected in.
Panel 1: ORIG train. Panel 2: external with consistent FPs (inactives called active by >=10/12 MFP models at 0.5) coloured by NEK3 pIC50. Shapes = chemical series."""
from pathlib import Path as _Path
REPO = str(_Path(__file__).resolve().parents[2])   # repo root
MC = str(_Path(__file__).resolve().parents[0])     # exploratory/missed_compounds
for _d in ('tables', 'clustermaps_mfp', 'clustermaps_p', 'clustermaps_thr', 'grids', 'umap_fp/consistent_fn', 'umap_fp/fp_scaffold_analysis', 'moe_vs_mfp', 'cluster_first', 'grids_mfp', 'clustermaps_nek5_ext_marked18', 'heatmaps'):
    _Path(MC, _d).mkdir(parents=True, exist_ok=True)
import numpy as np, pandas as pd, umap
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from common_p import *

NEK = 'NEK3_binding'; RAW = f"{REPO}/datasets"
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
def bits(smiles): return np.array([list(gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s))) for s in smiles], dtype=bool), [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles]
o = pd.read_csv(f"{RAW}/ORIG/{NEK}_MFP_ORIG.csv", usecols=['compound_id', 'base_rdkit_smiles', 'subset', 'active']); tr = o[o.subset == 'train'].reset_index(drop=True)
C, Pw, MODELS = load(); ext = C.loc[(NEK, 'external')].reset_index()[['compound_id', 'base_rdkit_smiles', 'true_label']]
Xtr, ftr = bits(tr.base_rdkit_smiles); Xex, fex = bits(ext.base_rdkit_smiles)
reducer = umap.UMAP(n_neighbors=30, metric='jaccard', min_dist=0.1, random_state=42); Etr = reducer.fit_transform(Xtr); Eex = reducer.transform(Xex)
tr[['u1', 'u2']] = Etr; ext[['u1', 'u2']] = Eex
FP = pd.read_csv(f"{OUT}/tables/consistent_FP_external_{NEK}.csv"); U = pd.read_csv(f"{OUT}/tables/pooled_external_FP_unique_compounds.csv").set_index('compound')
ext['is_fp'] = ext.compound_id.isin(FP.compound); ext = ext.merge(FP[['compound', 'NEK3_pIC50', 'nn_orig_train_id']].rename(columns={'compound': 'compound_id'}), on='compound_id', how='left')
ext['series'] = ext.compound_id.map(U.series)
# series families (Tanimoto >= 0.6 to a member FP) in train and external
famtr, famex = {}, {}
for s, g in ext[ext.is_fp].groupby('series'):
    mf = [fex[i] for i in g.index]; famtr[s] = np.array([DataStructs.BulkTanimotoSimilarity(f, ftr) for f in mf]).max(0) >= 0.6; famex[s] = np.array([DataStructs.BulkTanimotoSimilarity(f, fex) for f in mf]).max(0) >= 0.6
shape = {s: m for s, m in zip(sorted(famtr, key=lambda s: -ext[(ext.series == s)].shape[0]), ['o', '^', 's', 'D', 'P'])}
sname = {s: f"series {s} ({int(ext[ext.series == s].shape[0])} FPs)" for s in shape}
print('series shapes:', {s: (m, sname[s], 'train family', int(famtr[s].sum()), 'external family', int(famex[s].sum())) for s, m in shape.items()})
fig, ax = plt.subplots(1, 2, figsize=(13, 6), sharex=True, sharey=True)
col_tr = {1: '#e07b00', 0: '#bbbbbb'}
for a in ax: a.scatter(Etr[:, 0], Etr[:, 1], s=6, c='#dddddd', zorder=1, linewidths=0)
# panel 1: train
for s, m in shape.items():
    pass
a = ax[0]; a.scatter(tr.u1[tr.active == 0], tr.u2[tr.active == 0], s=8, c='#b0b0b0', zorder=2, label='train inactive'); a.scatter(tr.u1[tr.active == 1], tr.u2[tr.active == 1], s=14, c='#e07b00', zorder=3, label='train active')
nn_ids = set(FP.nn_orig_train_id); nnm = tr[tr.compound_id.isin(nn_ids)]; a.scatter(nnm.u1, nnm.u2, s=130, facecolors='none', edgecolors='black', linewidths=1.4, zorder=6, label='nearest train compound of a consistent FP')
for s, m in shape.items():
    t = tr[famtr[s]]; a.scatter(t.u1, t.u2, s=60, marker=m, c=[col_tr[v] for v in t.active], edgecolors='black', linewidths=0.8, zorder=5)
a.set_title(f"{NEK}: ORIG train (UMAP fitted here); outlined = nearest train compound of a consistent FP", fontsize=9)
# panel 2: external
a = ax[1]; bg = ext[~ext.is_fp]; a.scatter(bg.u1[bg.true_label == 0], bg.u2[bg.true_label == 0], s=10, c='#9ecae1', zorder=2, label='external inactive (not a consistent FP)'); a.scatter(bg.u1[bg.true_label == 1], bg.u2[bg.true_label == 1], s=18, c='#2166ac', zorder=3, label='external active')
for s, m in shape.items():
    e = ext[famex[s] & ~ext.is_fp]; a.scatter(e.u1, e.u2, s=50, marker=m, c=['#2166ac' if v else '#9ecae1' for v in e.true_label], edgecolors='black', linewidths=0.6, zorder=4)
trpos = tr.set_index('compound_id')[['u1', 'u2']]
vals = pd.to_numeric(ext.NEK3_pIC50.astype(str).str.replace('<', ''), errors='coerce'); cens = ext.NEK3_pIC50.astype(str).str.startswith('<')
for i, r in ext[ext.is_fp].iterrows(): a.plot([r.u1, trpos.loc[r.nn_orig_train_id, 'u1']], [r.u2, trpos.loc[r.nn_orig_train_id, 'u2']], c='#999999', lw=0.4, zorder=1.5)
for s, m in shape.items():
    f = ext[ext.is_fp & (ext.series == s)]; sc = a.scatter(f.u1, f.u2, s=110, marker=m, c=vals[f.index], cmap='plasma_r', vmin=4.5, vmax=6.0, edgecolors='black', linewidths=1.0, zorder=6)
    c_ = f[cens[f.index]]; a.scatter(c_.u1, c_.u2, s=8, marker='.', c='white', zorder=7)
a.scatter(trpos.loc[list(nn_ids), 'u1'], trpos.loc[list(nn_ids), 'u2'], s=130, facecolors='none', edgecolors='black', linewidths=1.0, zorder=5)
cb = fig.colorbar(sc, ax=ax[1], shrink=0.7, pad=0.01); cb.set_label('NEK3 pIC50 of consistent FPs (white dot = censored, <4.52)\nactive cutoff pIC50 >= 6', fontsize=8)
a.set_title(f"{NEK}: external projected into the train UMAP; consistent FPs coloured by pIC50; grey lines = FP to its nearest train compound", fontsize=9)
handles = [Line2D([], [], marker=m, ls='', mfc='white', mec='black', ms=8, label=sname[s] + f" (train family {int(famtr[s].sum())}, external family {int(famex[s].sum())})") for s, m in shape.items()]
ax[0].legend(handles=ax[0].get_legend_handles_labels()[0] + handles, loc='lower left', fontsize=7); ax[1].legend(fontsize=7, loc='lower left')
for a in ax: a.set_xlabel('UMAP-1'); a.set_ylabel('UMAP-2'); a.tick_params(labelsize=7)
fig.tight_layout(); fig.savefig(f"{OUT}/umap_fp/umap_NEK3_binding_consistent_FPs.png", dpi=160)
# does the embedding agree: FPs sit with train actives?
from scipy.spatial import cKDTree
kd = cKDTree(Etr); d, idx = kd.query(ext[['u1', 'u2']].values, k=5); frac_act = tr.active.values[idx].mean(1)
for name, m in (('consistent FPs', ext.is_fp), ('other external inactives', (~ext.is_fp) & (ext.true_label == 0)), ('external actives', ext.true_label == 1)):
    print(f"{name} (n={int(m.sum())}): median 2-D distance to nearest train compound {np.median(d[m.values, 0]):.2f}; mean share of 5 nearest train compounds (in the embedding) that are active {frac_act[m.values].mean():.2f}")
ext.to_csv(f"{OUT}/umap_fp/umap_NEK3_binding_external_coordinates.csv", index=False); tr.to_csv(f"{OUT}/umap_fp/umap_NEK3_binding_train_coordinates.csv", index=False)
