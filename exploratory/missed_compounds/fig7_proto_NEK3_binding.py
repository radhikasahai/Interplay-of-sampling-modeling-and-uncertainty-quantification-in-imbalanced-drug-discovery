"""Fig-7-style prototype for NEK3 binding: UMAP fitted on ORIG train only (Jaccard on Morgan r2 2048 bits, n_neighbors 30, min_dist 0.1, random_state 42, as in core fig_7.ipynb);
holdout and external are TRANSFORMED into it. Consistent FP = true inactive on external called active by >=10/12 MFP prod models at the stored default call. UMAP is illustrative."""
from pathlib import Path as _Path
REPO = str(_Path(__file__).resolve().parents[2])   # repo root
MC = str(_Path(__file__).resolve().parents[0])     # exploratory/missed_compounds
for _d in ('tables', 'clustermaps_mfp', 'clustermaps_p', 'clustermaps_thr', 'grids', 'umap_fp/consistent_fn', 'umap_fp/fp_scaffold_analysis', 'moe_vs_mfp', 'cluster_first', 'grids_mfp', 'clustermaps_nek5_ext_marked18', 'heatmaps'):
    _Path(MC, _d).mkdir(parents=True, exist_ok=True)
import numpy as np, pandas as pd, umap
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from collections import Counter
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from common_p import *

NEK = 'NEK3_binding'; RAW = f"{REPO}/datasets"; OUTD = f"{OUT}/umap_fp"
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
def bits(smiles): return np.array([list(gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s))) for s in smiles], dtype=bool), [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles]
o = pd.read_csv(f"{RAW}/ORIG/{NEK}_MFP_ORIG.csv", usecols=['compound_id', 'base_rdkit_smiles', 'subset', 'active'])
tr = o[o.subset == 'train'].reset_index(drop=True); ho = o[o.subset == 'test'].reset_index(drop=True)
C, Pw, MODELS = load(); MFP = [m for m in MODELS if '-MFP-' in m]
ext = C.loc[(NEK, 'external')].reset_index()[['compound_id', 'base_rdkit_smiles', 'true_label']]; ext['n05'] = C.loc[(NEK, 'external')][MFP].sum(axis=1).values
Xtr, ftr = bits(tr.base_rdkit_smiles); Xho, fho = bits(ho.base_rdkit_smiles); Xex, fex = bits(ext.base_rdkit_smiles)
reducer = umap.UMAP(n_neighbors=30, metric='jaccard', min_dist=0.1, random_state=42); Etr = reducer.fit_transform(Xtr); Eho = reducer.transform(Xho); Eex = reducer.transform(Xex)
tr[['u1', 'u2']] = Etr; ho[['u1', 'u2']] = Eho; ext[['u1', 'u2']] = Eex
FP = pd.read_csv(f"{OUT}/tables/consistent_FP_external_{NEK}.csv"); U = pd.read_csv(f"{OUT}/tables/pooled_external_FP_unique_compounds.csv").set_index('compound')
ext['is_fp'] = ext.compound_id.isin(FP.compound); assert ext.is_fp.sum() == 23 and (ext[ext.is_fp].n05 >= 10).all()
ext = ext.merge(FP[['compound', 'NEK3_pIC50', 'nn_orig_train_id']].rename(columns={'compound': 'compound_id'}), on='compound_id', how='left'); ext['series'] = ext.compound_id.map(U.series)
# series families
SNAME = {4: 'series 4: 4-aryl-2-(morpholinoanilino)-pyrimidines', 2: 'series 2: pyrazolo[1,5-b]pyridazine anilino-pyrimidines', 6: 'series 6: singleton (SMDC_1191216)'}; SHAPE = {4: 'o', 2: '^', 6: 's'}
famtr, famho, famex = {}, {}, {}
for s, g in ext[ext.is_fp].groupby('series'):
    mf = [fex[i] for i in g.index]; mx = lambda ref: np.array([DataStructs.BulkTanimotoSimilarity(f, ref) for f in mf]).max(0) >= 0.6
    famtr[int(s)], famho[int(s)], famex[int(s)] = mx(ftr), mx(fho), mx(fex)
# ---------- quantification: embedding vs fingerprint nearest train-active distances
act = tr.active.values == 1; kd_all = cKDTree(Etr); kd_act = cKDTree(Etr[act]); fa = [f for f, a in zip(ftr, tr.active) if a == 1]
dE_act = kd_act.query(ext[['u1', 'u2']].values)[0]; dF_act = np.array([1 - max(DataStructs.BulkTanimotoSimilarity(f, fa)) for f in fex])
dk, ik = kd_all.query(ext[['u1', 'u2']].values, k=5); share5 = tr.active.values[ik].mean(1)
grp = {'consistent FPs': ext.is_fp.values, 'other external inactives': ((~ext.is_fp) & (ext.true_label == 0)).values, 'external actives': (ext.true_label == 1).values}
rows = []
for g, m in grp.items(): rows.append(dict(group=g, n=int(m.sum()), median_embed_dist_to_nearest_train_active=np.median(dE_act[m]), median_fingerprint_dist_to_nearest_train_active=np.median(dF_act[m]), mean_share_active_among_5_nearest_embedded_train=share5[m].mean(), share_with_majority_active_5NN=(share5[m] > 0.5).mean()))
Q = pd.DataFrame(rows); rho_all = spearmanr(dE_act, dF_act)[0]; rho_fp = spearmanr(dE_act[grp['consistent FPs']], dF_act[grp['consistent FPs']])[0]
Q['spearman_embed_vs_fingerprint_nearest_active_dist(all external)'] = rho_all; Q['spearman(FPs only)'] = rho_fp; Q.to_csv(f"{OUTD}/fig7_proto_NEK3_binding_localization.csv", index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 20); print(Q.round(3).to_string(index=False))
# ---------- figure (v2: no purple rings; smaller outlined series markers; zoom row; tables on the right)
from matplotlib.gridspec import GridSpec
vals = pd.to_numeric(ext.NEK3_pIC50.astype(str).str.replace('<', ''), errors='coerce'); cens = ext.NEK3_pIC50.astype(str).str.startswith('<').values
nn_ids = set(FP.nn_orig_train_id); trpos = tr.set_index('compound_id')[['u1', 'u2']]; col = {1: '#e07b00', 0: '#9e9e9e'}
allx = np.r_[Etr[:, 0], Eho[:, 0], Eex[:, 0]]; ally = np.r_[Etr[:, 1], Eho[:, 1], Eex[:, 1]]; XL = (allx.min() - 0.3, allx.max() + 0.3); YL = (ally.min() - 0.3, ally.max() + 0.3)
# zoom box around the series members (train family, holdout family, external family, FPs) plus a margin
ZS = [s_ for s_ in SHAPE if s_ != 6]   # zoom excludes the singleton (series 6); it is visible on the full UMAPs
pts = [ext[ext.is_fp & ext.series.isin(ZS)][['u1', 'u2']].values]
for s_ in ZS: pts += [tr[famtr[s_]][['u1', 'u2']].values, ho[famho[s_]][['u1', 'u2']].values, ext[famex[s_]][['u1', 'u2']].values]
pts = np.vstack(pts); zx = (pts[:, 0].min() - 0.35, pts[:, 0].max() + 0.35); zy = (pts[:, 1].min() - 0.35, pts[:, 1].max() + 0.35)

OFFS = [(14, 16), (14, -18), (-46, 16), (-46, -18), (28, 4), (-52, 0), (0, 24), (0, -26)]
def label_nn(a):
    items = sorted([(trpos.loc[c, 'u1'], trpos.loc[c, 'u2'], c) for c in nn_ids if zx[0] <= trpos.loc[c, 'u1'] <= zx[1] and zy[0] <= trpos.loc[c, 'u2'] <= zy[1]])
    for k, (x, y, c) in enumerate(items): a.annotate(c, (x, y), fontsize=6, xytext=OFFS[k % len(OFFS)], textcoords='offset points', ha='center', zorder=11, bbox=dict(boxstyle='round,pad=0.1', fc='white', ec='none', alpha=0.8))
def background(a, zoom):
    sbg = 14 if zoom else 5
    a.scatter(tr.u1[tr.active == 0], tr.u2[tr.active == 0], s=sbg, c='#c9c9c9', zorder=2, linewidths=0); a.scatter(tr.u1[tr.active == 1], tr.u2[tr.active == 1], s=sbg * 2, c='#e07b00', zorder=3, linewidths=0)
def panelTrain(a, zoom=False):
    background(a, zoom)
    a.scatter(ho.u1[ho.active == 0], ho.u2[ho.active == 0], s=14 if zoom else 8, c='#9e9e9e', marker='x', linewidths=0.6, zorder=2); a.scatter(ho.u1[ho.active == 1], ho.u2[ho.active == 1], s=34 if zoom else 16, c='#e07b00', marker='x', linewidths=0.9, zorder=3)
    for s_, m in SHAPE.items():
        t = tr[famtr[s_]]; a.scatter(t.u1, t.u2, s=70 if zoom else 26, marker=m, c=[col[v] for v in t.active], edgecolors='black', linewidths=0.7 if zoom else 0.5, zorder=5)
        h = ho[famho[s_]]; a.scatter(h.u1, h.u2, s=50 if zoom else 20, marker=m, c=[col[v] for v in h.active], edgecolors='black', linewidths=0.6, alpha=0.65, zorder=4)
def panelExt(a, zoom=False, cbar=False):
    a.scatter(Etr[~act, 0], Etr[~act, 1], s=5 if not zoom else 14, c='#c9c9c9', alpha=0.85, zorder=10, linewidths=0); a.scatter(Etr[act, 0], Etr[act, 1], s=10 if not zoom else 28, c='#e07b00', alpha=0.9, zorder=11, linewidths=0)
    bg = ext[~ext.is_fp]; a.scatter(bg.u1[bg.true_label == 0], bg.u2[bg.true_label == 0], s=8 if not zoom else 22, c='#9ecae1', zorder=2, linewidths=0); a.scatter(bg.u1[bg.true_label == 1], bg.u2[bg.true_label == 1], s=20 if not zoom else 45, c='#2166ac', zorder=3, linewidths=0)
    for s_, m in SHAPE.items():
        e = ext[famex[s_] & ~ext.is_fp.values]; a.scatter(e.u1, e.u2, s=26 if not zoom else 60, marker=m, c=['#2166ac' if v else '#9ecae1' for v in e.true_label], edgecolors='black', linewidths=0.4, zorder=4)
    if zoom:
        for cid in nn_ids:
            x, y = trpos.loc[cid, 'u1'], trpos.loc[cid, 'u2']; a.scatter([x], [y], s=26, c='#e07b00', marker='.', zorder=6)
    for s_, m in SHAPE.items():
        f = ext[ext.is_fp & (ext.series == s_)]; sc = a.scatter(f.u1, f.u2, s=36 if not zoom else 100, marker=m, c=vals[f.index], cmap='viridis', vmin=4.5, vmax=6.0, edgecolors='black', linewidths=0.6 if not zoom else 0.9, zorder=7)
    return sc
fig = plt.figure(figsize=(14, 6.8)); gs = GridSpec(1, 3, figure=fig, width_ratios=[1, 1, 0.03], wspace=0.17, left=0.05, right=0.97, bottom=0.1, top=0.84)
aA, aB, aCB = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])
sc = panelExt(aA); panelExt(aB, True)
aA.set_xlim(*XL); aA.set_ylim(*YL); aB.set_xlim(*zx); aB.set_ylim(*zy)
for a_, t_ in ((aA, 'A  external compounds projected into the ORIG-train UMAP\ndashed box = region shown in B'), (aB, 'B  zoom around the series\nsame region as the dashed box in A')):
    a_.set_title(t_, fontsize=9); a_.set_xlabel('UMAP-1', fontsize=8); a_.set_ylabel('UMAP-2', fontsize=8); a_.tick_params(labelsize=7)
from matplotlib.patches import Rectangle
aA.add_patch(Rectangle((zx[0], zy[0]), zx[1] - zx[0], zy[1] - zy[0], fill=False, ec='#444444', lw=0.8, ls='--'))
cb = fig.colorbar(sc, cax=aCB); cb.set_label('NEK3 pIC50 of the consistent FPs\n(active cutoff 6.0 = top of scale)', fontsize=7.5, labelpad=6); cb.ax.tick_params(labelsize=7); aCB.set_title('A, B', fontsize=8)
hs = [Line2D([], [], marker=SHAPE[s_], ls='', mfc='white', mec='black', ms=7, label=f"{SNAME[s_].split(': ')[0] if ': ' in SNAME[s_] else ''}{': ' if ': ' in SNAME[s_] else ''}{SNAME[s_].split(': ')[-1]} ({int(ext[ext.is_fp & (ext.series == s_)].shape[0])} FPs)") for s_ in SHAPE]
aA.legend(handles=[Line2D([], [], marker='.', ls='', c='#e07b00', label='ORIG train active (on top)'), Line2D([], [], marker='.', ls='', c='#c9c9c9', label='ORIG train inactive (on top)'), Line2D([], [], marker='.', ls='', c='#2166ac', label='external active'), Line2D([], [], marker='.', ls='', c='#9ecae1', label='external inactive, called inactive'),
                   Line2D([], [], marker='o', ls='', mfc='#21908d', mec='black', ms=7, label='consistent FP (colour = pIC50)')] + hs, loc='lower left', fontsize=6.3)
# ---- table E: per-series counts (series as columns)
rows = {}
for s_ in SHAPE:
    fe = ext[famex[s_]]; rows[f"S{int(s_)}"] = [int(tr[famtr[s_]].active.sum()), int((tr[famtr[s_]].active == 0).sum()), int((fe.true_label == 1).sum()), int(((fe.true_label == 0) & ~fe.is_fp).sum()), int(fe.is_fp.sum())]
labels = ['train actives', 'train inactives', 'external actives', 'ext. inactives, called inactive', 'ext. consistent FPs']
T = pd.DataFrame(rows, index=labels); T.loc['external total'] = T.loc[['external actives', 'ext. inactives, called inactive', 'ext. consistent FPs']].sum(); T['all series'] = T.sum(axis=1); T.to_csv(f"{OUTD}/fig7_proto_NEK3_binding_series_counts.csv")
def draw_table(ax, cells, rowl, coll, title, fs, scale_y, first_w=0.34):
    ax.axis('off'); n = len(coll); cw = [first_w] + [(1 - first_w) / n] * n
    body = [[rowl[i]] + list(np.asarray(cells)[i]) for i in range(len(rowl))]
    tb = ax.table(cellText=body, colLabels=[''] + list(coll), cellLoc='center', loc='upper center', bbox=[0.0, 1 - scale_y, 1.0, scale_y], colWidths=cw); tb.auto_set_font_size(False); tb.set_fontsize(fs)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor('#cccccc'); cell.set_linewidth(0.6)
        if r == 0 or c == 0: cell.set_facecolor('#f0f0f0'); cell.set_text_props(fontweight='bold')
        if c == 0: cell.set_text_props(ha='left'); cell._loc = 'left'
    ax.set_title(title, fontsize=9, loc='left')
# ---- table F: fingerprint (1 - Tanimoto) nearest-TRAIN-active distances
Fp = ext[ext.is_fp].assign(fp_dist=dF_act[ext.is_fp.values], emb_dist=dE_act[ext.is_fp.values]).merge(FP[['compound', 'nn_train_active_id']].rename(columns={'compound': 'compound_id'}), on='compound_id').sort_values(['series', 'fp_dist'])
cols_F, cells_F = [], []
def fcell(d, e, ids=None):
    c = Counter(ids).most_common(1)[0] if ids is not None and len(ids) else ('', 0)
    return [str(len(d)), f"{np.median(d):.2f}", f"{np.min(d):.2f}", f"{np.max(d):.2f}", f"{np.median(e):.2f}"]
for s_ in SHAPE:
    g_ = Fp[Fp.series == s_]; cols_F.append(f"FPs\nS{int(s_)}"); cells_F.append(fcell(g_.fp_dist.values, g_.emb_dist.values, list(g_.nn_train_active_id)))
cols_F.append('all FPs'); cells_F.append(fcell(Fp.fp_dist.values, Fp.emb_dist.values, list(Fp.nn_train_active_id)))
for nm_, m_ in (('other ext.\ninactives', grp['other external inactives']), ('external\nactives', grp['external actives'])): cols_F.append(nm_); cells_F.append(fcell(dF_act[m_], dE_act[m_]))
rowsF_lab = ['n compounds', 'median fp. distance', 'min fp. distance', 'max fp. distance', 'median UMAP distance']
CF = pd.DataFrame(np.array(cells_F).T, index=rowsF_lab, columns=cols_F); CF.to_csv(f"{OUTD}/fig7_proto_NEK3_binding_nearest_active_distance_summary.csv")
fig.suptitle('NEK3 binding: consistent external false positives (true inactives called active by >= 10 of 12 MFP models at the default call; n = 23) in the ORIG-train UMAP\nUMAP fitted on ORIG train only (Jaccard on 2048-bit Morgan r2, n_neighbors 30, min_dist 0.1, random_state 42); external compounds projected in; illustrative', fontsize=10.5, y=0.975)
fig.savefig(f"{OUTD}/fig_7_proto_NEK3_binding.png", dpi=200, bbox_inches='tight')
f3, a3 = plt.subplots(figsize=(6, 3.2)); draw_table(a3, T.values.astype(str), list(T.index), list(T.columns), 'E', 8, 0.85); f3.savefig(f"{OUTD}/fig_7_proto_NEK3_binding_tableE.png", dpi=170, bbox_inches='tight'); plt.close(f3)
f4, a4 = plt.subplots(figsize=(8, 3)); draw_table(a4, CF.values, rowsF_lab, cols_F, 'F', 7, 0.75); f4.savefig(f"{OUTD}/fig_7_proto_NEK3_binding_tableF.png", dpi=170, bbox_inches='tight'); plt.close(f4)
Fp[['compound_id', 'series', 'NEK3_pIC50', 'fp_dist', 'emb_dist', 'nn_train_active_id']].to_csv(f"{OUTD}/fig7_proto_NEK3_binding_FP_nearest_active_distances.csv", index=False)
ext.assign(embed_dist_nearest_train_active=dE_act, fingerprint_dist_nearest_train_active=dF_act, share_active_5NN_embedded=share5, pIC50_value=vals.values, censored=cens, set='external').to_csv(f"{OUTD}/fig7_proto_NEK3_binding_external_coordinates.csv", index=False)
pd.concat([tr.assign(set='train'), ho.assign(set='holdout')]).to_csv(f"{OUTD}/fig7_proto_NEK3_binding_train_holdout_coordinates.csv", index=False)
print('done')
