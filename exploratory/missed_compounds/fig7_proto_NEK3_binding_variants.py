"""Fig-7-style prototype for NEK3 binding: UMAP fitted on ORIG train only (Jaccard on Morgan r2 2048 bits, n_neighbors 30, min_dist 0.1, random_state 42, as in core fig_7.ipynb);
holdout and external are TRANSFORMED into it. Consistent FP = true inactive on external called active by >=10/12 MFP prod models at the stored default call. UMAP is illustrative."""
from pathlib import Path as _Path
REPO = str(_Path(__file__).resolve().parents[2])   # repo root
MC = str(_Path(__file__).resolve().parents[0])     # exploratory/missed_compounds
for _d in ('tables', 'clustermaps_mfp', 'clustermaps_p', 'clustermaps_thr', 'grids', 'umap_fp/consistent_fn', 'umap_fp/fp_scaffold_analysis', 'moe_vs_mfp', 'cluster_first', 'grids_mfp', 'clustermaps_nek5_ext_marked18', 'heatmaps'):
    _Path(MC, _d).mkdir(parents=True, exist_ok=True)
import sys, numpy as np, pandas as pd, umap
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from collections import Counter
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from common_p import *

SCHEME = sys.argv[1]; EMB = sys.argv[3] if len(sys.argv) > 3 else None; SUF = ('_' + EMB) if EMB else ('' if (len(sys.argv) > 2 and sys.argv[2] == 'default') else '_' + SCHEME)
BYCLU = len(sys.argv) > 4 and sys.argv[4] == 'byclusters'; SUF = SUF + ('_byclusters' if BYCLU else '')
LW = 0.4 if BYCLU else 0.7
C_EXA, C_EXI, C_TRA, C_TRI = ('#2166ac', '#9ecae1', '#b2182b', '#f08a96') if BYCLU else ('#2166ac', '#9ecae1', '#1a9850', '#c9c9c9')   # external active/inactive, ORIG train active/inactive (by-clusters variant: external = dark/light blue, train = dark/light red)
MDESC = {None: ('UMAP', 'UMAP fitted on ORIG train only (Jaccard on 2048-bit Morgan r2, n_neighbors 30, min_dist 0.1, random_state 42); external compounds projected in'),
         'umap_tight': ('UMAP', 'UMAP with tighter settings (n_neighbors 12, min_dist 0.4, spread 1.8) fitted on ORIG train only (Jaccard on 2048-bit Morgan r2); external compounds projected in'),
         'tsne_joint': ('t-SNE', 't-SNE fitted jointly on ORIG train + external (precomputed Tanimoto distance, 2048-bit Morgan r2, perplexity 30, random_state 42)'),
         'tsne': ('t-SNE', 'openTSNE fitted on ORIG train only (Jaccard on 2048-bit Morgan r2, perplexity 30, no early exaggeration, PCA init, random_state 42);\nexternal compounds placed with openTSNE embedding.transform (genuine t-SNE transform)'),
         'umap_tsnelike': ('UMAP', 't-SNE-like UMAP fitted on ORIG train only (Jaccard on 2048-bit Morgan r2, n_neighbors 15, min_dist 0.3, spread 1.5, random init, repulsion 2, negative_sample_rate 20, 1000 epochs);\nexternal compounds projected in')}
AX, DESC = MDESC[EMB]
NEK = 'NEK3_binding'; RAW = f"{REPO}/datasets"; OUTD = f"{OUT}/umap_fp"
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
def bits(smiles): return np.array([list(gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s))) for s in smiles], dtype=bool), [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles]
o = pd.read_csv(f"{RAW}/ORIG/{NEK}_MFP_ORIG.csv", usecols=['compound_id', 'base_rdkit_smiles', 'subset', 'active'])
tr = o[o.subset == 'train'].reset_index(drop=True); ho = o[o.subset == 'test'].reset_index(drop=True)
C, Pw, MODELS = load(); MFP = [m for m in MODELS if '-MFP-' in m]
ext = C.loc[(NEK, 'external')].reset_index()[['compound_id', 'base_rdkit_smiles', 'true_label']]; ext['n05'] = C.loc[(NEK, 'external')][MFP].sum(axis=1).values
Xtr, ftr = bits(tr.base_rdkit_smiles); Xho, fho = bits(ho.base_rdkit_smiles); Xex, fex = bits(ext.base_rdkit_smiles)
if EMB:      # alternative embedding: coordinates saved by fig7_embeddings.py (train + external only; holdout is not embedded)
    ec_ = pd.read_csv(f"{OUTD}/emb_{EMB}.csv").set_index('compound_id'); Etr = ec_.loc[tr.compound_id, ['u1', 'u2']].values; Eex = ec_.loc[ext.compound_id, ['u1', 'u2']].values; Eho = np.full((len(ho), 2), np.nan)
else:
    reducer = umap.UMAP(n_neighbors=30, metric='jaccard', min_dist=0.1, random_state=42); Etr = reducer.fit_transform(Xtr); Eho = reducer.transform(Xho); Eex = reducer.transform(Xex)
Etr, Eho, Eex = Etr[:, ::-1].copy(), Eho[:, ::-1].copy(), Eex[:, ::-1].copy()   # axes flipped (transposed): embedding dim 2 on x, dim 1 on y
tr[['u1', 'u2']] = Etr; ho[['u1', 'u2']] = Eho; ext[['u1', 'u2']] = Eex
FP = pd.read_csv(f"{OUT}/tables/consistent_FP_external_{NEK}.csv"); U = pd.read_csv(f"{OUT}/tables/pooled_external_FP_unique_compounds.csv").set_index('compound')
ext['is_fp'] = ext.compound_id.isin(FP.compound); assert ext.is_fp.sum() == 23 and (ext[ext.is_fp].n05 >= 10).all()
ext = ext.merge(FP[['compound', 'NEK3_pIC50', 'nn_orig_train_id']].rename(columns={'compound': 'compound_id'}), on='compound_id', how='left'); ext['series'] = ext.compound_id.map(U.series)
# groups (scheme: butina = label-free pooled Butina 0.6 clusters of train+holdout+external; merged = S2 + S4 merged)
SHORT = {}
if SCHEME == 'merged':
    ext['series'] = ext.series.replace({2.0: 4.0}); SNAME = {4: 'A: anilino-pyrimidines (S4 + S2)', 6: 'B: singleton (SMDC_1191216)'}; SHAPE = {4: 'o', 6: 's'}; SHORT = {4: 'A', 6: 'B'}
    famtr, famho, famex = {}, {}, {}
    for s_, g in ext[ext.is_fp].groupby('series'):
        mf = [fex[i] for i in g.index]; mx = lambda ref: np.array([DataStructs.BulkTanimotoSimilarity(f, ref) for f in mf]).max(0) >= 0.6
        famtr[int(s_)], famho[int(s_)], famex[int(s_)] = mx(ftr), mx(fho), mx(fex)
elif SCHEME == 'butina':
    mem = pd.read_csv(f"{OUTD}/NEK3_binding_pooled_butina_membership.csv"); mb = mem.set_index('compound_id')['butina_0.6']
    ext['series'] = np.where(ext.is_fp, ext.compound_id.map(mb), np.nan)
    SNAME = {0: 'B0: consistent FPs in Butina 0.6 cluster 0', 1: 'B1: consistent FPs in Butina 0.6 cluster 1', 21: 'B21: consistent FP in Butina 0.6 cluster 21'}; SHAPE = {0: 'o', 1: '^', 21: 's'}; SHORT = {0: 'B0', 1: 'B1', 21: 'B21'}
    famtr = {g_: (tr.compound_id.map(mb).values == g_) for g_ in SHAPE}; famho = {g_: (ho.compound_id.map(mb).values == g_) for g_ in SHAPE}; famex = {g_: (ext.compound_id.map(mb).values == g_) for g_ in SHAPE}
short = lambda s_: SHORT.get(s_, f"S{int(s_)}")
# ---------- quantification: embedding vs fingerprint nearest train-active distances
act = tr.active.values == 1; kd_all = cKDTree(Etr); kd_act = cKDTree(Etr[act]); fa = [f for f, a in zip(ftr, tr.active) if a == 1]
dE_act = kd_act.query(ext[['u1', 'u2']].values)[0]; dF_act = np.array([1 - max(DataStructs.BulkTanimotoSimilarity(f, fa)) for f in fex])
dk, ik = kd_all.query(ext[['u1', 'u2']].values, k=5); share5 = tr.active.values[ik].mean(1)
grp = {'consistent FPs': ext.is_fp.values, 'other external inactives': ((~ext.is_fp) & (ext.true_label == 0)).values, 'external actives': (ext.true_label == 1).values}
rows = []
for g, m in grp.items(): rows.append(dict(group=g, n=int(m.sum()), median_embed_dist_to_nearest_train_active=np.median(dE_act[m]), median_fingerprint_dist_to_nearest_train_active=np.median(dF_act[m]), mean_share_active_among_5_nearest_embedded_train=share5[m].mean(), share_with_majority_active_5NN=(share5[m] > 0.5).mean()))
Q = pd.DataFrame(rows); rho_all = spearmanr(dE_act, dF_act)[0]; rho_fp = spearmanr(dE_act[grp['consistent FPs']], dF_act[grp['consistent FPs']])[0]
Q['spearman_embed_vs_fingerprint_nearest_active_dist(all external)'] = rho_all; Q['spearman(FPs only)'] = rho_fp; Q.to_csv(f"{OUTD}/fig7_proto_NEK3_binding{SUF}_localization.csv", index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 20); print(Q.round(3).to_string(index=False))
# ---------- figure (v2: no purple rings; smaller outlined series markers; zoom row; tables on the right)
from matplotlib.gridspec import GridSpec
vals = pd.to_numeric(ext.NEK3_pIC50.astype(str).str.replace('<', ''), errors='coerce'); cens = ext.NEK3_pIC50.astype(str).str.startswith('<').values
nn_ids = set(FP.nn_orig_train_id); trpos = tr.set_index('compound_id')[['u1', 'u2']]; col = {1: C_TRA, 0: '#9e9e9e'}
allx = np.r_[Etr[:, 0], Eho[:, 0], Eex[:, 0]]; ally = np.r_[Etr[:, 1], Eho[:, 1], Eex[:, 1]]; XL = (np.nanmin(allx) - 0.03 * np.ptp(allx[~np.isnan(allx)]), np.nanmax(allx) + 0.03 * np.ptp(allx[~np.isnan(allx)])); YL = (np.nanmin(ally) - 0.03 * np.ptp(ally[~np.isnan(ally)]), np.nanmax(ally) + 0.03 * np.ptp(ally[~np.isnan(ally)]))
# zoom box around the series members (train family, holdout family, external family, FPs) plus a margin
ZS = [s_ for s_ in SHAPE if (ext.is_fp & (ext.series == s_)).sum() >= 2]   # zoom excludes singleton groups
pts = [ext[ext.is_fp & ext.series.isin(ZS)][['u1', 'u2']].values]
if SCHEME == 'butina':   # zoom to ALL members (train + external) of Butina clusters 0 and 1
    pts = [ext[ext.compound_id.map(mb).isin([0, 1, 21]).values][['u1', 'u2']].values, tr[tr.compound_id.map(mb).isin([0, 1, 21]).values][['u1', 'u2']].values]
pts = np.vstack(pts); pts = pts[~np.isnan(pts).any(1)]; mg = (0.06 if SCHEME == 'butina' else 0.17) * max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])); zx = (pts[:, 0].min() - mg, pts[:, 0].max() + mg); zy = (pts[:, 1].min() - mg, pts[:, 1].max() + mg)

OFFS = [(14, 16), (14, -18), (-46, 16), (-46, -18), (28, 4), (-52, 0), (0, 24), (0, -26)]
def label_nn(a):
    items = sorted([(trpos.loc[c, 'u1'], trpos.loc[c, 'u2'], c) for c in nn_ids if zx[0] <= trpos.loc[c, 'u1'] <= zx[1] and zy[0] <= trpos.loc[c, 'u2'] <= zy[1]])
    for k, (x, y, c) in enumerate(items): a.annotate(c, (x, y), fontsize=6, xytext=OFFS[k % len(OFFS)], textcoords='offset points', ha='center', zorder=11, bbox=dict(boxstyle='round,pad=0.1', fc='white', ec='none', alpha=0.8))
def background(a, zoom):
    sbg = 14 if zoom else 5
    a.scatter(tr.u1[tr.active == 0], tr.u2[tr.active == 0], s=sbg, c='#c9c9c9', zorder=2, linewidths=0); a.scatter(tr.u1[tr.active == 1], tr.u2[tr.active == 1], s=sbg * 2, c=C_TRA, zorder=3, linewidths=0)
def panelTrain(a, zoom=False):
    background(a, zoom)
    a.scatter(ho.u1[ho.active == 0], ho.u2[ho.active == 0], s=14 if zoom else 8, c='#9e9e9e', marker='x', linewidths=0.6, zorder=2); a.scatter(ho.u1[ho.active == 1], ho.u2[ho.active == 1], s=34 if zoom else 16, c=C_TRA, marker='x', linewidths=0.9, zorder=3)
    for s_, m in SHAPE.items():
        t = tr[famtr[s_]]; a.scatter(t.u1, t.u2, s=70 if zoom else 26, marker=m, c=[col[v] for v in t.active], edgecolors='black', linewidths=LW if zoom else 0.5, zorder=5)
        h = ho[famho[s_]]; a.scatter(h.u1, h.u2, s=50 if zoom else 20, marker=m, c=[col[v] for v in h.active], edgecolors='black', linewidths=0.6, alpha=0.65, zorder=4)
def panelExt(a, zoom=False, cbar=False):
    SH_ = {g: m for g, m in SHAPE.items() if (not zoom or g in (0, 1, 21))}   # in the zoom only clusters 0 and 1 keep colour; everything else is grey
    GR = '#c9c9c9'
    zo = (lambda m: {'o': 0, 's': 10, '^': 20}[m]) if (BYCLU and zoom) else (lambda m: 0)   # circles (cluster 0) under squares (21) under triangles (1) in the zoom
    fz = (lambda m: {'o': 1.0, '^': 1.57, 's': 0.785}[m]) if (BYCLU and zoom) else (lambda m: 1.0)   # equal visual area for circle / triangle / square at the same nominal s
    a.scatter(Etr[~act, 0], Etr[~act, 1], s=5 if not zoom else (8 if BYCLU else 14), c='#c9c9c9', alpha=0.85, zorder=1, linewidths=0); a.scatter(Etr[act, 0], Etr[act, 1], s=10 if not zoom else (8 if BYCLU else 14), c=(GR if zoom else C_TRA), alpha=0.9, zorder=(1 if zoom else 8), linewidths=0)
    if SCHEME == 'butina':
        trclu = tr.compound_id.map(mb).values
        for g_, m_ in SH_.items():
            ti_ = tr[(tr.active == 0) & (trclu == g_)]; a.scatter(ti_.u1, ti_.u2, marker=m_, s=(13 if not zoom else (48 if BYCLU else 32)) * fz(m_), c=C_TRI, alpha=0.95, edgecolors='black', linewidths=LW, zorder=1.2 + zo(m_))   # train inactives in the cluster: grey, cluster shape, outlined, bottom layer
            t_ = tr[(tr.active == 1) & (trclu == g_)]; a.scatter(t_.u1, t_.u2, marker=m_, s=(13 if not zoom else (48 if BYCLU else 32)) * fz(m_), c=C_TRA, alpha=0.95, edgecolors='black', linewidths=LW, zorder=9 + zo(m_))
    if SCHEME == 'butina':
        ecl = ext.compound_id.map(mb).values
        for g_, m_ in SH_.items():
            mem = ext[(ecl == g_) & ~ext.is_fp.values]; hi_ = mem[(mem.true_label == 0) & (mem.n05 <= 5)]; mid_ = mem[(mem.true_label == 0) & (mem.n05 > 5)]; act_ = mem[mem.true_label == 1]
            kw = dict(marker=m_, linewidths=LW, s=(20 if not zoom else 48) * fz(m_))
            a.scatter(pd.concat([mid_.u1, hi_.u1]), pd.concat([mid_.u2, hi_.u2]), c=C_EXI, edgecolors='black', alpha=0.95, zorder=5 + zo(m_), **kw); a.scatter(act_.u1, act_.u2, c=C_EXA, edgecolors='black', zorder=6 + zo(m_), **kw)
    bg = ext[~ext.is_fp]; a.scatter(bg.u1[bg.true_label == 0], bg.u2[bg.true_label == 0], s=8 if not zoom else (8 if BYCLU else 14), c=(GR if zoom else C_EXI), zorder=1.5, linewidths=0); a.scatter(bg.u1[bg.true_label == 1], bg.u2[bg.true_label == 1], s=20 if not zoom else (8 if BYCLU else 14), c=(GR if zoom else C_EXA), zorder=(1.6 if zoom else 3), linewidths=0)
    for s_, m in SH_.items():
        f = ext[ext.is_fp & (ext.series == s_)]; sc = a.scatter(f.u1, f.u2, s=(20 if not zoom else 48) * fz(m), marker=m, c='#ED9B40', edgecolors='black', linewidths=LW, zorder=(50 if (BYCLU and zoom) else 10))
    return sc
TITLE_ = f"NEK3 binding {AX.replace('-', '')} visualization of consistent false positives"; NL_ = 1
HASC = False   # panel C (cluster-0 FP zoom) removed everywhere (Amanda prefers the joint t-SNE two-panel layout)
fig = plt.figure(figsize=(19 if HASC else (11.6 if BYCLU else 14), 6.1 if BYCLU else 6.8)); gs = GridSpec(1, 3 if HASC else 2, figure=fig, width_ratios=([1, 1, 1] if HASC else [1, 1]), wspace=(0.2 if HASC else 0.12), left=0.05, right=0.985, bottom=0.1, top=(0.9 if BYCLU else 0.985 - 0.0275 * NL_ - 0.075))
aA, aB = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]); aC = fig.add_subplot(gs[0, 2]) if HASC else None
def panelClu(a):
    from matplotlib import cm
    sizes_ = pd.Series(mb.values).value_counts(); tab = plt.get_cmap('tab20')
    cid_all = np.r_[tr.compound_id.map(mb).values, ext.compound_id.map(mb).values].astype(float); Eall = np.vstack([Etr, Eex]); isfp_all = np.r_[np.zeros(len(tr), bool), ext.is_fp.values]
    FIXC = {0: '#c3a6e8', 1: '#abdda4', 21: '#abd9e9'}   # light, clearly different hues for the three FP clusters so the black FP outlines stay visible
    big_ = np.array(sorted([int(k) for k, v in sizes_.items() if v >= 3 and int(k) not in FIXC])); perm_ = np.random.RandomState(3809).permutation(len(big_)); rank_ = dict(zip(big_, perm_)); jet = plt.get_cmap('Spectral')
    def colr(c):
        if np.isnan(c): return '#d0d0d0'
        if int(c) in FIXC: return FIXC[int(c)]
        return '#d0d0d0' if int(c) not in rank_ else tuple(0.8 * x for x in jet(rank_[int(c)] / max(len(big_) - 1, 1))[:3]) + (1.0,)
    cols = [colr(c) for c in cid_all]
    nf = ~isfp_all; a.scatter(Eall[nf, 0], Eall[nf, 1], s=9, c=[cols[i] for i in np.where(nf)[0]], linewidths=0, alpha=0.9, zorder=2)
    a.scatter(Eall[isfp_all, 0], Eall[isfp_all, 1], s=30, c=[cols[i] for i in np.where(isfp_all)[0]], edgecolors='black', linewidths=(0.6 if BYCLU else 0.9), zorder=10)
    return None
sc = None
if BYCLU: panelClu(aA)
else: sc = panelExt(aA)
panelExt(aB, True)
if HASC: panelExt(aC, True)
f0_ = ext[ext.is_fp & (ext.compound_id.map(mb) == 0).values][['u1', 'u2']].values; mg0 = 0.5 * max(np.ptp(f0_[:, 0]), np.ptp(f0_[:, 1]), 0.02 * np.ptp(allx[~np.isnan(allx)])); cx = (f0_[:, 0].min() - mg0, f0_[:, 0].max() + mg0); cy = (f0_[:, 1].min() - mg0, f0_[:, 1].max() + mg0)
if HASC: aC.set_xlim(*cx); aC.set_ylim(*cy)
aA.set_xlim(*XL); aA.set_ylim(*YL); aB.set_xlim(*zx); aB.set_ylim(*zy)
if BYCLU:
    TT = ((aA, 'A: All NEK3 binding compounds coloured by Butina cluster (Tanimoto distance cutoff 0.6)'), (aB, 'B: Zoom from A showing consistent false positive series'))
else:
    TT = ((aA, f'A  external compounds in the {AX} embedding\ndashed box = region shown in B'), (aB, 'B  zoom around the series\nsame region as the dashed box in A'))
for a_, t_ in TT + (((aC, 'C  zoom on the cluster-0 false positives\nsame region as the dotted box in B'),) if HASC else ()):
    a_.set_title(t_, fontsize=(7.2 if BYCLU else 9)); (a_.set_box_aspect(1) if BYCLU else None); a_.set_xlabel(f'{AX}-2', fontsize=8); a_.set_ylabel(f'{AX}-1', fontsize=8); a_.tick_params(labelsize=7)
from matplotlib.patches import Rectangle
aA.add_patch(Rectangle((zx[0], zy[0]), zx[1] - zx[0], zy[1] - zy[0], fill=False, ec='#444444', lw=0.8, ls='--'))
if HASC: aB.add_patch(Rectangle((cx[0], cy[0]), cx[1] - cx[0], cy[1] - cy[0], fill=False, ec='#444444', lw=0.8, ls=':'))
ecl_ = ext.compound_id.map(mb).values; trcl_ = tr.compound_id.map(mb).values
def cnt(g_):
    mem = ext[(ecl_ == g_) & ~ext.is_fp.values]
    return dict(fp=int(ext[ext.is_fp & (ext.series == g_)].shape[0]), lo=int(((mem.true_label == 0) & (mem.n05 <= 5)).sum()), mid=int(((mem.true_label == 0) & (mem.n05 > 5)).sum()), act=int((mem.true_label == 1).sum()), tra=int(((tr.active == 1) & (trcl_ == g_)).sum()))
CN = {g_: cnt(g_) for g_ in SHAPE}; pd.DataFrame(CN).T.rename(columns={'fp': 'external consistent FPs', 'lo': 'external inactive, not a consistent FP, called active by <=5/12 (majority inactive)', 'mid': 'external inactive, not a consistent FP, called active by 6-9/12 (below the >=10/12 FP rule)', 'act': 'external actives', 'tra': 'ORIG train actives'}).to_csv(f"{OUTD}/fig7_proto_NEK3_binding{SUF}_cluster_composition.csv"); print(pd.DataFrame(CN).T)
TRI = {g_: int(((tr.compound_id.map(mb).values == g_) & (tr.active.values == 0)).sum()) for g_ in SHAPE}; print('train inactives per cluster', TRI, 'train actives', {g_: CN[g_]['tra'] for g_ in SHAPE})
hs = [Line2D([], [], marker=SHAPE[s_], ls='', mfc='white', mec='black', mew=LW, ms=7, label=f"Butina cluster {int(s_)} (train: {CN[s_]['tra']} active, {TRI[s_]} inactive)") for s_ in SHAPE]
hc = [Line2D([], [], marker='o', ls='', mfc='#ED9B40', mec='none', ms=8, label='consistent FP'), Line2D([], [], marker='o', ls='', mfc=C_TRA, mec='none', ms=7, label='ORIG train active'), Line2D([], [], marker='o', ls='', mfc='#c9c9c9', mec='none', ms=7, label='ORIG train inactive'),
      Line2D([], [], marker='o', ls='', mfc=C_EXA, mec='none', ms=7, label='external active'), Line2D([], [], marker='o', ls='', mfc=C_EXI, mec='none', ms=7, label='external inactive')]
if BYCLU:
    hcg = hc + [Line2D([], [], marker='o', ls='', mfc='#c9c9c9', mec='none', ms=7, label='all non-cluster mols')] + [Line2D([], [], marker=SHAPE[g_], ls='', mfc='white', mec='black', mew=LW, ms=6, label=f"cluster {int(g_)} (train: {CN[g_]['tra']} act, {TRI[g_]} inact)") for g_ in SHAPE]
    hcg[2] = Line2D([], [], marker='o', ls='', mfc=C_TRI, mec='none', ms=7, label='ORIG train inactive')   # flat light-green handle for the train inactives
    BOX = dict(frameon=True, framealpha=1, facecolor='white', edgecolor='#888888', fancybox=False, borderpad=0.5)
    lg1 = aB.legend(handles=hcg, loc='upper left', bbox_to_anchor=(0.0, 1.0), fontsize=6.5, alignment='left', **BOX); lg1.set_zorder(100)
    lgA = aA.legend(handles=[Line2D([], [], marker='o', ls='', mfc='none', mec='black', mew=0.6, ms=6, label='consistent FP'), Line2D([], [], marker='o', ls='', mfc='#d0d0d0', mec='none', ms=7, label='clusters with < 3 members')], loc='upper left', bbox_to_anchor=(0.0, 1.0), fontsize=6.5, alignment='left', **BOX); lgA.set_zorder(100)
else:
    lg1 = aA.legend(handles=hc, loc='lower left', bbox_to_anchor=(0.0, 0.115), fontsize=6.5, title='colour = class', title_fontsize=7, alignment='left', frameon=False); lg1.set_zorder(100)
    aA.add_artist(lg1); lg2 = aA.legend(handles=hs, loc='lower left', fontsize=6.5, title='black outline = Butina 0.6 cluster (shape)', title_fontsize=7, alignment='left', frameon=False); lg2.set_zorder(100)
if not BYCLU: lgB = aB.legend(handles=[Line2D([], [], marker='o', ls='', mfc='#c9c9c9', mec='none', ms=6, label='all non-cluster molecules')], loc='lower left', fontsize=7, frameon=False, alignment='left'); lgB.set_zorder(100)
# ---- table E: per-series counts (series as columns)
rows = {}
for s_ in SHAPE:
    fe = ext[famex[s_]]; rows[short(s_)] = [int(tr[famtr[s_]].active.sum()), int((tr[famtr[s_]].active == 0).sum()), int((fe.true_label == 1).sum()), int(((fe.true_label == 0) & ~fe.is_fp).sum()), int(fe.is_fp.sum())]
labels = ['train actives', 'train inactives', 'external actives', 'ext. inactives, called inactive', 'ext. consistent FPs']
T = pd.DataFrame(rows, index=labels); T.loc['external total'] = T.loc[['external actives', 'ext. inactives, called inactive', 'ext. consistent FPs']].sum(); T['all series'] = T.sum(axis=1); T.to_csv(f"{OUTD}/fig7_proto_NEK3_binding{SUF}_series_counts.csv")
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
    g_ = Fp[Fp.series == s_]; cols_F.append(f"FPs\n{short(s_)}"); cells_F.append(fcell(g_.fp_dist.values, g_.emb_dist.values, list(g_.nn_train_active_id)))
cols_F.append('all FPs'); cells_F.append(fcell(Fp.fp_dist.values, Fp.emb_dist.values, list(Fp.nn_train_active_id)))
for nm_, m_ in (('other ext.\ninactives', grp['other external inactives']), ('external\nactives', grp['external actives'])): cols_F.append(nm_); cells_F.append(fcell(dF_act[m_], dE_act[m_]))
rowsF_lab = ['n compounds', 'median fp. distance', 'min fp. distance', 'max fp. distance', 'median UMAP distance']
CF = pd.DataFrame(np.array(cells_F).T, index=rowsF_lab, columns=cols_F); CF.to_csv(f"{OUTD}/fig7_proto_NEK3_binding{SUF}_nearest_active_distance_summary.csv")
TITLE = TITLE_
fig.suptitle(TITLE, fontsize=10, y=(0.955 if BYCLU else 0.995))
fig.savefig(f"{OUTD}/fig_7_proto_NEK3_binding"+SUF+".png", dpi=200, bbox_inches='tight')
f3, a3 = plt.subplots(figsize=(6, 3.2)); draw_table(a3, T.values.astype(str), list(T.index), list(T.columns), 'E', 8, 0.85); f3.savefig(f"{OUTD}/fig_7_proto_NEK3_binding{SUF}_tableE.png", dpi=170, bbox_inches='tight'); plt.close(f3)
f4, a4 = plt.subplots(figsize=(8, 3)); draw_table(a4, CF.values, rowsF_lab, cols_F, 'F', 7, 0.75); f4.savefig(f"{OUTD}/fig_7_proto_NEK3_binding{SUF}_tableF.png", dpi=170, bbox_inches='tight'); plt.close(f4)
Fp[['compound_id', 'series', 'NEK3_pIC50', 'fp_dist', 'emb_dist', 'nn_train_active_id']].to_csv(f"{OUTD}/fig7_proto_NEK3_binding{SUF}_FP_nearest_active_distances.csv", index=False)
ext.assign(embed_dist_nearest_train_active=dE_act, fingerprint_dist_nearest_train_active=dF_act, share_active_5NN_embedded=share5, pIC50_value=vals.values, censored=cens, set='external').to_csv(f"{OUTD}/fig7_proto_NEK3_binding{SUF}_external_coordinates.csv", index=False)
pd.concat([tr.assign(set='train'), ho.assign(set='holdout')]).to_csv(f"{OUTD}/fig7_proto_NEK3_binding{SUF}_train_holdout_coordinates.csv", index=False)
print('done')
