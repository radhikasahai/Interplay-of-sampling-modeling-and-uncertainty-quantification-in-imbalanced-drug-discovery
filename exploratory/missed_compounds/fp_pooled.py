"""Pooled external consistent-FP analysis across datasets: overlap, series, nearest ORIG neighbours, presence in ORIG vs external."""
from pathlib import Path as _Path
REPO = str(_Path(__file__).resolve().parents[2])   # repo root
MC = str(_Path(__file__).resolve().parents[0])     # exploratory/missed_compounds
for _d in ('tables', 'clustermaps_mfp', 'clustermaps_p', 'clustermaps_thr', 'grids', 'umap_fp/consistent_fn', 'umap_fp/fp_scaffold_analysis', 'moe_vs_mfp', 'cluster_first', 'grids_mfp', 'clustermaps_nek5_ext_marked18', 'heatmaps'):
    _Path(MC, _d).mkdir(parents=True, exist_ok=True)
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import Counter
from rdkit import Chem, DataStructs
from rdkit.Chem import Draw, rdFingerprintGenerator, rdFMCS
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.ML.Cluster import Butina
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from common_p import *

gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048); fp = lambda s: gen.GetFingerprint(Chem.MolFromSmiles(s))   # Morgan r2 2048 bits, Tanimoto
RAW = f"{REPO}/datasets"; NEKS = ['NEK2_binding', 'NEK2_inhibition', 'NEK3_binding', 'NEK5_binding', 'NEK9_binding', 'NEK9_inhibition']
A = pd.read_csv(f"{OUT}/tables/consistent_FP_combined.csv"); E = A[A.set == 'external'].copy()
C, Pw, MODELS = load(); MFP = [m for m in MODELS if '-MFP-' in m]
raw = pd.read_csv(f"{RAW}/0_external/20260306_round1_final_pIC50s_for_ML.csv").set_index('compound_id')
opts = rdMolDraw2D.MolDrawOptions(); opts.legendFontSize = 15
# ---------- (1) overlap and pooled clustering
U = E.groupby('compound').agg(datasets=('dataset', lambda s: ','.join(sorted(s))), n_datasets=('dataset', 'nunique'), smiles=('smiles', 'first'), original_id=('original_id', 'first'), max_calls=('calls_05', 'max')).reset_index()
print(f"external FP rows {len(E)}, unique compounds {len(U)}, in >=2 datasets: {(U.n_datasets >= 2).sum()}"); print(U.datasets.value_counts().to_string())
sets = {d: set(E[E.dataset == d].compound) for d in NEKS}; ov = pd.DataFrame([[len(sets[a] & sets[b]) for b in NEKS] for a in NEKS], index=NEKS, columns=NEKS); ov.to_csv(f"{OUT}/tables/pooled_external_FP_overlap_matrix.csv"); print(ov.to_string())
fig, ax = plt.subplots(1, 2, figsize=(11, 4)); ax[0].imshow(ov.values, cmap='Blues')
for i in range(6):
    for j in range(6): ax[0].text(j, i, ov.values[i, j], ha='center', va='center', fontsize=8)
ax[0].set_xticks(range(6), [n.replace('_', '\n') for n in NEKS], fontsize=7); ax[0].set_yticks(range(6), [n.replace('_', ' ') for n in NEKS], fontsize=7); ax[0].set_title('consistent external FPs shared between datasets (diagonal = set size)', fontsize=8)
vc = U.datasets.value_counts(); ax[1].barh(range(len(vc)), vc.values, color='#7b3294'); ax[1].set_yticks(range(len(vc)), [v.replace('_binding', 'b').replace('_inhibition', 'i') for v in vc.index], fontsize=7); ax[1].invert_yaxis(); ax[1].set_title('unique FP compounds by dataset combination', fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/tables/pooled_external_FP_overlap.png", dpi=130)
ufp = [fp(s) for s in U.smiles]; Sim = np.array([DataStructs.BulkTanimotoSimilarity(f, ufp) for f in ufp])
def butina(S, cut):
    n = len(S); d = [1 - S[i, j] for i in range(1, n) for j in range(i)]; lab = np.zeros(n, int)
    for k, c in enumerate(Butina.ClusterData(d, n, cut, isDistData=True)): lab[list(c)] = k
    return lab
U['butina_0.4'] = butina(Sim, 0.4); U['butina_0.6'] = butina(Sim, 0.6); U['series'] = fcluster(linkage(squareform(1 - Sim, checks=False), 'average'), 0.6, 'distance')
print('pooled unique FPs: Butina 0.4 clusters', U['butina_0.4'].nunique(), sorted(U['butina_0.4'].value_counts().tolist(), reverse=True), '| Butina 0.6', U['butina_0.6'].nunique(), sorted(U['butina_0.6'].value_counts().tolist(), reverse=True), '| avg-linkage cut 0.6', U.series.nunique(), sorted(U.series.value_counts().tolist(), reverse=True))
# ---------- reference sets
tr, ds_clu = [], {}
for n in NEKS:
    o = pd.read_csv(f"{RAW}/ORIG/{n}_MFP_ORIG.csv", usecols=['compound_id', 'base_rdkit_smiles', 'subset', 'active']); o['dataset'] = n; tr.append(o)
O = pd.concat(tr); Otr = O[O.subset == 'train'].reset_index(drop=True); ofp = [fp(s) for s in Otr.base_rdkit_smiles]      # train rows per dataset (compounds repeat across datasets)
ex = C.loc[('NEK5_binding', 'external')].reset_index()[['compound_id', 'base_rdkit_smiles']]; efp = [fp(s) for s in ex.base_rdkit_smiles]
# ---------- (2) nearest ORIG neighbours
nn_own = E.groupby('nn_orig_train_id').agg(n_FP=('compound', 'size'), datasets=('dataset', lambda s: ','.join(sorted(set(s)))), label=('nn_orig_train_label', 'first')).sort_values('n_FP', ascending=False)
pooled_nn = []
for _, r in U.iterrows():
    s = np.array(DataStructs.BulkTanimotoSimilarity(fp(r.smiles), ofp)); o_ = np.lexsort((Otr.compound_id.values, -s)); j = o_[0]
    pooled_nn.append((Otr.compound_id[j], s[j]))
U[['pooled_nn_orig_id', 'pooled_nn_tanimoto']] = pd.DataFrame(pooled_nn, index=U.index)
print(f"\nown-dataset NN-orig: {len(E)} FP rows -> {len(nn_own)} distinct NN compounds; {int((nn_own.n_FP >= 2).sum())} NNs shared by >=2 FPs (covering {int(nn_own[nn_own.n_FP >= 2].n_FP.sum())} rows); NN active for {int(E.nn_orig_train_label.sum())} of {len(E)}; top: {nn_own.head(5).n_FP.to_dict()}")
pn = U.pooled_nn_orig_id.value_counts(); print(f"pooled-train NN-orig: {len(U)} unique FPs -> {len(pn)} distinct NN compounds; shared by >=2 FPs: {(pn >= 2).sum()} (covering {pn[pn >= 2].sum()}); top {pn.head(5).to_dict()}")
# Butina (0.4) series of the training sets that the NN actives belong to (own dataset)
clu_rows = []
for n in sorted(set(E.dataset)):
    d = Otr[Otr.dataset == n].reset_index(drop=True); f = [fp(s) for s in d.base_rdkit_smiles]; S = np.array([DataStructs.BulkTanimotoSimilarity(x, f) for x in f]); d['cl'] = butina(S, 0.4)
    nns = E[E.dataset == n].nn_orig_train_id.unique(); sub = d[d.compound_id.isin(nns)]; csz = d.groupby('cl').agg(size=('active', 'size'), actives=('active', 'sum'))
    for cl, g in sub.groupby('cl'): clu_rows.append(dict(dataset=n, train_butina_0_4_cluster=cl, nn_compounds=','.join(g.compound_id), n_FPs_mapping=int(E[(E.dataset == n) & E.nn_orig_train_id.isin(g.compound_id)].shape[0]), cluster_size=int(csz.loc[cl, 'size']), cluster_actives=int(csz.loc[cl, 'actives'])))
CL = pd.DataFrame(clu_rows); CL.to_csv(f"{OUT}/tables/pooled_external_FP_nn_train_clusters.csv", index=False); print('\ntrain Butina 0.4 clusters containing the NN-orig compounds:'); print(CL.to_string(index=False))
# ---------- (3) presence in ORIG vs external, per series
Ofam_any = np.zeros(len(Otr), bool); fam_rows = []
ext_calls = {n: C.loc[(n, 'external')][MFP].sum(axis=1) for n in NEKS}; ext_lab = {n: C.loc[(n, 'external')].true_label for n in NEKS}
ser_ext_fam = np.zeros(len(ex), bool)
for k, g in U.groupby('series'):
    idx = g.index.values; mf = [ufp[i] for i in idx]
    sim_o = np.array([DataStructs.BulkTanimotoSimilarity(f, ofp) for f in mf]).max(0) ; sim_e = np.array([DataStructs.BulkTanimotoSimilarity(f, efp) for f in mf]).max(0)
    fo, fe = sim_o >= 0.6, sim_e >= 0.6; Ofam_any |= fo; ser_ext_fam |= fe
    dsets = sorted({d for x in g.datasets for d in x.split(',')})
    for d in dsets:
        td = Otr[(Otr.dataset == d) & fo]; ext_ids = ex.compound_id[fe]; lab = ext_lab[d].loc[ext_ids]; calls = ext_calls[d].loc[ext_ids]
        fam_rows.append(dict(series=k, n_unique_FP=len(g), series_datasets=','.join(dsets), dataset=d, n_FP_in_this_dataset=int(sum(d in x.split(',') for x in g.datasets)), orig_train_in_family=len(td), orig_train_actives=int(td.active.sum()), orig_train_inactives=int((td.active == 0).sum()),
                             external_family=int(fe.sum()), external_true_actives=int((lab == 1).sum()), external_true_inactives=int((lab == 0).sum()), external_inactives_called_ge10=int(((lab == 0) & (calls >= 10)).sum()), external_actives_called_ge10=int(((lab == 1) & (calls >= 10)).sum()),
                             median_calls_external_inactives=float(calls[lab == 0].median()) if (lab == 0).any() else np.nan, median_calls_external_actives=float(calls[lab == 1].median()) if (lab == 1).any() else np.nan))
FM = pd.DataFrame(fam_rows); FM.to_csv(f"{OUT}/tables/pooled_external_FP_series_family_vs_orig.csv", index=False); pd.set_option('display.width', 320); pd.set_option('display.max_columns', 40); print('\nseries family counts (family = Tanimoto >= 0.6 to any FP member of the series):'); print(FM.to_string(index=False))
print(f"\nprevalence: ORIG pooled train rows in these series' families {Ofam_any.sum()}/{len(Otr)} = {Ofam_any.mean():.3f}; external compounds in these families {ser_ext_fam.sum()}/{len(ex)} = {ser_ext_fam.mean():.3f}")
# series with zero ORIG train inactives (own dataset)
z = FM[FM.orig_train_inactives == 0]; print('series x dataset with ZERO ORIG train inactives in the family:', len(z), 'of', len(FM)); print(z[['series', 'dataset', 'n_FP_in_this_dataset', 'orig_train_in_family', 'orig_train_actives']].to_string(index=False))
# similarity to ORIG: FPs vs random non-FP external inactives vs all external
ex['max_sim_orig'] = [max(DataStructs.BulkTanimotoSimilarity(f, ofp)) for f in efp]; isfp = ex.compound_id.isin(set(U.compound)); rng = np.random.default_rng(0)
nonfp_inact = ex[~isfp & ~ex.compound_id.isin([c for c in raw.index if (raw.loc[c, [f'{n}_mean_pIC50' for n in ('NEK2', 'NEK3', 'NEK5', 'NEK9')]] >= 6).any()])]
rnd = [rng.choice(nonfp_inact.max_sim_orig.values, len(U), replace=False).mean() for _ in range(2000)]
print(f"max Tanimoto to pooled ORIG train: FPs mean {ex[isfp].max_sim_orig.mean():.2f} (median {ex[isfp].max_sim_orig.median():.2f}); non-FP external compounds that are inactive on all four NEKs mean {nonfp_inact.max_sim_orig.mean():.2f} (random draws of {len(U)}: {np.mean(rnd):.2f} +- {np.std(rnd):.2f}; share of draws >= FP mean {np.mean(np.array(rnd) >= ex[isfp].max_sim_orig.mean()):.3f}); all external {ex.max_sim_orig.mean():.2f}")
fig, ax = plt.subplots(figsize=(6, 3.6)); b = np.linspace(0.2, 1, 25)
for lab, v, c in (('consistent FPs (n=%d)' % isfp.sum(), ex[isfp].max_sim_orig, '#7b3294'), ('non-FP external, inactive on all 4 NEKs (n=%d)' % len(nonfp_inact), nonfp_inact.max_sim_orig, '#999999'), ('all external (n=%d)' % len(ex), ex.max_sim_orig, '#1b9e77')):
    ax.hist(v, bins=b, density=True, histtype='step', lw=1.8, color=c, label=lab)
ax.set_xlabel('max Tanimoto to pooled ORIG train compounds'); ax.set_ylabel('density'); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(f"{OUT}/tables/pooled_external_FP_similarity_to_orig.png", dpi=130)
# MCS per series + save
mcs = {}
for k, g in U.groupby('series'):
    if len(g) >= 3:
        r = rdFMCS.FindMCS([Chem.MolFromSmiles(s) for s in g.smiles], timeout=15, ringMatchesRingOnly=True, completeRingsOnly=True); mcs[k] = f"{r.numAtoms} atoms: {r.smartsString}"
U['mcs_of_series'] = U.series.map(mcs).fillna(''); U.to_csv(f"{OUT}/tables/pooled_external_FP_unique_compounds.csv", index=False)
SS = U.groupby('series').agg(n=('compound', 'size'), datasets=('datasets', lambda s: ';'.join(sorted(set(s)))), butina04=('butina_0.4', lambda s: sorted(set(s))), butina06=('butina_0.6', lambda s: sorted(set(s))), median_pooled_nn_tanimoto=('pooled_nn_tanimoto', 'median'), n_distinct_pooled_nn=('pooled_nn_orig_id', 'nunique'), mcs=('mcs_of_series', 'first'))
SS.to_csv(f"{OUT}/tables/pooled_external_FP_series.csv"); print(); print(SS.drop(columns='mcs').to_string())
for k, g in U.groupby('series'):
    items = [(r.smiles, f"{r.compound} | {r.original_id}\n{r.datasets.replace('_binding', 'b').replace('_inhibition', 'i')} | calls {int(r.max_calls)}/12\nNN-orig (pooled) {r.pooled_nn_orig_id} {r.pooled_nn_tanimoto:.2f}") for r in g.itertuples()]
    for pg, s0 in enumerate(range(0, len(items), 20)):
        sub = items[s0:s0 + 20]; Draw.MolsToGridImage([Chem.MolFromSmiles(s) for s, _ in sub], molsPerRow=5, subImgSize=(330, 270), legends=[l for _, l in sub], drawOptions=opts).save(f"{OUT}/grids_mfp/pooled_external_FP_series{k}_p{pg+1}.png")
