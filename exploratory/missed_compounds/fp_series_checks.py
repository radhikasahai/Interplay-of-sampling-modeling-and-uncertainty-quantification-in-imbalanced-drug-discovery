"""Are S2 (pyrazolopyridazine) and S4 (morpholinoanilino-pyrimidine) distinct? Numbers for NEK3 binding (series were defined from the consistent FPs by average linkage on 1 - Tanimoto, cut 0.6)."""
from pathlib import Path as _Path
REPO = str(_Path(__file__).resolve().parents[2])   # repo root
MC = str(_Path(__file__).resolve().parents[0])     # exploratory/missed_compounds
for _d in ('tables', 'clustermaps_mfp', 'clustermaps_p', 'clustermaps_thr', 'grids', 'umap_fp/consistent_fn', 'umap_fp/fp_scaffold_analysis', 'moe_vs_mfp', 'cluster_first', 'grids_mfp', 'clustermaps_nek5_ext_marked18', 'heatmaps'):
    _Path(MC, _d).mkdir(parents=True, exist_ok=True)
import numpy as np, pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.ML.Cluster import Butina
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from scipy.spatial import cKDTree
from common_p import *

gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048); fp = lambda s: gen.GetFingerprint(Chem.MolFromSmiles(s)); RAW = f"{REPO}/datasets"; NEK = 'NEK3_binding'
o = pd.read_csv(f"{RAW}/ORIG/{NEK}_MFP_ORIG.csv", usecols=['compound_id', 'base_rdkit_smiles', 'subset', 'active']); tr = o[o.subset == 'train'].reset_index(drop=True); ho = o[o.subset == 'test'].reset_index(drop=True)
emb = pd.read_csv(f"{OUT}/umap_fp/fig7_proto_NEK3_binding_external_coordinates.csv"); trc = pd.read_csv(f"{OUT}/umap_fp/fig7_proto_NEK3_binding_train_holdout_coordinates.csv")
U = pd.read_csv(f"{OUT}/tables/pooled_external_FP_unique_compounds.csv").set_index('compound'); FP = pd.read_csv(f"{OUT}/tables/consistent_FP_external_{NEK}.csv")
emb['series'] = emb.compound_id.map(U.series); fe = emb[emb.is_fp].reset_index(drop=True); ffp = [fp(s) for s in fe.base_rdkit_smiles]
def stats(v, name):
    v = np.asarray(v); print(f"{name}: n={len(v)} median {np.median(v):.2f}, min {v.min():.2f}, max {v.max():.2f}") if len(v) else None
    return dict(comparison=name, n_pairs=len(v), median=np.median(v) if len(v) else np.nan, min=v.min() if len(v) else np.nan, max=v.max() if len(v) else np.nan)
rows = []
S = np.array([DataStructs.BulkTanimotoSimilarity(f, ffp) for f in ffp]); i4 = np.where(fe.series == 4)[0]; i2 = np.where(fe.series == 2)[0]
iu = lambda idx: S[np.ix_(idx, idx)][np.triu_indices(len(idx), 1)]
rows += [stats(iu(i4), 'FPs: within S4'), stats(iu(i2), 'FPs: within S2'), stats(S[np.ix_(i4, i2)].ravel(), 'FPs: S4 vs S2')]
# full families (train + holdout + external, Tanimoto >= 0.6 to a series FP)
allsm = pd.concat([tr.assign(set='train'), ho.assign(set='holdout'), emb.rename(columns={'true_label': 'active'})[['compound_id', 'base_rdkit_smiles', 'active']].assign(set='external')]).reset_index(drop=True); afp = [fp(s) for s in allsm.base_rdkit_smiles]
fam = {}
for s_, idx in ((4, i4), (2, i2)):
    m = np.array([DataStructs.BulkTanimotoSimilarity(ffp[i], afp) for i in idx]).max(0) >= 0.6; fam[s_] = np.where(m)[0]
print('family sizes (train+holdout+external):', {k: len(v) for k, v in fam.items()}, 'overlap of the two families:', len(set(fam[4]) & set(fam[2])))
def fsim(a, b):
    M = np.array([DataStructs.BulkTanimotoSimilarity(afp[i], [afp[j] for j in b]) for i in a]); return M
for nm, (a, b) in (('family: within S4', (fam[4], fam[4])), ('family: within S2', (fam[2], fam[2])), ('family: S4 vs S2', (fam[4], fam[2]))):
    M = fsim(a, b); v = M[np.triu_indices(len(a), 1)] if nm.startswith('family: within') else M.ravel(); rows.append(stats(v, nm))
# Butina (label-free) on the pooled set train + holdout + external at 0.4 and 0.6
fps_pool = afp; n = len(fps_pool); d = []
for i in range(1, n): d.extend(1 - np.array(DataStructs.BulkTanimotoSimilarity(fps_pool[i], fps_pool[:i])))
mem = pd.DataFrame({'compound_id': allsm.compound_id, 'set': allsm.set})
for cut in (0.4, 0.6):
    lab = np.zeros(n, int)
    for k, c in enumerate(Butina.ClusterData(d, n, cut, isDistData=True)): lab[list(c)] = k
    mem[f'butina_{cut}'] = lab
mem.to_csv(f"{OUT}/umap_fp/NEK3_binding_pooled_butina_membership.csv", index=False)
fm = fe[['compound_id', 'series']].merge(mem[mem.set == 'external'], on='compound_id')
for cut in (0.4, 0.6):
    ct = pd.crosstab(fm.series, fm[f'butina_{cut}']); sizes = mem.groupby(f'butina_{cut}').agg(size=('set', 'size'), train=('set', lambda s: (s == 'train').sum()), holdout=('set', lambda s: (s == 'holdout').sum()), external=('set', lambda s: (s == 'external').sum()))
    print(f"\npooled Butina {cut}: FPs by series (rows) x Butina cluster id (cols)"); print(ct.to_string()); print(sizes.loc[ct.columns].to_string()); ct.to_csv(f"{OUT}/umap_fp/NEK3_series_vs_pooled_butina_{cut}.csv")
    c4, c2 = set(fm[fm.series == 4][f'butina_{cut}']), set(fm[fm.series == 2][f'butina_{cut}']); print(f"S4 in clusters {sorted(c4)}, S2 in clusters {sorted(c2)}; shared: {sorted(c4 & c2)}")
# dendrogram merge height (average linkage on 1-Tanimoto among the 23 NEK3 FPs) and UMAP separation
Z = linkage(squareform(1 - S, checks=False), 'average'); merged = None
for cut in np.arange(0.4, 1.0, 0.005):
    lab = fcluster(Z, cut, 'distance'); a, b = set(lab[i4]), set(lab[i2])
    if len(a) == 1 and len(b) == 1 and a == b: merged = cut; break
print(f"\nS4 and S2 FPs first fall in one average-linkage cluster at distance {merged:.3f} (mean Tanimoto between merged groups about {1 - merged:.2f}); the series were cut at 0.6")
c4_, c2_ = fe.loc[i4, ['u1', 'u2']].values.mean(0), fe.loc[i2, ['u1', 'u2']].values.mean(0); print(f"UMAP centroid distance S4-S2 FPs: {np.linalg.norm(c4_ - c2_):.2f}; mean within-series spread (distance to own centroid): S4 {np.linalg.norm(fe.loc[i4, ['u1','u2']].values - c4_, axis=1).mean():.2f}, S2 {np.linalg.norm(fe.loc[i2, ['u1','u2']].values - c2_, axis=1).mean():.2f}")
# nearest-neighbour crossing: among all train+holdout+external compounds, are the 5 nearest neighbours of S2 / S4 FPs in the other series' family? (fingerprint space and embedding)
pos = pd.concat([trc[['compound_id', 'u1', 'u2']], emb[['compound_id', 'u1', 'u2']]]).reset_index(drop=True); pos_ids = list(pos.compound_id)
fam_ids = {s_: set(allsm.compound_id.iloc[fam[s_]]) for s_ in fam}
kd = cKDTree(pos[['u1', 'u2']].values)
res = []
for s_, idx, other in ((2, i2, 4), (4, i4, 2)):
    cross_e, same_e, cross_f, same_f = [], [], [], []
    for i in idx:
        cid = fe.compound_id[i]; _, nn = kd.query(fe.loc[i, ['u1', 'u2']].values, k=6); ids_ = [pos_ids[j] for j in nn if pos_ids[j] != cid][:5]
        cross_e.append(np.mean([x in fam_ids[other] for x in ids_])); same_e.append(np.mean([x in fam_ids[s_] for x in ids_]))
        sims = np.array(DataStructs.BulkTanimotoSimilarity(ffp[i], afp)); order = np.argsort(-sims); ids_f = [allsm.compound_id.iloc[j] for j in order if allsm.compound_id.iloc[j] != cid][:5]
        cross_f.append(np.mean([x in fam_ids[other] for x in ids_f])); same_f.append(np.mean([x in fam_ids[s_] for x in ids_f]))
    res.append(dict(series=s_, other=other, embedding_5NN_share_in_other_series_family=np.mean(cross_e), embedding_5NN_share_in_own_family=np.mean(same_e), fingerprint_5NN_share_in_other_series_family=np.mean(cross_f), fingerprint_5NN_share_in_own_family=np.mean(same_f)))
R = pd.DataFrame(res); print('\n5-nearest-neighbour membership (FPs of the series; neighbours among all train+holdout+external compounds):'); print(R.round(2).to_string(index=False)); R.to_csv(f"{OUT}/umap_fp/NEK3_S2_S4_neighbour_crossing.csv", index=False)
pd.DataFrame(rows).to_csv(f"{OUT}/umap_fp/NEK3_S2_S4_similarity_stats.csv", index=False)
