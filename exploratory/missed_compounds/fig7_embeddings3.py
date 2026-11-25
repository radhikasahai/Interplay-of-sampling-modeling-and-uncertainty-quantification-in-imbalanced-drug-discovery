"""Genuine openTSNE: fit on ORIG train only (Jaccard on 2048-bit Morgan r2, perplexity 30, PCA init, random_state 42), transform the external compounds into it. Then separation metrics as before."""
from pathlib import Path as _Path
REPO = str(_Path(__file__).resolve().parents[2])   # repo root
MC = str(_Path(__file__).resolve().parents[0])     # exploratory/missed_compounds
for _d in ('tables', 'clustermaps_mfp', 'clustermaps_p', 'clustermaps_thr', 'grids', 'umap_fp/consistent_fn', 'umap_fp/fp_scaffold_analysis', 'moe_vs_mfp', 'cluster_first', 'grids_mfp', 'clustermaps_nek5_ext_marked18', 'heatmaps'):
    _Path(MC, _d).mkdir(parents=True, exist_ok=True)
import numpy as np, pandas as pd
from openTSNE import TSNE
from sklearn.metrics import silhouette_score
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from common_p import *
NEK = 'NEK3_binding'; RAW = f"{REPO}/datasets"; OUTD = f"{OUT}/umap_fp"
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048); bits = lambda sm: np.array([gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in sm], dtype=np.uint8)
o = pd.read_csv(f"{RAW}/ORIG/{NEK}_MFP_ORIG.csv", usecols=['compound_id', 'base_rdkit_smiles', 'subset', 'active']); tr = o[o.subset == 'train'].reset_index(drop=True)
C, Pw, MODELS = load(); ex = C.loc[(NEK, 'external')].reset_index()[['compound_id', 'base_rdkit_smiles', 'true_label']]
Xtr, Xex = bits(tr.base_rdkit_smiles), bits(ex.base_rdkit_smiles); ids = np.r_[tr.compound_id.values, ex.compound_id.values]; isext = np.r_[np.zeros(len(tr), bool), np.ones(len(ex), bool)]
X = np.vstack([Xtr, Xex]).astype(np.float32); inter = X @ X.T; D = 1 - inter / (X.sum(1)[:, None] + X.sum(1)[None, :] - inter + 1e-9)
mem = pd.read_csv(f"{OUTD}/NEK3_binding_pooled_butina_membership.csv").set_index('compound_id')['butina_0.6']; lab = pd.Series(ids).map(mem).values
FPid = set(pd.read_csv(f"{OUT}/tables/consistent_FP_external_{NEK}.csv").compound); isfp = np.array([i in FPid for i in ids]); GROUPS = [0, 1, 21]; inG = np.isin(lab, GROUPS)
def metrics(E):
    out = {}; Dm = np.sqrt(((E[:, None, :] - E[None, :, :]) ** 2).sum(-1)); sub = np.where(inG)[0]
    out['silhouette_3_butina_clusters'] = silhouette_score(Dm[np.ix_(sub, sub)], lab[sub], metric='precomputed')
    wi = [Dm[np.ix_(np.where(lab == g)[0], np.where(lab == g)[0])][np.triu_indices((lab == g).sum(), 1)].mean() for g in GROUPS]; bt = [Dm[np.ix_(np.where(lab == a)[0], np.where(lab == b)[0])].mean() for a, b in ((0, 1), (0, 21), (1, 21))]
    out['between_over_within_mean_pairwise_distance'] = np.mean(bt) / np.mean(wi)
    pur = lambda idx: np.mean([np.mean(lab[np.argsort(np.where(np.arange(len(lab)) == i, np.inf, Dm[i]))[:5]] == lab[i]) for i in idx])
    out['knn5_purity_consistent_FPs'] = pur(np.where(isfp)[0]); out['knn5_purity_all_members_of_the_3_clusters'] = pur(sub)
    c = {g: E[lab == g].mean(0) for g in GROUPS}; wr = np.mean([np.linalg.norm(E[lab == g] - c[g], axis=1).mean() for g in GROUPS]); out['centroid_distance_over_within_radius'] = np.mean([np.linalg.norm(c[a] - c[b]) for a, b in ((0, 1), (0, 21), (1, 21))]) / wr
    return out
tsne = TSNE(perplexity=30, metric='jaccard', initialization='pca', neighbors='exact', random_state=42, n_jobs=4, early_exaggeration=1, verbose=False)
emb_tr = tsne.fit(Xtr.astype(bool)); Yex = np.asarray(emb_tr.transform(Xex.astype(bool))); E = np.vstack([np.asarray(emb_tr), Yex]); print('openTSNE embedding', E.shape, 'external range', Yex.min(0).round(1), Yex.max(0).round(1))
pd.DataFrame({'compound_id': ids, 'set': np.where(isext, 'external', 'train'), 'u1': E[:, 0], 'u2': E[:, 1]}).to_csv(f"{OUTD}/emb_tsne.csv", index=False)
M = pd.read_csv(f"{OUTD}/fig7_embedding_separation_metrics.csv"); M = M[~M.embedding.str.startswith('tsne_train_')]
M = pd.concat([M, pd.DataFrame([dict(embedding='tsne_train_opentsne_p30_ee1 (genuine openTSNE transform, no early exaggeration)', **metrics(E))])], ignore_index=True); M.to_csv(f"{OUTD}/fig7_embedding_separation_metrics.csv", index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 20); print(M.round(2).to_string(index=False))
