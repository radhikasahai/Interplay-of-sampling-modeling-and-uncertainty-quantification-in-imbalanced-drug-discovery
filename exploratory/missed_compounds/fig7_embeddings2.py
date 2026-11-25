"""Fig 7 embeddings, part 2: (1) a genuine partial t-SNE transform of external compounds into a train-only t-SNE reference (own numpy/scipy implementation of the openTSNE-style transform; openTSNE could not be installed),
(2) a small grid of t-SNE-like UMAP settings. Separation of the Butina 0.6 clusters containing consistent FPs is measured as in fig7_embeddings.py."""
from pathlib import Path as _Path
REPO = str(_Path(__file__).resolve().parents[2])   # repo root
MC = str(_Path(__file__).resolve().parents[0])     # exploratory/missed_compounds
for _d in ('tables', 'clustermaps_mfp', 'clustermaps_p', 'clustermaps_thr', 'grids', 'umap_fp/consistent_fn', 'umap_fp/fp_scaffold_analysis', 'moe_vs_mfp', 'cluster_first', 'grids_mfp', 'clustermaps_nek5_ext_marked18', 'heatmaps'):
    _Path(MC, _d).mkdir(parents=True, exist_ok=True)
import numpy as np, pandas as pd, umap
from scipy.optimize import minimize
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from common_p import *
NEK = 'NEK3_binding'; RAW = f"{REPO}/datasets"; OUTD = f"{OUT}/umap_fp"
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048); bits = lambda sm: np.array([gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in sm], dtype=np.float32)
o = pd.read_csv(f"{RAW}/ORIG/{NEK}_MFP_ORIG.csv", usecols=['compound_id', 'base_rdkit_smiles', 'subset', 'active']); tr = o[o.subset == 'train'].reset_index(drop=True)
C, Pw, MODELS = load(); ex = C.loc[(NEK, 'external')].reset_index()[['compound_id', 'base_rdkit_smiles', 'true_label']]
Xtr, Xex = bits(tr.base_rdkit_smiles), bits(ex.base_rdkit_smiles); X = np.vstack([Xtr, Xex]); ids = np.r_[tr.compound_id.values, ex.compound_id.values]; isext = np.r_[np.zeros(len(tr), bool), np.ones(len(ex), bool)]
inter = X @ X.T; D = 1 - inter / (X.sum(1)[:, None] + X.sum(1)[None, :] - inter + 1e-9); np.fill_diagonal(D, 0); ntr = len(tr)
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
rows = []
# ---- (1) genuine partial t-SNE transform (reference = train-only sklearn t-SNE, perplexity 30; new points optimised independently against the fixed reference)
PERP = 30
Ttr = TSNE(n_components=2, metric='precomputed', init='random', perplexity=PERP, random_state=42, learning_rate='auto', max_iter=1500).fit_transform(D[:ntr, :ntr])
Dex = D[ntr:, :ntr] ** 2; K = 3 * PERP; nn = np.argsort(Dex, axis=1)[:, :K]; dnn = np.take_along_axis(Dex, nn, 1)
P = np.zeros_like(dnn)
for i in range(len(P)):          # perplexity calibration (binary search on beta) over the K nearest train compounds
    lo, hi, beta = 0.0, np.inf, 1.0 / max(dnn[i].mean(), 1e-6)
    for _ in range(60):
        p = np.exp(-(dnn[i] - dnn[i].min()) * beta); p /= p.sum(); H = -(p * np.log(p + 1e-12)).sum()
        if abs(H - np.log(PERP)) < 1e-4: break
        if H > np.log(PERP): lo = beta; beta = beta * 2 if hi == np.inf else (beta + hi) / 2
        else: hi = beta; beta = (beta + lo) / 2
    P[i] = p
Y0 = (Ttr[nn] * P[:, :, None]).sum(1)
def kl_grad(y_flat):
    Y = y_flat.reshape(-1, 2); diff = Y[:, None, :] - Ttr[None, :, :]; w = 1 / (1 + (diff ** 2).sum(-1)); Z = w.sum(1, keepdims=True); Q = w / Z
    Qn = np.take_along_axis(Q, nn, 1); kl = (P * (np.log(P + 1e-12) - np.log(Qn + 1e-12))).sum()
    Pfull = np.zeros_like(Q); np.put_along_axis(Pfull, nn, P, 1); g = 4 * ((Pfull - Q) * w)[:, :, None] * diff
    return kl, g.sum(1).ravel()
kl0, _ = kl_grad(Y0.ravel()); res = minimize(kl_grad, Y0.ravel(), jac=True, method='L-BFGS-B', options=dict(maxiter=500)); print(f"t-SNE transform: KL {kl0:.3f} -> {res.fun:.3f} ({res.nit} iterations)")
Yex = res.x.reshape(-1, 2); emb = {'tsne_train_transform_p30': np.vstack([Ttr, Yex])}
# ---- (2) UMAP settings that mimic t-SNE (train-only fit, external transformed)
GRID = [dict(n_neighbors=30, min_dist=0.1, spread=1.0, init='random', repulsion_strength=3, negative_sample_rate=20),
        dict(n_neighbors=30, min_dist=0.3, spread=1.5, init='random', repulsion_strength=2, negative_sample_rate=20),
        dict(n_neighbors=50, min_dist=0.5, spread=2.0, init='random', repulsion_strength=5, negative_sample_rate=30),
        dict(n_neighbors=40, min_dist=0.1, spread=1.0, init='spectral', repulsion_strength=3, negative_sample_rate=15),
        dict(n_neighbors=15, min_dist=0.3, spread=1.5, init='random', repulsion_strength=2, negative_sample_rate=20),
        dict(n_neighbors=30, min_dist=0.5, spread=2.0, init='spectral', repulsion_strength=2, negative_sample_rate=10),
        dict(n_neighbors=50, min_dist=0.1, spread=1.0, init='random', repulsion_strength=5, negative_sample_rate=30),
        dict(n_neighbors=30, min_dist=0.1, spread=1.0, init='random', repulsion_strength=1, negative_sample_rate=5)]
for g in GRID:
    name = 'umap_' + '_'.join(f"{k[:4]}{v}" for k, v in g.items())
    r = umap.UMAP(metric='jaccard', random_state=42, n_epochs=1000, **g); a = r.fit_transform(Xtr.astype(bool)); b = r.transform(Xex.astype(bool)); emb[name] = np.vstack([a, b])
old = pd.read_csv(f"{OUTD}/fig7_embedding_separation_metrics.csv")
new = pd.DataFrame([dict(embedding=k, **metrics(v)) for k, v in emb.items()])
M = pd.concat([old, new], ignore_index=True); M.to_csv(f"{OUTD}/fig7_embedding_separation_metrics.csv", index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 20); print(M.round(2).to_string(index=False))
for k, v in emb.items(): pd.DataFrame({'compound_id': ids, 'set': np.where(isext, 'external', 'train'), 'u1': v[:, 0], 'u2': v[:, 1]}).to_csv(f"{OUTD}/emb_{k}.csv", index=False)
