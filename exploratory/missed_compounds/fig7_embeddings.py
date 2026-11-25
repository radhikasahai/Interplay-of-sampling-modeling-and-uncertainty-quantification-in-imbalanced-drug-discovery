"""Alternative 2-D embeddings for the NEK3 binding Fig 7 (Morgan r2 2048-bit Jaccard/Tanimoto distance): UMAP (current), tighter UMAP, joint t-SNE (sklearn, precomputed Jaccard) and an approximate train-anchored t-SNE.
Separation of the three label-free Butina 0.6 clusters that contain consistent FPs (clusters 0, 1, 21) is measured in each embedding and in fingerprint space. openTSNE could not be installed (pip install denied), so there is no true t-SNE transform of new points."""
from pathlib import Path as _Path
REPO = str(_Path(__file__).resolve().parents[2])   # repo root
MC = str(_Path(__file__).resolve().parents[0])     # exploratory/missed_compounds
for _d in ('tables', 'clustermaps_mfp', 'clustermaps_p', 'clustermaps_thr', 'grids', 'umap_fp/consistent_fn', 'umap_fp/fp_scaffold_analysis', 'moe_vs_mfp', 'cluster_first', 'grids_mfp', 'clustermaps_nek5_ext_marked18', 'heatmaps'):
    _Path(MC, _d).mkdir(parents=True, exist_ok=True)
import numpy as np, pandas as pd, umap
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
inter = X @ X.T; D = 1 - inter / (X.sum(1)[:, None] + X.sum(1)[None, :] - inter + 1e-9); np.fill_diagonal(D, 0)      # Tanimoto (Jaccard) distance
mem = pd.read_csv(f"{OUTD}/NEK3_binding_pooled_butina_membership.csv").set_index('compound_id')['butina_0.6']; lab = pd.Series(ids).map(mem).values
FPid = set(pd.read_csv(f"{OUT}/tables/consistent_FP_external_{NEK}.csv").compound); isfp = np.array([i in FPid for i in ids])
GROUPS = [0, 1, 21]; inG = np.isin(lab, GROUPS)
emb = {}
# current UMAP (train-only fit, external projected) from the saved coordinates
tc = pd.read_csv(f"{OUTD}/fig7_proto_NEK3_binding_train_holdout_coordinates.csv"); tc = tc[tc.set == 'train'].set_index('compound_id'); ec = pd.read_csv(f"{OUTD}/fig7_proto_NEK3_binding_external_coordinates.csv").set_index('compound_id')
emb['umap'] = np.vstack([tc.loc[tr.compound_id, ['u1', 'u2']].values, ec.loc[ex.compound_id, ['u1', 'u2']].values])
# tighter UMAP variants (train-only fit, external transformed)
for nn, md, sp in ((10, 0.3, 1.5), (12, 0.4, 1.8), (15, 0.5, 2.0)):
    r = umap.UMAP(n_neighbors=nn, min_dist=md, spread=sp, metric='jaccard', random_state=42); a = r.fit_transform(Xtr.astype(bool)); b = r.transform(Xex.astype(bool)); emb[f'umap_tight_nn{nn}_md{md}_sp{sp}'] = np.vstack([a, b])
# joint t-SNE on the precomputed distance matrix (init must be random with precomputed distances)
for perp in (15, 30, 50):
    emb[f'tsne_joint_p{perp}'] = TSNE(n_components=2, metric='precomputed', init='random', perplexity=perp, random_state=42, learning_rate='auto', max_iter=1500).fit_transform(D)
# approximate train-anchored t-SNE: fit on train only, then place each external compound at the similarity-weighted mean of its 10 nearest train compounds (NOT a true t-SNE transform)
ntr = len(tr); Dtr = D[:ntr, :ntr]
for perp in (30,):
    Ttr = TSNE(n_components=2, metric='precomputed', init='random', perplexity=perp, random_state=42, learning_rate='auto', max_iter=1500).fit_transform(Dtr)
    Dex = D[ntr:, :ntr]; nn_ = np.argsort(Dex, axis=1)[:, :10]; w = np.exp(-np.take_along_axis(Dex, nn_, 1) / 0.1); w /= w.sum(1, keepdims=True)
    emb[f'tsne_train_knnproj_p{perp}'] = np.vstack([Ttr, (Ttr[nn_] * w[:, :, None]).sum(1)])
def metrics(E):
    out = {}
    Dm = D if E is None else np.sqrt(((E[:, None, :] - E[None, :, :]) ** 2).sum(-1))
    sub = np.where(inG)[0]; out['silhouette_3_butina_clusters'] = silhouette_score(Dm[np.ix_(sub, sub)], lab[sub], metric='precomputed')
    wi, bt = [], []
    for g in GROUPS:
        ig = np.where(lab == g)[0]; wi.append(Dm[np.ix_(ig, ig)][np.triu_indices(len(ig), 1)].mean()); 
    for a, b in ((0, 1), (0, 21), (1, 21)): bt.append(Dm[np.ix_(np.where(lab == a)[0], np.where(lab == b)[0])].mean())
    out['between_over_within_mean_pairwise_distance'] = np.mean(bt) / np.mean(wi)
    pur, purall = [], []
    for i in np.where(isfp)[0]:
        d = Dm[i].copy(); d[i] = np.inf; nn = np.argsort(d)[:5]; pur.append(np.mean(lab[nn] == lab[i]))
    for i in sub:
        d = Dm[i].copy(); d[i] = np.inf; nn = np.argsort(d)[:5]; purall.append(np.mean(lab[nn] == lab[i]))
    out['knn5_purity_consistent_FPs'] = np.mean(pur); out['knn5_purity_all_members_of_the_3_clusters'] = np.mean(purall)
    if E is not None:
        c = {g: E[lab == g].mean(0) for g in GROUPS}; wr = np.mean([np.linalg.norm(E[lab == g] - c[g], axis=1).mean() for g in GROUPS]); out['centroid_distance_over_within_radius'] = np.mean([np.linalg.norm(c[a] - c[b]) for a, b in ((0, 1), (0, 21), (1, 21))]) / wr
    return out
rows = [dict(embedding='fingerprint space (Tanimoto distance)', **metrics(None))] + [dict(embedding=k, **metrics(v)) for k, v in emb.items()]
M = pd.DataFrame(rows); M.to_csv(f"{OUTD}/fig7_embedding_separation_metrics.csv", index=False)
with open(f"{OUTD}/fig7_embedding_separation_metrics.md", 'w') as f:
    f.write("Separation of the three label-free Butina 0.6 clusters containing consistent FPs (clusters 0, 1, 21; train + external members) in each 2-D embedding and in fingerprint space. Higher = better separated.\n\n| " + ' | '.join(M.columns) + ' |\n|' + '---|' * len(M.columns) + '\n')
    for _, r in M.iterrows(): f.write('| ' + ' | '.join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in r.values) + ' |\n')
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 20); print(M.round(2).to_string(index=False))
for k, v in emb.items(): pd.DataFrame({'compound_id': ids, 'set': np.where(isext, 'external', 'train'), 'u1': v[:, 0], 'u2': v[:, 1]}).to_csv(f"{OUTD}/emb_{k}.csv", index=False)
