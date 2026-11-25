"""STEP 2: do MOE models track MOE-space similarity, and are MOE features less separating? Model-free tests in MOE space vs Morgan (Tanimoto) space.
MOE = the scaled MOE descriptors the models use (datasets/ORIG/*_MOE_ORIG.csv scaled with the train scaler; datasets/0_external/*_MOE_external.csv scaled with the same scaler). Distances: Euclidean (as in the ADI code), cosine, and Euclidean on 20 PCA components fitted on train."""
from pathlib import Path as _Path
REPO = str(_Path(__file__).resolve().parents[3])   # repo root
MC = str(_Path(__file__).resolve().parents[1])     # exploratory/missed_compounds
for _d in ('tables', 'clustermaps_mfp', 'clustermaps_p', 'clustermaps_thr', 'grids', 'umap_fp/consistent_fn', 'umap_fp/fp_scaffold_analysis', 'moe_vs_mfp', 'cluster_first', 'grids_mfp', 'clustermaps_nek5_ext_marked18', 'heatmaps'):
    _Path(MC, _d).mkdir(parents=True, exist_ok=True)
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, average_precision_score
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
R = f"{REPO}"; PR = f"{R}/paper_results"; OUT = f"{MC}/moe_vs_mfp"
NEKS = ['NEK2_binding', 'NEK2_inhibition', 'NEK3_binding', 'NEK5_binding', 'NEK9_binding', 'NEK9_inhibition']
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
def morgan(sm): return np.array([gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in sm], dtype=np.uint8)
def tani(A, B):     # Tanimoto similarity matrix between binary matrices
    A, B = A.astype(np.float32), B.astype(np.float32); inter = A @ B.T; return inter / (A.sum(1)[:, None] + B.sum(1)[None, :] - inter + 1e-9)
def auc_ap(y, s): return (roc_auc_score(y, s), average_precision_score(y, s)) if len(set(y)) == 2 else (np.nan, np.nan)
def pdist(A, B, kind):
    if kind == 'cosine':
        An, Bn = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9), B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-9); return 1 - An @ Bn.T
    return np.sqrt(np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T, 0))
def knn_scores(D, ytr):          # D: query x train distances (smaller = closer)
    o = np.argsort(D, axis=1); out = {}
    for k in (1, 3, 5): out[f'knn{k}'] = ytr[o[:, :k]].mean(1)
    out['mind_act'] = -D[:, ytr == 1].min(1)                    # closer to a train active -> larger
    out['diff'] = D[:, ytr == 0].min(1) - D[:, ytr == 1].min(1)   # nearer to actives than to inactives -> larger
    return out
res, spear = [], []
data = {}
for nek in NEKS:
    o = pd.read_csv(f"{R}/datasets/ORIG/{nek}_MOE_ORIG.csv"); fc = [c for c in o.columns if c not in ('NEK', 'compound_id', 'base_rdkit_smiles', 'subset', 'active')]
    tr, ho = o[o.subset == 'train'].reset_index(drop=True), o[o.subset == 'test'].reset_index(drop=True); ex = pd.read_csv(f"{R}/datasets/0_external/{nek}_MOE_external.csv")
    keep = [c for c in fc if tr[c].std() > 1e-9]; Xtr, Xho, Xex = tr[keep].values, ho[keep].values, ex[keep].values
    pca = PCA(n_components=20, random_state=0).fit(Xtr); P = {'tr': pca.transform(Xtr), 'ho': pca.transform(Xho), 'ex': pca.transform(Xex)}
    Mtr, Mho, Mex = morgan(tr.base_rdkit_smiles), morgan(ho.base_rdkit_smiles), morgan(ex.base_rdkit_smiles); ytr = tr.active.values.astype(int)
    sets = {'holdout': (Xho, Mho, ho.active.values.astype(int), P['ho'], ho.compound_id.values), 'external': (Xex, Mex, ex.active.values.astype(int), P['ex'], ex.compound_id.values)}
    data[nek] = dict(ytr=ytr, Xtr=Xtr, Mtr=Mtr, tr=tr, sets=sets, P=P, keep=keep, ex=ex)
    for st, (X, M, y, Pq, ids) in sets.items():
        S = {}
        S['Tanimoto (Morgan r2 2048)'] = knn_scores(1 - tani(M, Mtr), ytr)
        S['MOE Euclidean'] = knn_scores(pdist(X, Xtr, 'euclid'), ytr); S['MOE cosine'] = knn_scores(pdist(X, Xtr, 'cosine'), ytr); S['MOE PCA20 Euclidean'] = knn_scores(pdist(Pq, P['tr'], 'euclid'), ytr)
        for sp, sc in S.items():
            for nm, v in sc.items():
                a, ap = auc_ap(y, v); res.append(dict(NEK=nek, set=st, space=sp, score=nm, ROC_AUC=a, AP=ap))
        data[nek][f'S_{st}'] = S
    # linear probes with CV on the ORIG train set (5-fold stratified) and fit-on-train evaluation on holdout / external
    for nm, Xa, Xh, Xe in (('Morgan bits', Mtr.astype(float), Mho.astype(float), Mex.astype(float)), ('MOE scaled', Xtr, Xho, Xex)):
        lr = LogisticRegression(C=0.1, max_iter=2000, class_weight='balanced'); cvp = cross_val_predict(lr, Xa, ytr, cv=StratifiedKFold(5, shuffle=True, random_state=0), method='decision_function')
        lr.fit(Xa, ytr); res.append(dict(NEK=nek, set='train-CV (5-fold)', space=f'logistic probe: {nm}', score='probe', ROC_AUC=roc_auc_score(ytr, cvp), AP=average_precision_score(ytr, cvp)))
        for st, Xq, yq in (('holdout', Xh, sets['holdout'][2]), ('external', Xe, sets['external'][2])): a, ap = auc_ap(yq, lr.decision_function(Xq)); res.append(dict(NEK=nek, set=st, space=f'logistic probe: {nm}', score='probe', ROC_AUC=a, AP=ap))
Rr = pd.DataFrame(res); Rr.to_csv(f"{OUT}/space_knn_and_probe_auc.csv", index=False); pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print('== separability of true actives from inactives (ROC-AUC), mean over 6 datasets ==')
t = Rr.groupby(['set', 'space', 'score']).ROC_AUC.mean().unstack('set').round(3); print(t.to_string())
print('\n== per dataset ROC-AUC for the diff score (nearer to actives than to inactives) and the logistic probe ==')
sub = Rr[((Rr.score == 'diff') | (Rr.score == 'probe'))]; print(sub.pivot_table(index=['space'], columns=['set', 'NEK'], values='ROC_AUC').round(2).T.to_string())
# ---- model p vs similarity-based scores (Spearman rho^2 within true class, then pooled median)
def load_preds(fam, st): return pd.read_csv(f"{PR}/all_{fam}_prod_{st}_preds.csv", usecols=['NEK', 'compound_id', 'feat_type', 'strategy', 'model_spec', 'true_label', 'pred_prob_class1'])
rows = []
for st in ('holdout', 'external'):
    P_ = pd.concat([load_preds('RF', st), load_preds('GP', st)]); P_['strategy'] = np.where(P_.model_spec.isin(['BRF', 'BRF_W']), 'UNDER', P_.strategy)
    for (nek, ft, ms, sg), g in P_.groupby(['NEK', 'feat_type', 'model_spec', 'strategy']):
        S = data[nek][f'S_{st}']; ids = data[nek]['sets'][st][4]; g = g.set_index('compound_id').loc[ids]; y = g.true_label.values.astype(int); p = g.pred_prob_class1.values
        if p.std() < 1e-9: continue
        for sp, key in (('Tanimoto (Morgan r2 2048)', 'mind_act'), ('MOE Euclidean', 'mind_act'), ('MOE cosine', 'mind_act'), ('MOE PCA20 Euclidean', 'mind_act')):
            for cls in (1, 0):
                m = y == cls
                if m.sum() > 3 and np.std(S[sp][key][m]) > 0: rows.append(dict(set=st, NEK=nek, feat=ft, model_spec=ms, strategy=sg, space=sp, true_class=cls, rho=spearmanr(p[m], S[sp][key][m])[0]))
            rows.append(dict(set=st, NEK=nek, feat=ft, model_spec=ms, strategy=sg, space=sp, true_class='all', rho=spearmanr(p, S[sp][key])[0]))
C = pd.DataFrame(rows); C['rho2'] = C.rho ** 2; C.to_csv(f"{OUT}/space_p_vs_nearest_active_correlation.csv", index=False)
print('\n== Spearman rho between model p and (minus) distance to nearest train ACTIVE in each space; median over models x datasets ==')
t = C[C.true_class != 'all'].groupby(['feat', 'space', 'set']).rho.median().unstack('set').round(2); print(t.to_string())
print('\nmedian rank R2 (rho^2), within true class:'); print(C[C.true_class != 'all'].groupby(['feat', 'space', 'set']).rho2.median().unstack('set').round(2).to_string())
# ---- figure: kNN/diff baselines per space + p-vs-similarity
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2)); order = ['Tanimoto (Morgan r2 2048)', 'MOE Euclidean', 'MOE cosine', 'MOE PCA20 Euclidean']
for a, st in zip(ax, ('holdout', 'external')):
    sdf = Rr[(Rr.set == st) & (Rr.score == 'diff') & (Rr.space.isin(order))].pivot(index='NEK', columns='space', values='ROC_AUC')[order]; sdf.plot.bar(ax=a, width=0.8); a.set_ylim(0.4, 1.0); a.set_title(f"{st}: ROC-AUC of 'nearer to train actives than to inactives' in each space", fontsize=8); a.legend(fontsize=6); a.tick_params(labelsize=7); a.axhline(0.5, c='k', lw=0.5)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_knn_diff_auc_by_space.png", dpi=140)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
for a, st in zip(ax, ('holdout', 'external')):
    sub = C[(C.set == st) & (C.true_class != 'all') & (C.space.isin(['Tanimoto (Morgan r2 2048)', 'MOE Euclidean']))]
    for k, (feat, sp) in enumerate((('MFP', 'Tanimoto (Morgan r2 2048)'), ('MOE', 'MOE Euclidean'), ('MFP', 'MOE Euclidean'), ('MOE', 'Tanimoto (Morgan r2 2048)'))):
        v = sub[(sub.feat == feat) & (sub.space == sp)].rho.dropna(); a.boxplot(v, positions=[k], widths=0.6, showfliers=False)
    a.set_xticks(range(4), ['MFP models\nvs Tanimoto', 'MOE models\nvs MOE Euclid.', 'MFP models\nvs MOE Euclid.', 'MOE models\nvs Tanimoto'], fontsize=7); a.set_ylabel('Spearman rho: p vs -distance to nearest train active\n(within true class)', fontsize=7); a.set_title(st, fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_p_vs_similarity_by_space.png", dpi=140)
import pickle; pickle.dump({k: {kk: vv for kk, vv in v.items() if kk in ('ytr', 'keep')} for k, v in data.items()}, open(f"{OUT}/_cache.pkl", 'wb'))
