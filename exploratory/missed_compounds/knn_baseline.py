"""Tanimoto kNN baseline (Morgan r2, 2048 bits) per dataset vs the MFP prod models; and how well kNN/similarity scores explain model p."""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score, matthews_corrcoef, recall_score, precision_score, confusion_matrix
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from common_p import *

gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
fp = lambda s: gen.GetFingerprint(Chem.MolFromSmiles(s))
C, Pw, MODELS = load()
MFP = [m for m in MODELS if '-MFP-' in m]
NEKS = ['NEK2_binding', 'NEK3_binding', 'NEK5_binding', 'NEK9_binding', 'NEK2_inhibition', 'NEK9_inhibition']

def met(y, call, score):
    tn, fp_, fn, tp = confusion_matrix(y, call, labels=[0, 1]).ravel()
    rec = tp / max(tp + fn, 1); spec = tn / max(tn + fp_, 1)
    return dict(ROC_AUC=roc_auc_score(y, score) if len(set(score)) > 1 else 0.5, AP=average_precision_score(y, score), recall=rec, precision=tp / (tp + fp_) if tp + fp_ else np.nan,
                specificity=spec, balanced_accuracy=(rec + spec) / 2, MCC=matthews_corrcoef(y, call) if call.any() and not call.all() else 0.0, n_called_active=int(call.sum()))

scores, rows = {}, []
for variant in ('ORIG', 'UNDER'):
    for nek in NEKS:
        d = pd.read_csv(f"{CORE}/datasets/{variant}/{nek}_MFP_{variant}.csv", usecols=['compound_id', 'base_rdkit_smiles', 'subset', 'active']); d = d[d.subset == 'train']
        tf, ty = [fp(s) for s in d.base_rdkit_smiles], d.active.values.astype(int)
        for st in ('holdout', 'external'):
            g = C.loc[(nek, st)]; y = g.true_label.values; S = {}
            for k_ in ('maxsim_active', 'maxsim_inactive', 'diff', 'knn1', 'knn3', 'knn5', 'knn3w', 'knn5w'): S[k_] = np.zeros(len(g))
            for n_, s in enumerate(g.base_rdkit_smiles):
                sims = np.array(DataStructs.BulkTanimotoSimilarity(fp(s), tf)); o = np.argsort(-sims)
                S['maxsim_active'][n_] = sims[ty == 1].max(); S['maxsim_inactive'][n_] = sims[ty == 0].max(); S['diff'][n_] = S['maxsim_active'][n_] - S['maxsim_inactive'][n_]
                for k in (1, 3, 5):
                    top = o[:k]; S[f'knn{k}'][n_] = ty[top].mean()
                    if k > 1: S[f'knn{k}w'][n_] = (sims[top] * ty[top]).sum() / max(sims[top].sum(), 1e-9)
            calls = {'1-NN': (S['knn1'] >= 0.5, S['knn1']), '3-NN vote': (S['knn3'] >= 0.5, S['knn3']), '5-NN vote': (S['knn5'] >= 0.5, S['knn5']),
                     '3-NN sim-weighted': (S['knn3w'] >= 0.5, S['knn3w']), '5-NN sim-weighted': (S['knn5w'] >= 0.5, S['knn5w']),
                     'maxsim_active - maxsim_inactive > 0': (S['diff'] > 0, S['diff']), 'maxsim_active alone (AUC only; call = >=0.6)': (S['maxsim_active'] >= 0.6, S['maxsim_active'])}
            for name, (c, sc) in calls.items():
                rows.append(dict(train_variant=variant, NEK=nek, set=st, method=name, **met(y, c.astype(int), sc)))
            if variant == 'ORIG': scores[(nek, st)] = pd.DataFrame(S, index=g.index)
K = pd.DataFrame(rows); K.to_csv(f"{OUT}/tables/knn_baseline_metrics.csv", index=False)

# models (default 0.5 calls) from the results files, MFP only
res = []
for st in ('holdout', 'external'):
    d = pd.concat([pd.read_csv(f"{CORE}/paper_results/all_{f}_prod_{st}_results.csv") for f in ('RF', 'GP')]); d = d[d.feat_type == 'MFP']
    d['model'] = [mname(a, b, c) for a, b, c in zip(d.model_spec, d.feat_type, d.strategy)]; d['set'] = st
    res.append(d)
R = pd.concat(res).reset_index(drop=True).rename(columns={'average_precision': 'AP', 'MCC': 'MCC'})
PICKS = {'NEK2_binding': ['GP_RBF-MFP-UNDER', 'GP_M-MFP-UNDER'], 'NEK2_inhibition': ['BRF-MFP-UNDER', 'RF_W-MFP-ORIG', 'RF-MFP-SMOTE'], 'NEK3_binding': ['BRF-MFP-UNDER', 'GP_M-MFP-UNDER', 'RF-MFP-UNDER'],
         'NEK5_binding': ['BRF-MFP-UNDER', 'RF-MFP-SMOTE', 'RF_W-MFP-ORIG'], 'NEK9_binding': ['BRF_W-MFP-UNDER', 'GP_M-MFP-UNDER', 'RF-MFP-SMOTE'], 'NEK9_inhibition': ['GP_M-MFP-SMOTE', 'RF-MFP-ORIG', 'BRF-MFP-UNDER']}
cols = ['ROC_AUC', 'AP', 'recall', 'precision', 'specificity', 'balanced_accuracy', 'MCC']
tab = []
for nek in NEKS:
    for st in ('holdout', 'external'):
        for m in PICKS[nek]:
            r = R[(R.NEK == nek) & (R.set == st) & (R.model == m)].iloc[0]; tab.append(dict(NEK=nek, set=st, method=f"MODEL pick {m} (0.5)", **{c: r[c] for c in cols}))
        b = R[(R.NEK == nek) & (R.set == st)]
        for crit in ('balanced_accuracy', 'ROC_AUC'):
            r = b.loc[b[crit].idxmax()]; tab.append(dict(NEK=nek, set=st, method=f"MODEL best-of-12 by {crit} on this set ({r.model}; oracle)", **{c: r[c] for c in cols}))
        for _, r in K[(K.NEK == nek) & (K.set == st) & (K.train_variant == 'ORIG')].iterrows(): tab.append(dict(NEK=nek, set=st, method=f"kNN {r.method} [ORIG train]", **{c: r[c] for c in cols}))
TAB = pd.DataFrame(tab); TAB[cols] = TAB[cols].astype(float); TAB.to_csv(f"{OUT}/tables/knn_vs_models.csv", index=False)
pd.set_option('display.width', 250)
for st in ('holdout', 'external'):
    print(st)
    for crit in ('ROC_AUC', 'balanced_accuracy'):
        sub = TAB[TAB.set == st]
        piv = sub.assign(grp=np.where(sub.method.str.startswith('MODEL pick'), 'pick (mean)', np.where(sub.method.str.contains('best-of-12 by balanced'), 'best-of-12 bal_acc (oracle)', np.where(sub.method.str.contains('best-of-12 by ROC'), 'best-of-12 AUC (oracle)', sub.method.str.replace(r' \[ORIG train\]', '', regex=True))))).groupby(['grp', 'NEK'])[crit].mean().unstack().round(2)
        piv['mean'] = piv.mean(axis=1).round(2); print(crit); print(piv.sort_values('mean', ascending=False).to_string())

# does maxsim-to-train-active or kNN explain p? per model x dataset x set (all compounds, rank correlation)
ex = []
for (nek, st), S in scores.items():
    p = Pw.loc[(nek, st)].loc[S.index]
    for m in MODELS:
        if p[m].nunique() < 3: continue
        r = {k: spearmanr(p[m], S[k])[0] for k in ('maxsim_active', 'diff', 'knn5w', 'knn5')}
        ex.append(dict(NEK=nek, set=st, model=m, strategy=m.split('-')[2], **{f'rho_{k}': v for k, v in r.items()}, **{f'R2rank_{k}': v ** 2 for k, v in r.items()}))
EX = pd.DataFrame(ex); EX.to_csv(f"{OUT}/tables/p_explained_by_similarity_knn.csv", index=False)
print(EX.groupby(['strategy'])[['rho_maxsim_active', 'rho_diff', 'rho_knn5w', 'rho_knn5']].median().round(2).to_string())
print(EX.groupby(['strategy'])[['R2rank_maxsim_active', 'R2rank_diff', 'R2rank_knn5w', 'R2rank_knn5']].median().round(2).to_string())
print('share of model-dataset-set rows where rho(p,maxsim_active) > rho(p,knn5w):', (EX.rho_maxsim_active > EX.rho_knn5w).mean().round(2), ' > rho(p,diff):', (EX.rho_maxsim_active > EX.rho_diff).mean().round(2))
