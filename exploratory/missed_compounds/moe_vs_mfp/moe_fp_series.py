"""STEP 2b: consistent false-positive (FP) series in MOE vs Tanimoto space. (a) are an FP's nearest ORIG train compounds the same in both spaces, (b) do MOE models also call the FPs active, (c) are FPs separable from true external actives in either space."""
from pathlib import Path as _Path
REPO = str(_Path(__file__).resolve().parents[3])   # repo root
MC = str(_Path(__file__).resolve().parents[1])     # exploratory/missed_compounds
for _d in ('tables', 'clustermaps_mfp', 'clustermaps_p', 'clustermaps_thr', 'grids', 'umap_fp/consistent_fn', 'umap_fp/fp_scaffold_analysis', 'moe_vs_mfp', 'cluster_first', 'grids_mfp', 'clustermaps_nek5_ext_marked18', 'heatmaps'):
    _Path(MC, _d).mkdir(parents=True, exist_ok=True)
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
R = f"{REPO}"; PR = f"{R}/paper_results"; OUT = f"{MC}/moe_vs_mfp"
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
morgan = lambda sm: np.array([gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in sm], dtype=np.float32)
def tani(A, B): inter = A @ B.T; return inter / (A.sum(1)[:, None] + B.sum(1)[None, :] - inter + 1e-9)
def eu(A, B): return np.sqrt(np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T, 0))
FP = pd.read_csv(f"{MC}/tables/consistent_FP_combined.csv"); FP = FP[FP.set == 'external']
rows, call_rows, sep_rows = [], [], []
calls = {}
for fam in ('RF', 'GP'):
    d = pd.read_csv(f"{PR}/all_{fam}_prod_external_preds.csv", usecols=['NEK', 'compound_id', 'feat_type', 'strategy', 'model_spec', 'true_label', 'prediction']); calls[fam] = d
CALL = pd.concat(calls.values()); CALL['model'] = CALL.feat_type + '|' + CALL.model_spec + '|' + CALL.strategy
for nek, fpn in FP.groupby('dataset'):
    o = pd.read_csv(f"{R}/datasets/ORIG/{nek}_MOE_ORIG.csv"); fc = [c for c in o.columns if c not in ('NEK', 'compound_id', 'base_rdkit_smiles', 'subset', 'active')]
    tr = o[o.subset == 'train'].reset_index(drop=True); keep = [c for c in fc if tr[c].std() > 1e-9]; ex = pd.read_csv(f"{R}/datasets/0_external/{nek}_MOE_external.csv").set_index('compound_id')
    Xtr, Xex = tr[keep].values, ex[keep].values; Mtr, Mex = morgan(tr.base_rdkit_smiles), morgan(ex.base_rdkit_smiles); ytr = tr.active.values; tid = tr.compound_id.values
    pos = {c: i for i, c in enumerate(ex.index)}; fi = np.array([pos[c] for c in fpn.compound])
    Dm, Dt = eu(Xex[fi], Xtr), 1 - tani(Mex[fi], Mtr)
    for k, (cid, r) in enumerate(zip(fpn.compound, fpn.itertuples())):
        om, ot = np.argsort(Dm[k]), np.argsort(Dt[k]); nn_t = ot[0]; rank_t_in_moe = int(np.where(om == nn_t)[0][0]) + 1
        top5_t, top5_m = set(ot[:5]), set(om[:5])
        rows.append(dict(dataset=nek, compound=cid, tanimoto_nn=tid[nn_t], moe_nn=tid[om[0]], same_nn=bool(om[0] == nn_t), rank_of_tanimoto_nn_in_moe_space=rank_t_in_moe, top5_overlap=len(top5_t & top5_m), moe_nn_is_active=int(ytr[om[0]]), tanimoto_nn_is_active=int(ytr[nn_t]),
                         moe_dist_to_nearest_train_active=Dm[k][ytr == 1].min(), moe_dist_to_nearest_train=Dm[k].min(), moe_nn_dist_percentile_among_external=float((eu(Xex, Xtr).min(1) < Dm[k].min()).mean())))
    # (c) FP vs true external actives: leave-one-out nearest-class distance in each space
    act = np.where(ex.active.values == 1)[0]; fpset = fi; both = np.concatenate([fpset, act]); lab = np.r_[np.ones(len(fpset)), np.zeros(len(act))]
    if len(fpset) >= 3 and len(act) >= 3:
        for sp, D in (('MOE Euclidean', eu(Xex[both], Xex[both])), ('Tanimoto', 1 - tani(Mex[both], Mex[both]))):
            np.fill_diagonal(D, np.inf); dF = D[:, lab == 1].min(1); dA = D[:, lab == 0].min(1); score = dA - dF      # larger = closer to the FP class
            sep_rows.append(dict(dataset=nek, space=sp, n_FPs=len(fpset), n_true_actives=len(act), LOO_nearest_class_AUC_FP_vs_active=roc_auc_score(lab, score)))
    # (b) call rates of MOE vs MFP models on the FPs (external, default call)
    cn = CALL[(CALL.NEK == nek) & CALL.compound_id.isin(fpn.compound)]
    for ft in ('MFP', 'MOE'):
        g = cn[cn.feat_type == ft]; per = g.groupby('compound_id').prediction.sum()
        base = CALL[(CALL.NEK == nek) & (CALL.feat_type == ft) & (CALL.true_label == 0) & ~CALL.compound_id.isin(fpn.compound)].groupby('compound_id').prediction.sum()
        call_rows.append(dict(dataset=nek, feat=ft, n_FPs=len(per), mean_models_calling_active_of_12=per.mean(), share_FPs_called_by_ge10=float((per >= 10).mean()), share_FPs_called_by_ge6=float((per >= 6).mean()),
                              other_external_inactives_mean_calls_of_12=base.mean(), ratio_FP_vs_other=per.mean() / base.mean() if base.mean() > 0 else np.nan))
A = pd.DataFrame(rows); A.to_csv(f"{OUT}/fp_nn_overlap_moe_vs_tanimoto.csv", index=False); B = pd.DataFrame(call_rows); B.to_csv(f"{OUT}/fp_call_rates_moe_vs_mfp.csv", index=False); S = pd.DataFrame(sep_rows); S.to_csv(f"{OUT}/fp_vs_true_active_separability.csv", index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print('(a) nearest ORIG train compound of each consistent external FP, MOE space vs Tanimoto space:'); print(A.groupby('dataset').agg(n=('compound', 'size'), same_nn=('same_nn', 'mean'), median_rank_of_tanimoto_nn_in_moe=('rank_of_tanimoto_nn_in_moe_space', 'median'), mean_top5_overlap=('top5_overlap', 'mean'), moe_nn_active=('moe_nn_is_active', 'mean'), tanimoto_nn_active=('tanimoto_nn_is_active', 'mean'), moe_nn_dist_percentile=('moe_nn_dist_percentile_among_external', 'median')).round(2).to_string())
print('overall: same NN', A.same_nn.mean().round(2), '| median rank of the Tanimoto NN in MOE space', A.rank_of_tanimoto_nn_in_moe_space.median(), '| mean top-5 overlap', A.top5_overlap.mean().round(2), 'of 5')
print('\n(b) calls on the consistent FPs, default call, MFP vs MOE models:'); print(B.round(2).to_string(index=False))
print('\n(c) FPs vs true external actives: leave-one-out nearest-class AUC:'); print(S.round(2).to_string(index=False))
