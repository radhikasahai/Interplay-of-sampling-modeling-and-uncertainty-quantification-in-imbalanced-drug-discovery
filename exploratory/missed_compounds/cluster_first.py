"""Unbiased cluster-first analysis of ORIG-vs-external (and holdout) mismatches. Clusters are defined WITHOUT looking at FPs, labels or predictions.
Primary: Butina (Tanimoto distance, Morgan r2 2048 bits) at 0.4 on the POOLED set ORIG train + holdout + external (387) per dataset; sensitivity: 0.6 pooled; secondary: cluster ORIG train+holdout only
at 0.4 and assign each external compound to the cluster of its nearest member if Tanimoto >= 0.6 (else unassigned). 12 MFP prod models; three decision rules: stored default call, k-fold MCC threshold, k-fold BA threshold."""
from pathlib import Path as _Path
REPO = str(_Path(__file__).resolve().parents[2])   # repo root
MC = str(_Path(__file__).resolve().parents[0])     # exploratory/missed_compounds
for _d in ('tables', 'clustermaps_mfp', 'clustermaps_p', 'clustermaps_thr', 'grids', 'umap_fp/consistent_fn', 'umap_fp/fp_scaffold_analysis', 'moe_vs_mfp', 'cluster_first', 'grids_mfp', 'clustermaps_nek5_ext_marked18', 'heatmaps'):
    _Path(MC, _d).mkdir(parents=True, exist_ok=True)
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import fisher_exact, spearmanr
from sklearn.metrics import roc_auc_score
from rdkit import Chem, DataStructs
from rdkit.Chem import Draw, rdFingerprintGenerator
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.ML.Cluster import Butina
from common_p import *

gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048); fp = lambda s: gen.GetFingerprint(Chem.MolFromSmiles(s))
RAW = f"{REPO}/datasets"; NEKS = ['NEK2_binding', 'NEK2_inhibition', 'NEK3_binding', 'NEK5_binding', 'NEK9_binding', 'NEK9_inhibition']
C, Pw, MODELS = load(); MFP = [m for m in MODELS if '-MFP-' in m]; STRAT = {s: [i for i, m in enumerate(MFP) if m.endswith(s)] for s in STRAT_ORDER}
TH = pd.read_csv(f"{OUT}/tables/thresholds_per_model_dataset.csv"); raw = pd.read_csv(f"{RAW}/0_external/20260306_round1_final_pIC50s_for_ML.csv").set_index('compound_id')
os_ = __import__('os'); os_.makedirs(f"{OUT}/cluster_first", exist_ok=True)

def butina(fps, cut):
    n = len(fps); d = []
    for i in range(1, n): d.extend(1 - np.array(DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])))
    lab = np.zeros(n, int)
    for k, c in enumerate(Butina.ClusterData(d, n, cut, isDistData=True)): lab[list(c)] = k
    return lab
def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return c - h, c + h
def newcombe(k1, n1, k2, n2):      # CI for p2 - p1
    l1, u1 = wilson(k1, n1); l2, u2 = wilson(k2, n2); p1, p2 = k1 / n1, k2 / n2
    return (p2 - p1) - np.sqrt((p2 - l2) ** 2 + (u1 - p1) ** 2), (p2 - p1) + np.sqrt((u2 - p2) ** 2 + (p1 - l1) ** 2)

all_clusters, summaries, concs = [], [], []
for nek in NEKS:
    own = nek.split('_')[0]
    o = pd.read_csv(f"{RAW}/ORIG/{nek}_MFP_ORIG.csv", usecols=['compound_id', 'base_rdkit_smiles', 'subset', 'active']); o['subset'] = o.subset.map({'train': 'train', 'test': 'holdout'}); o = o.rename(columns={'active': 'label'})
    exd = C.loc[(nek, 'external')].reset_index()[['compound_id', 'base_rdkit_smiles', 'true_label']].rename(columns={'true_label': 'label'}); exd['subset'] = 'external'
    pool = pd.concat([o[['compound_id', 'base_rdkit_smiles', 'subset', 'label']], exd]).reset_index(drop=True); fps = [fp(s) for s in pool.base_rdkit_smiles]
    # per-set arrays of calls/p for holdout and external members
    dd = pd.read_csv(f"{RAW}/1_deduplicated/{nek}_assay.csv").set_index('compound_id'); vcol = [c for c in dd.columns if c.startswith('pct_')][0]
    info = {}
    for st in ('holdout', 'external'):
        g = C.loc[(nek, st)]; p = Pw.loc[(nek, st)].loc[g.index, MFP].values; th = TH[(TH.NEK == nek) & (TH.set == st)].set_index('model').loc[MFP]
        info[st] = dict(ids=list(g.index), y=g.true_label.values.astype(int), p=p, rules={'default': g[MFP].values.astype(int), 'MCC': (p >= th.t_mcc.values).astype(int), 'BA': (p >= th.t_bal_acc.values).astype(int)})
        info[st]['pos'] = {c: i for i, c in enumerate(info[st]['ids'])}
    variants = {}
    variants['pooled_0.4'] = butina(fps, 0.4); variants['pooled_0.6'] = butina(fps, 0.6)
    ho_mask = (pool.subset != 'external').values; lab_o = butina([f for f, m in zip(fps, ho_mask) if m], 0.4); sec = np.full(len(pool), -1); sec[np.where(ho_mask)[0]] = lab_o
    ofp = [f for f, m in zip(fps, ho_mask) if m]
    for i in np.where(~ho_mask)[0]:
        s = np.array(DataStructs.BulkTanimotoSimilarity(fps[i], ofp)); j = s.argmax(); sec[i] = lab_o[j] if s[j] >= 0.6 else -1
    variants['orig_clustered_0.4_external_assigned'] = sec
    for vname, labels in variants.items():
        pool['cl'] = labels; rows = []
        for cl, g in pool.groupby('cl'):
            if cl < 0 and vname.startswith('orig'): continue
            tr, ho, ex = g[g.subset == 'train'], g[g.subset == 'holdout'], g[g.subset == 'external']; orig = g[g.subset != 'external']
            if len(ex) == 0: continue
            r = dict(dataset=nek, variant=vname, cluster=int(cl), n_train=len(tr), n_holdout=len(ho), n_external=len(ex), n_orig=len(orig), train_active_frac=tr.label.mean() if len(tr) else np.nan, holdout_active_frac=ho.label.mean() if len(ho) else np.nan,
                     orig_active_frac=orig.label.mean() if len(orig) else np.nan, external_active_frac=ex.label.mean(), external_actives=int(ex.label.sum()), orig_actives=int(orig.label.sum()))
            if len(orig):
                tab = [[int(orig.label.sum()), len(orig) - int(orig.label.sum())], [int(ex.label.sum()), len(ex) - int(ex.label.sum())]]; r['label_shift_fisher_p'] = fisher_exact(tab)[1]; r['active_rate_shift_ext_minus_orig'] = r['external_active_frac'] - r['orig_active_frac']
                lo, hi = newcombe(int(orig.label.sum()), len(orig), int(ex.label.sum()), len(ex)); r['shift_ci_lo'], r['shift_ci_hi'] = lo, hi
            for st in ('holdout', 'external'):
                sub = g[g.subset == st]
                if len(sub) == 0: continue
                I = info[st]; ix = np.array([I['pos'][c] for c in sub.compound_id if c in I['pos']]); y = I['y'][ix]; P = I['p'][ix]; r[f'{st}_n_scored'] = len(ix); r[f'{st}_true_active_frac'] = y.mean()
                r[f'{st}_mean_p'] = P.mean(); r[f'{st}_mean_p_actives'] = P[y == 1].mean() if (y == 1).any() else np.nan; r[f'{st}_mean_p_inactives'] = P[y == 0].mean() if (y == 0).any() else np.nan
                if (y == 1).any() and (y == 0).any(): r[f'{st}_auc_p_mean_over_models'] = np.mean([roc_auc_score(y, P[:, k]) for k in range(12)])
                for rule, M_ in I['rules'].items():
                    cm = M_[ix]; r[f'{st}_call_rate_{rule}'] = cm.mean(); r[f'{st}_mismatch_{rule}'] = cm.mean() - y.mean()          # call rate minus true active fraction
                    r[f'{st}_FN_rate_{rule}'] = (1 - cm[y == 1]).mean() if (y == 1).any() else np.nan; r[f'{st}_FP_rate_{rule}'] = cm[y == 0].mean() if (y == 0).any() else np.nan
                    r[f'{st}_models_wrong_frac_{rule}'] = np.where(y[:, None] == 1, 1 - cm, cm).mean()
                    if rule == 'default':
                        for s_, ids_ in STRAT.items(): r[f'{st}_call_rate_default_{s_}'] = cm[:, ids_].mean()
                        r[f'{st}_n_consensus_FP'] = int(((y == 0) & (cm.sum(1) >= 10)).sum()); r[f'{st}_n_consensus_FN'] = int(((y == 1) & (cm.sum(1) <= 2)).sum())
                        r[f'{st}_wrong_total_FP'] = int(cm[y == 0].sum()); r[f'{st}_wrong_total_FN'] = int((1 - cm[y == 1]).sum())
            rows.append(r)
        R = pd.DataFrame(rows); R['series_id'] = R.cluster
        # classification (primary variant only is reported in the summary, but computed for all): clusters with >=3 external members
        def cls(r):
            if r.n_external < 3 or r.n_orig < 1: return 'n/a (n_external<3 or no ORIG members)'
            a_o, a_e = r.orig_active_frac, r.external_active_frac; ms = {k: r.get(f'external_mismatch_{k}', np.nan) for k in ('default', 'MCC', 'BA')}
            big = {k: abs(v) >= 0.3 for k, v in ms.items()}; same = len({np.sign(v) for k, v in ms.items() if big[k]}) <= 1; n_rules = sum(big.values())
            c = r.external_call_rate_default
            if abs(a_o - a_e) >= 0.3 and abs(c - a_o) < abs(c - a_e): return 'a: label shift (calls follow ORIG rate)'
            if n_rules == 3 and same: return 'b: model miss at all three rules (labels similar)' if abs(a_o - a_e) < 0.3 else 'b: model miss at all three rules (labels also shifted)'
            if big['default'] and n_rules < 3: return 'c: threshold-driven (mismatch at default but not at all rules)'
            if n_rules >= 1: return 'c: rule-dependent mismatch (not at default)'
            return 'no mismatch (|call rate - true active rate| < 0.3 at every rule)'
        R['mismatch_class'] = R.apply(cls, axis=1); all_clusters.append(R)
        if vname == 'pooled_0.4':
            R.to_csv(f"{OUT}/tables/cluster_first_{nek}.csv", index=False)
            # concentration of external errors across clusters (default rule): continuous model-errors and consensus errors
            for kind, col_t, col_c in (('FP', 'external_wrong_total_FP', 'external_n_consensus_FP'), ('FN', 'external_wrong_total_FN', 'external_n_consensus_FN')):
                v = R[col_t].fillna(0).values; srt = np.sort(v)[::-1]; tot = v.sum()
                gini = (np.abs(v[:, None] - v[None, :]).sum() / (2 * len(v) ** 2 * v.mean())) if tot > 0 else np.nan
                concs.append(dict(dataset=nek, error_type=kind, n_clusters_with_external=len(R), total_model_errors=int(tot), share_top1=srt[:1].sum() / tot if tot else np.nan, share_top3=srt[:3].sum() / tot if tot else np.nan, share_top5=srt[:5].sum() / tot if tot else np.nan, gini=gini,
                                  clusters_with_consensus_error=int((R[col_c] >= 1).sum()), n_consensus_errors=int(R[col_c].sum())))
            # figures
            fig, ax = plt.subplots(1, 2, figsize=(12, 5)); Rm = R[(R.n_orig >= 1) & (R.n_external >= 1)]
            sc = ax[0].scatter(Rm.orig_active_frac, Rm.external_active_frac, s=20 + 12 * Rm.n_external.clip(upper=40), c=Rm.external_call_rate_default, cmap='viridis', vmin=0, vmax=1, edgecolors='k', linewidths=0.4, alpha=0.85)
            ax[0].plot([0, 1], [0, 1], c='#999999', lw=0.8); ax[0].set_xlabel('active rate in ORIG members of the cluster (train+holdout)'); ax[0].set_ylabel('active rate in external members'); fig.colorbar(sc, ax=ax[0], label='mean fraction of 12 MFP models calling active (external members, default call)')
            ax[0].set_title(f"{nek}: Butina 0.4 on pooled set; {len(Rm)} clusters with ORIG and external members (size = n external)", fontsize=8)
            top = Rm.assign(score=Rm.n_external * Rm.external_mismatch_default.abs()).sort_values('score', ascending=False).head(25)
            for _, r_ in top.head(8).iterrows(): ax[0].annotate(f"c{int(r_.cluster)}", (r_.orig_active_frac, r_.external_active_frac), fontsize=6, xytext=(3, 3), textcoords='offset points')
            # heatmap of mismatch (call rate - true active rate) clusters x model, top 25 clusters, external members, default rule
            mat, names = [], []
            for _, r_ in top.iterrows():
                ids = pool[(pool.cl == int(r_.cluster)) & (pool.subset == 'external')].compound_id; I = info['external']; ix = np.array([I['pos'][c] for c in ids]); y = I['y'][ix]; mat.append(I['rules']['default'][ix].mean(0) - y.mean()); names.append(f"c{int(r_.cluster)} (n{int(r_.n_external)}, orig act {r_.orig_active_frac:.2f}, ext act {r_.external_active_frac:.2f})")
            if mat:
                im = ax[1].imshow(np.array(mat), cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto'); ax[1].set_xticks(range(12), MFP, rotation=90, fontsize=6); ax[1].set_yticks(range(len(names)), names, fontsize=6); fig.colorbar(im, ax=ax[1], label='model call rate - true active rate (external members; red = over-calls)')
                ax[1].set_title('top clusters by n_external x |mismatch|, per model (default call)', fontsize=8)
            fig.tight_layout(); fig.savefig(f"{OUT}/cluster_first/cluster_first_{nek}.png", dpi=130); plt.close(fig)
            # grid of top mismatch clusters
            items = []
            for _, r_ in top.head(4).iterrows():
                g = pool[pool.cl == int(r_.cluster)]; I = info['external']
                sel = []
                for sub_, k_ in (('train', 2), ('holdout', 1)):
                    s_ = g[g.subset == sub_]; sel += list(s_.sort_values('label', ascending=False).head(k_).index)
                e = g[g.subset == 'external'].copy(); e['calls'] = [I['rules']['default'][I['pos'][c]].sum() for c in e.compound_id]; e['wrong'] = np.where(e.label == 1, 12 - e.calls, e.calls); sel += list(e.sort_values('wrong', ascending=False).head(3).index)
                for i in sel:
                    r2 = pool.loc[i]; ex_ = r2.subset == 'external'; val = f"{own} pIC50 {raw.loc[r2.compound_id, f'{own}_mean_pIC50']:.2f}{'<' if raw.loc[r2.compound_id, f'{own}_relation'] == '<' else ''}" if ex_ else f"{dd.loc[r2.compound_id, vcol]:.0f}% {vcol[4:]}"
                    extra = f"\ncalls {int(I['rules']['default'][I['pos'][r2.compound_id]].sum())}/12" if ex_ else ''
                    items.append((r2.base_rdkit_smiles, f"c{int(r_.cluster)} {r2.subset}: {r2.compound_id}\n{'ACTIVE' if r2.label else 'inactive'}, {val}{extra}"))
                while len(items) % 6: items.append(('C', ''))
            if items:
                opts = rdMolDraw2D.MolDrawOptions(); opts.legendFontSize = 14; Draw.MolsToGridImage([Chem.MolFromSmiles(s) for s, _ in items], molsPerRow=6, subImgSize=(300, 260), legends=[l for _, l in items], drawOptions=opts).save(f"{OUT}/cluster_first/cluster_first_{nek}_top_mismatch_clusters.png")
        n_pool_ex = (pool.subset == 'external').sum(); R2 = R[R.n_orig >= 1]
        summaries.append(dict(dataset=nek, variant=vname, n_clusters_total=int(pd.Series(labels).nunique()), n_clusters_with_external=len(R), n_clusters_with_external_and_orig=len(R2), external_compounds_in_clusters_with_orig=int(R2.n_external.sum()), n_external=int(n_pool_ex),
                              clusters_label_shift_p05=int((R2.label_shift_fisher_p < 0.05).sum()), clusters_label_shift_ge0p3=int((R2.active_rate_shift_ext_minus_orig.abs() >= 0.3).sum()), **{f"class_{k[:1]}": int(R.mismatch_class.str.startswith(k).sum()) for k in ('a:', 'b:', 'c:')}, class_none=int(R.mismatch_class.str.startswith('no mismatch').sum()), class_na=int(R.mismatch_class.str.startswith('n/a').sum())))
AC = pd.concat(all_clusters); AC.to_csv(f"{OUT}/tables/cluster_first_combined.csv", index=False); S = pd.DataFrame(summaries); S.to_csv(f"{OUT}/tables/cluster_first_summary_by_dataset_variant.csv", index=False); CN = pd.DataFrame(concs); CN.to_csv(f"{OUT}/tables/cluster_first_error_concentration.csv", index=False)
pd.set_option('display.width', 300); pd.set_option('display.max_columns', 30)
print(S.to_string(index=False)); print(); print(CN.round(3).to_string(index=False))
