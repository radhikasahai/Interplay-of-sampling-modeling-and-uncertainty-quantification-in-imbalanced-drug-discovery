"""Which holdout metric selects Amanda's picks? Ranks the 12 MFP prod models per dataset on holdout (and external) metrics."""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from common_p import *

PICKS = {  # tiers in her order; models within a tier are 'tied'
    'NEK2_binding': [['GP_RBF-MFP-UNDER', 'GP_M-MFP-UNDER']],
    'NEK2_inhibition': [['BRF-MFP-UNDER', 'RF_W-MFP-ORIG'], ['RF-MFP-SMOTE']],
    'NEK3_binding': [['BRF-MFP-UNDER'], ['GP_M-MFP-UNDER', 'RF-MFP-UNDER']],  # corrected by Amanda: BRF is #1, GP_M/RF UNDER tied second
    'NEK5_binding': [['BRF-MFP-UNDER', 'RF-MFP-SMOTE', 'RF_W-MFP-ORIG']],
    'NEK9_binding': [['BRF_W-MFP-UNDER', 'GP_M-MFP-UNDER', 'RF-MFP-SMOTE']],
    'NEK9_inhibition': [['GP_M-MFP-SMOTE', 'RF-MFP-ORIG', 'BRF-MFP-UNDER']]}
NEKS = ['NEK2_binding', 'NEK2_inhibition', 'NEK3_binding', 'NEK5_binding', 'NEK9_binding', 'NEK9_inhibition']
METRICS = ['ROC_AUC', 'average_precision', 'recall', 'precision', 'specificity', 'f1', 'MCC', 'balanced_accuracy', 'kappa']

def metrics(st):
    d = pd.concat([pd.read_csv(f"{CORE}/paper_results/all_{f}_prod_{st}_results.csv") for f in ('RF', 'GP')])
    d = d[d.feat_type == 'MFP'].copy()
    d['m'] = [mname(a, b, c) for a, b, c in zip(d.model_spec, d.feat_type, d.strategy)]
    n = d.TN + d.FP + d.FN + d.TP; po = (d.TP + d.TN) / n
    pe = ((d.TP + d.FP) * (d.TP + d.FN) + (d.TN + d.FN) * (d.TN + d.FP)) / n ** 2
    d['kappa'] = (po - pe) / (1 - pe)
    return d.set_index(['NEK', 'm'])[METRICS]

rows, rk = [], []
for st in ('holdout', 'external'):
    M = metrics(st)
    for nek in NEKS:
        t = M.loc[nek]; r = t.rank(ascending=False, method='min').astype(int)
        for m in t.index:
            rk.append(dict(set=st, NEK=nek, model=m, **{f"{k}": t.loc[m, k] for k in METRICS}, **{f"rank_{k}": r.loc[m, k] for k in METRICS}))
R = pd.DataFrame(rk); R.to_csv(f"{OUT}/tables/picks_metrics_ranks_all_models.csv", index=False)

# picks x datasets table (holdout): metrics under which the model is top / tied top; ranks listed
def cell(nek, model, st='holdout'):
    r = R[(R.set == st) & (R.NEK == nek) & (R.model == model)].iloc[0]
    top = [k for k in METRICS if r[f'rank_{k}'] == 1]
    return f"{model}: top in {', '.join(top) if top else 'none'}"
lab = ['#1 (tied) ', '#2', '#3']
tab = {}
for nek in NEKS:
    for ti, tier in enumerate(PICKS[nek]):
        for j, m in enumerate(tier):
            tab.setdefault((f"pick tier {ti+1}" + (' (tied)' if len(tier) > 1 else ''), j), {})[nek] = cell(nek, m)
T = pd.DataFrame(tab).T.fillna('')
T.index = [f"{a} #{b+1}" for a, b in T.index]; T.to_csv(f"{OUT}/tables/picks_selected_by_metric_holdout.csv")
with open(f"{OUT}/tables/picks_selected_by_metric_holdout.md", 'w') as f:
    Tm = T.reset_index().rename(columns={'index': 'pick'})
    f.write('| ' + ' | '.join(Tm.columns) + ' |\n|' + '---|' * len(Tm.columns) + '\n')
    for _, r in Tm.iterrows(): f.write('| ' + ' | '.join(str(v) for v in r.values) + ' |\n')

# which metric reproduces the picks? top-k overlap and mean rank of picks, holdout and external
rep = []
for st in ('holdout', 'external'):
    for nek in NEKS:
        picks = [m for tier in PICKS[nek] for m in tier]; k = len(picks)
        sub = R[(R.set == st) & (R.NEK == nek)]
        for mt in METRICS:
            rr = sub.set_index('model')[f'rank_{mt}']
            rep.append(dict(set=st, NEK=nek, metric=mt, n_picks=k, mean_rank_of_picks=rr.loc[picks].mean(), worst_rank_of_picks=rr.loc[picks].max(),
                            picks_in_top_k=int((rr.loc[picks] <= k).sum()), models_outside_picks_ranked_above_worst_pick=int((rr.drop(picks) < rr.loc[picks].max()).sum()),
                            best_ranked_nonpick=int(rr.drop(picks).min())))
REP = pd.DataFrame(rep); REP.to_csv(f"{OUT}/tables/picks_metric_agreement.csv", index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 120)
print(T.to_string())
for st in ('holdout', 'external'):
    print(st); print(REP[REP.set == st].pivot(index='metric', columns='NEK', values='mean_rank_of_picks').round(1).assign(avg=lambda x: x.mean(axis=1).round(2)).to_string())
    print(REP[REP.set == st].pivot(index='metric', columns='NEK', values='picks_in_top_k').assign(of=lambda x: 'k=' + ','.join(str(len(sum(PICKS[n], []))) for n in NEKS)).to_string())
# external ranks of her holdout picks
ex = []
for nek in NEKS:
    for m in sum(PICKS[nek], []):
        r = R[(R.set == 'external') & (R.NEK == nek) & (R.model == m)].iloc[0]
        ex.append(dict(NEK=nek, model=m, **{f"ext_rank_{k}": int(r[f'rank_{k}']) for k in METRICS}, ext_recall=r.recall, ext_precision=r.precision))
EX = pd.DataFrame(ex); EX.to_csv(f"{OUT}/tables/picks_external_ranks.csv", index=False); print(EX.round(2).to_string(index=False))
