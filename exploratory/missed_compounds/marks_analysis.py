"""Do Butina marks (cluster with >=2 true actives in the evaluated set, 0.4) relate to active calls / p? Includes similarity confound checks."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression, LinearRegression
from common_p import *

C, Pw, MODELS = load()
D = C.reset_index()[['NEK', 'set', 'compound_id', 'true_label', 'cluster_0.4', 'cl_size_0.4', 'cl_n_active_0.4', 'cl_n_train_active_0.4', 'nn_train_active_sim']].copy()
cnt = D[(D.true_label == 1) & (D['cluster_0.4'] >= 0)].groupby(['NEK', 'set', 'cluster_0.4']).size().rename('n_set_actives_in_cluster')
D = D.join(cnt, on=['NEK', 'set', 'cluster_0.4']); D['n_set_actives_in_cluster'] = D.n_set_actives_in_cluster.fillna(0)
D['marked'] = ((D['cluster_0.4'] >= 0) & (D.n_set_actives_in_cluster >= 2)).astype(int)
D['train_marked'] = (D['cl_n_train_active_0.4'] >= 1).astype(int)     # label-free on the evaluated set
D = D.set_index(['NEK', 'set', 'compound_id'])
CALL = C[MODELS]; strat = {m: m.split('-')[2] for m in MODELS}

# (5) what do marks mark?
comp = []
for (nek, st), g in D.groupby(level=['NEK', 'set']):
    mk = g[g.marked == 1]; ncl = mk['cluster_0.4'].nunique()
    cl = mk.groupby('cluster_0.4').agg(set_members=('true_label', 'size'), set_actives=('true_label', 'sum'), full_size=('cl_size_0.4', 'first'), full_actives=('cl_n_active_0.4', 'first'))
    comp.append(dict(NEK=nek, set=st, n_compounds=len(g), n_actives=int(g.true_label.sum()), n_marked_clusters=ncl, marked_compounds=len(mk),
                     frac_actives_in_marked=mk.true_label.sum() / max(g.true_label.sum(), 1), frac_inactives_in_marked=(mk.true_label == 0).sum() / max((g.true_label == 0).sum(), 1),
                     frac_marked_members_active_in_set=mk.true_label.mean() if len(mk) else np.nan, marked_clusters_with_set_inactives=int((cl.set_members > cl.set_actives).sum()),
                     median_full_cluster_active_frac=float((cl.full_actives / cl.full_size).median()) if ncl else np.nan,
                     marked_clusters_with_any_inactive_in_full_dataset=int((cl.full_actives < cl.full_size).sum())))
COMP = pd.DataFrame(comp); COMP.to_csv(f"{OUT}/tables/marks_what_they_mark.csv", index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30); print(COMP.round(2).to_string(index=False))

# (1)(2) call rate / mean p, marked vs unmarked, per model x dataset x set x class
rows = []
for (nek, st), g in D.groupby(level=['NEK', 'set']):
    idx = g.index; calls = CALL.loc[idx]; ps = Pw.loc[idx]
    for cls in (1, 0):
        for mk in (1, 0):
            s = (g.true_label == cls) & (g.marked == mk)
            for m in MODELS:
                rows.append(dict(NEK=nek, set=st, model=m, strategy=strat[m], true_label=cls, marked=mk, n=int(s.sum()), n_called=int(calls.loc[s.values, m].sum()), mean_p=ps.loc[s.values, m].mean() if s.any() else np.nan))
L = pd.DataFrame(rows); L['call_rate'] = L.n_called / L.n.replace(0, np.nan); L.to_csv(f"{OUT}/tables/marks_call_rate_by_model_dataset.csv", index=False)
def pooled(by):
    a = L.groupby(by + ['true_label', 'marked'])[['n', 'n_called']].sum(); a['call_rate'] = a.n_called / a.n
    mp = L.assign(w=L.n * L.mean_p).groupby(by + ['true_label', 'marked']).apply(lambda x: x.w.sum() / x.n.sum()).rename('mean_p'); return a.join(mp).reset_index()
PM = pooled(['set', 'model']); PM.to_csv(f"{OUT}/tables/marks_pooled_by_model.csv", index=False)
PS = pooled(['set', 'strategy']); PS.to_csv(f"{OUT}/tables/marks_pooled_by_strategy.csv", index=False)
print(PS.pivot_table(index=['set', 'strategy', 'true_label'], columns='marked', values=['call_rate', 'mean_p', 'n']).round(3).to_string())

# (3) AUROC of p for marked (within class) and Spearman of p vs similarity / n train actives (within class), per model x dataset x set
rs = []
for (nek, st), g in D.groupby(level=['NEK', 'set']):
    ps = Pw.loc[g.index]
    for cls in (1, 0):
        s = (g.true_label == cls).values; gg = g[s]; pp = ps[s]
        for m in MODELS:
            r = dict(NEK=nek, set=st, model=m, strategy=strat[m], true_label=cls, n=int(s.sum()), n_marked=int(gg.marked.sum()))
            if 3 <= gg.marked.sum() <= len(gg) - 3 and pp[m].nunique() > 1: r['auc_p_for_marked'] = roc_auc_score(gg.marked, pp[m])
            if pp[m].nunique() > 1:
                r['rho_p_vs_nn_train_active_sim'] = spearmanr(pp[m], gg.nn_train_active_sim)[0]
                r['rho_p_vs_n_train_active_in_cluster'] = spearmanr(pp[m], gg['cl_n_train_active_0.4'])[0]
            rs.append(r)
RS = pd.DataFrame(rs); RS.to_csv(f"{OUT}/tables/marks_auc_spearman_per_model_dataset.csv", index=False)
SS = RS.groupby(['set', 'strategy', 'true_label'])[['auc_p_for_marked', 'rho_p_vs_nn_train_active_sim', 'rho_p_vs_n_train_active_in_cluster']].median().round(3)
SS.to_csv(f"{OUT}/tables/marks_auc_spearman_median_by_strategy.csv"); print(SS.to_string())
RS.groupby(['set', 'model', 'true_label'])[['auc_p_for_marked', 'rho_p_vs_nn_train_active_sim', 'rho_p_vs_n_train_active_in_cluster']].median().round(3).to_csv(f"{OUT}/tables/marks_auc_spearman_median_by_model.csv")

# (4) confound: marked vs similarity. Stratify by similarity bin; regression pooled over datasets within set.
bins = [0, .3, .45, .6, .8, 1.01]; D['sim_bin'] = pd.cut(D.nn_train_active_sim, bins, right=False)
sb = []
for st in ('holdout', 'external'):
    for strg in STRAT_ORDER:
        ms = [m for m in MODELS if strat[m] == strg]
        for cls in (1, 0):
            for b, g in D[(D.index.get_level_values('set') == st) & (D.true_label == cls)].groupby('sim_bin', observed=True):
                for mk in (1, 0):
                    s = g[g.marked == mk]
                    if len(s): sb.append(dict(set=st, strategy=strg, true_label=cls, sim_bin=str(b), marked=mk, n_compounds=len(s), call_rate=float(CALL.loc[s.index, ms].values.mean())))
SB = pd.DataFrame(sb); SB.to_csv(f"{OUT}/tables/marks_stratified_by_similarity.csv", index=False)
print(SB.pivot_table(index=['set', 'strategy', 'true_label', 'sim_bin'], columns='marked', values='call_rate').round(3).to_string())
reg = []
logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
for st in ('holdout', 'external'):
    g = D[D.index.get_level_values('set') == st]; nekd = pd.get_dummies(g.index.get_level_values('NEK'), drop_first=True).values.astype(float)
    sim = ((g.nn_train_active_sim - g.nn_train_active_sim.mean()) / g.nn_train_active_sim.std()).values
    for m in MODELS:
        y = CALL.loc[g.index, m].values; pv = Pw.loc[g.index, m].values
        for label, X in (('marked only', np.c_[g.marked, g.true_label, nekd]), ('marked + similarity', np.c_[g.marked, g.true_label, sim, nekd]), ('similarity only', np.c_[sim, g.true_label, nekd])):
            r = dict(set=st, model=m, strategy=strat[m], spec=label)
            lin = LinearRegression().fit(X, logit(pv)); r['beta_logit_p'] = lin.coef_[0]
            if y.sum() >= 5:
                lg = LogisticRegression(C=1e4, max_iter=2000).fit(X, y); r['logit_coef_call'] = lg.coef_[0][0]
            reg.append(r)
REG = pd.DataFrame(reg); REG.to_csv(f"{OUT}/tables/marks_regression_per_model.csv", index=False)
print("coef on FIRST term (marked, or similarity for 'similarity only'); median over models per strategy")
print(REG.groupby(['set', 'strategy', 'spec'])[['beta_logit_p', 'logit_coef_call']].median().round(2).to_string())

# plot: call rate marked vs unmarked by strategy
fig, ax = plt.subplots(2, 2, figsize=(9, 6), sharey=True)
for i, cls in enumerate((1, 0)):
    for j, st in enumerate(('holdout', 'external')):
        t = PS[(PS.set == st) & (PS.true_label == cls)].pivot(index='strategy', columns='marked', values='call_rate').reindex(STRAT_ORDER)
        x = np.arange(3); a = ax[i, j]
        a.bar(x - .2, t[0], .4, color='#bbbbbb', label='not in marked cluster'); a.bar(x + .2, t[1], .4, color='#e07b00', label='in marked cluster (>=2 actives)')
        a.set_xticks(x); a.set_xticklabels(STRAT_ORDER); a.set_title(f"{st}: true {'actives' if cls else 'inactives'}", fontsize=9)
        if j == 0: a.set_ylabel('fraction called active (pooled over models, datasets)')
ax[0, 0].legend(fontsize=7); fig.tight_layout(); fig.savefig(f"{OUT}/tables/marks_call_rate_by_strategy.png", dpi=130)
