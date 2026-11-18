"""Does similarity to the nearest TRAINING ACTIVE predict the model's call?

For every holdout and external compound: Tanimoto similarity (1 - Jaccard distance on the MFP bits) to the nearest active in
the model's own training set. AUROC of that similarity against the model's predicted class (1 = predicted active):
  all        every compound
  actives    true actives only (predicted active = TP, predicted inactive = FN)
  inactives  true inactives only (predicted active = FP, predicted inactive = TN)
A value near 1 means the call is almost a nearest-active similarity rule. Not an uncertainty analysis.
Output: outputs/nearest_active_similarity.csv (per dataset x model x set) and a summary printed.
"""
from sklearn.metrics import pairwise_distances

from common import *  # noqa: F401,F403

preds = {s: load_preds(s) for s in ['holdout', 'external']}
rows = []
for nek in NEKS:
    ext = pd.read_csv(REPO / f'datasets/0_external/{nek}_MFP_external.csv')
    for samp in STRATEGIES:
        d = pd.read_csv(REPO / f'datasets/{samp}/{nek}_MFP_{samp}.csv')
        tr = d[d.subset == 'train']
        act_X = features(tr[tr.active == 1]).astype(bool)
        for split, q in [('holdout', d[d.subset == 'test']), ('external', ext)]:
            sim = pd.Series(1 - pairwise_distances(features(q).astype(bool), act_X, metric='jaccard').min(axis=1),
                            index=q.compound_id.to_numpy())
            p = preds[split]
            for model in [m for m in KEEP if m.startswith(samp + ' ')]:
                g = p[(p.NEK == nek) & (p.model == model)]
                s = sim.reindex(g.compound_id).to_numpy()
                call = (g.prediction == 1).to_numpy()
                t = g.true_label.to_numpy()
                rows.append(dict(NEK=nek, model=model, set=split, n=len(g), n_pred_pos=int(call.sum()),
                                 auc_all=auc(call, s), auc_actives=auc(call[t == 1], s[t == 1]),
                                 auc_inactives=auc(call[t == 0], s[t == 0])))
r = pd.DataFrame(rows)
r.round(4).to_csv(OUT / 'nearest_active_similarity.csv', index=False)
pd.set_option('display.width', 200)
print(r.groupby(['set', 'model'])[['auc_all', 'auc_actives', 'auc_inactives']].mean().round(2).reindex(KEEP, level=1).to_string())
print('mean over cells:', r[['auc_all', 'auc_actives', 'auc_inactives']].mean().round(3).to_dict())
