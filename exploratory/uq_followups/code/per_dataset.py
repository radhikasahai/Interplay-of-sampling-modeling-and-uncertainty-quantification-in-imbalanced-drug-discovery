import pandas as pd, numpy as np
from pathlib import Path
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
_OUT = _HERE / 'outputs'
_OUT.mkdir(exist_ok=True)

# Predictions are read straight from the repo's paper_results/ folder (repo root is three levels up
# from this file: exploratory/uq_followups/code/). Numbers in ../README.md were produced from the
# paper_results at main commit 5488adf; rerun after paper_results changes (e.g. the inhibition retrain).
PRED_DIR = Path(__file__).resolve().parents[3] / 'paper_results'

def load(s):
    out = []
    for m in ['RF', 'GP']:
        d = pd.read_csv(PRED_DIR / f'all_{m}_prod_{s}_preds.csv')
        if m == 'GP':
            d['model'] = d['model'] + '_GP'
            d = d[d.model.str.contains('GP_M')]
        out.append(d)
    d = pd.concat(out)
    d = d[d.feat_type == 'MFP']
    d['m'] = [x.replace(y, '').strip('_').replace('MFP_', '') for x, y in zip(d.model, d.NEK)]
    return d

def auc(err, u):
    err = np.asarray(err); u = np.asarray(u)
    n1 = err.sum(); n0 = len(err) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = pd.Series(u).rank().values
    return (r[err == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

if __name__ == '__main__':
    rows = []
    for s in ['holdout', 'external']:
        d = load(s)
        for (nek, m), g in d.groupby(['NEK', 'm']):
            for lab, gg in [('all', g), ('active', g[g.true_label == 1])]:
                err = (gg.prediction != gg.true_label).astype(int)
                rows.append(dict(set=s, NEK=nek, model=m, sub=lab, n=len(gg), n_err=int(err.sum()),
                                 ed=auc(err, gg.pred_prob_std_class1)))
    r = pd.DataFrame(rows)
    r['cell'] = r.ed.round(2).astype(str) + ' (' + r.n_err.astype(str) + '/' + r.n.astype(str) + ')'
    r.to_csv(_OUT / 'ed_per_dataset.csv', index=False)
    bal = {'UNDER_RF', 'UNDER_GP_M_GP', 'ORIG_BRF', 'ORIG_BRF_W'}
    r['grp'] = np.where(r.model.isin(bal), 'balanced', 'orig/smote')
    for s in ['holdout', 'external']:
        print('\n==', s, 'active only')
        print(r[(r.set == s) & (r['sub'] == 'active')].pivot(index='NEK', columns='model', values='cell').T.to_string())
    g = r.groupby(['set', 'sub', 'NEK', 'grp']).ed.mean().unstack('grp').round(2)
    g['balanced_minus_orig'] = (g['balanced'] - g['orig/smote']).round(2)
    print(g.to_string())
