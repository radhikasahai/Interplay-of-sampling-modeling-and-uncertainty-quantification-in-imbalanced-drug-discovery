from pathlib import Path as _Path
REPO = str(_Path(__file__).resolve().parents[2])   # repo root
MC = str(_Path(__file__).resolve().parents[0])     # exploratory/missed_compounds
for _d in ('tables', 'clustermaps_mfp', 'clustermaps_p', 'clustermaps_thr', 'grids', 'umap_fp/consistent_fn', 'umap_fp/fp_scaffold_analysis', 'moe_vs_mfp', 'cluster_first', 'grids_mfp', 'clustermaps_nek5_ext_marked18', 'heatmaps'):
    _Path(MC, _d).mkdir(parents=True, exist_ok=True)
import pandas as pd
from collections import Counter
OUT = f"{MC}"
M = pd.read_csv(f"{OUT}/tables/thresholded_metrics_mfp12_all_regimes.csv"); PK = pd.read_csv(f"{OUT}/tables/picks_all_regimes.csv")
METRICS = ['ROC_AUC', 'AP', 'recall', 'precision', 'specificity', 'F1', 'MCC', 'balanced_accuracy', 'kappa']
NEKS = ['NEK2_binding', 'NEK2_inhibition', 'NEK3_binding', 'NEK5_binding', 'NEK9_binding', 'NEK9_inhibition']
LAB = {'default_0.5': '0.5 default', 'MCC_threshold': 'MCC threshold', 'BA_threshold': 'BA threshold'}
csv_rows, md = [], ["Holdout picks under each decision rule. Counting rule for the summary rows: every listed pick (tied ones included) counts once; RF-family = RF, RF_W, BRF, BRF_W (BRF/BRF_W are listed separately in brackets and counted as UNDER for strategy); degenerate cells are n/a. Cell = pick (in tie order) and the metric(s) under which it is top (or tied top; ties get the lowest rank) among the 12 MFP models on that dataset's holdout set, computed with that same decision rule (0.5 calls, or the stored k-fold MCC / balanced-accuracy threshold applied to holdout). 'top in none' gives the pick's best metric rank.\n"]
for reg, name in LAB.items():
    sub = M[(M.regime == reg) & (M.set == 'holdout')]; pk = PK[(PK.regime == reg) & (PK.set == 'holdout')]
    rows, cnt, npicks = {}, Counter(), 0
    for nek in NEKS:
        g_all = pk[pk.NEK == nek].sort_values(['tier'], kind='stable')
        if g_all.empty:
            rows.setdefault('pick 1', {})[nek] = 'degenerate (all models)'; continue
        for slot, (_, rr) in enumerate(g_all.iterrows(), 1):
            m = rr.model; r = sub[(sub.NEK == nek) & (sub.model == m)].iloc[0]; top = [k for k in METRICS if r[f'rank_{k}'] == 1]; npicks += 1; cnt.update(top)
            tie = f"[tier {int(rr.tier)}" + (', tied' if rr.tied_n > 1 else '') + ']'
            txt = f"{m} {tie}: top in {', '.join(top)}" if top else f"{m} {tie}: top in none (best rank {int(min(r[f'rank_{k}'] for k in METRICS))} in {min(METRICS, key=lambda k: r[f'rank_{k}'])})"
            rows.setdefault(f'pick {slot}', {})[nek] = txt
    T = pd.DataFrame(rows).T.reindex(columns=NEKS).fillna('')
    best = cnt.most_common(); topc = best[0][1]; summ = '; '.join(f"{k} ({v}/{npicks} picks)" for k, v in best[:3])
    def fam_txt(ms):
        if not ms: return 'n/a'
        gp = Counter(m.split('-')[0] for m in ms if m.startswith('GP')); rf = Counter(m.split('-')[0] for m in ms if not m.startswith('GP'))
        parts = []
        if gp: parts.append(f"GP {sum(gp.values())} (" + ', '.join(f"{k} {v}" for k, v in gp.most_common()) + ')')
        if rf: parts.append(f"RF-family {sum(rf.values())} (" + ', '.join(f"{k} {v}" for k, v in rf.most_common()) + ')')
        return '; '.join(parts)
    def str_txt(ms):
        if not ms: return 'n/a'
        st = Counter(m.split('-')[2] for m in ms); return ', '.join(f"{k} {st[k]}" for k in ('ORIG', 'UNDER', 'SMOTE') if st[k])
    cols_ms = {nek: list(pk[pk.NEK == nek].model) for nek in NEKS}; allms = [m for v in cols_ms.values() for m in v]
    T['all datasets'] = ''
    T.loc['model family of picks'] = [fam_txt(cols_ms[n]) for n in NEKS] + [fam_txt(allms)]
    T.loc['strategy of picks'] = [str_txt(cols_ms[n]) for n in NEKS] + [str_txt(allms)]
    T.loc['most often selecting metric (across all picks in block)'] = [summ] + [''] * len(NEKS)
    for lab, r in T.iterrows(): csv_rows.append({'pick_set': name, 'pick_rank': lab, **r.to_dict()})
    md.append(f"\n### {name}\n\n| pick | " + ' | '.join(NEKS + ['all datasets']) + " |\n|---|" + '---|' * (len(NEKS) + 1))
    for lab, r in T.iterrows(): md.append(f"| {lab} | " + ' | '.join(str(r[n]) for n in NEKS + ['all datasets']) + ' |')
pd.DataFrame(csv_rows).to_csv(f"{OUT}/tables/picks_selected_by_metric_holdout_all_thresholds.csv", index=False)
open(f"{OUT}/tables/picks_selected_by_metric_holdout_all_thresholds.md", 'w').write('\n'.join(md) + '\n')
print('\n'.join(md))
