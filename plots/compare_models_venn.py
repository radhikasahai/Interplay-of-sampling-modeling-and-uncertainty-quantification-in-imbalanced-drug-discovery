"""Do the best RF and GP models classify the same compounds as positive?

For MFP models, using a SEPARATE best RF and best GP for each NEK (chosen from
the k-fold out-of-fold balanced accuracy, see model_agreement_utils.py):

  1. Venn diagrams per NEK and split: compounds predicted positive by that
     NEK's best RF, its best GP, and the true actives. Positive =
     `prediction_cv`, i.e. the CV-selected threshold.
  2. Agreement statistics for each NEK's best pair.
  3. Pairwise Jaccard / Spearman for every prod config (RF variants and GP
     variants), to ask whether similarly performing models learn the same thing.

Run from the repo root:  .venv/bin/python plots/compare_models_venn.py
Writes to plots/model_agreement/.
"""
import itertools
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from model_agreement_utils import KEY, NEKS, SPLITS, best_configs_per_nek, load_preds, wide

OUT = "plots/model_agreement"
os.makedirs(OUT, exist_ok=True)

preds = load_preds()
best, _ = best_configs_per_nek(preds)
pos, score = wide(preds, 'prediction_cv'), wide(preds, 'pred_prob_class1')
truth = preds.drop_duplicates(KEY).set_index(KEY)['true_label']
prod_configs = set(preds.config)

# ---------------------------------------------------------------- Venn diagrams
CENTERS = [(-0.55, 0.30), (0.55, 0.30), (0.0, -0.65)]
COLORS = ['#3b78b5', '#e08a1e', '#4c9a58']
POS = {'A': (-1.05, 0.62), 'B': (1.05, 0.62), 'C': (0.0, -1.38), 'AB': (0.0, 0.80),
       'AC': (-0.62, -0.42), 'BC': (0.62, -0.42), 'ABC': (0.0, 0.05)}


def regions(a, b, c):
    return {'A': len(a - b - c), 'B': len(b - a - c), 'C': len(c - a - b),
            'AB': len((a & b) - c), 'AC': len((a & c) - b), 'BC': len((b & c) - a),
            'ABC': len(a & b & c)}


def draw_venn(ax, a, b, c, title, rf_name, gp_name):
    for (x, y), col in zip(CENTERS, COLORS):
        ax.add_patch(plt.Circle((x, y), 1.0, color=col, alpha=0.30, lw=0))
        ax.add_patch(plt.Circle((x, y), 1.0, fill=False, ec=col, lw=1.5))
    for k, v in regions(a, b, c).items():
        ax.text(*POS[k], str(v), ha='center', va='center', fontsize=10,
                fontweight='bold' if k == 'ABC' else None)
    ax.text(-1.45, 1.38, f'RF\n{rf_name}', color=COLORS[0], fontsize=7.5, ha='center')
    ax.text(1.45, 1.38, f'GP\n{gp_name}', color=COLORS[1], fontsize=7.5, ha='center')
    ax.text(1.35, -1.55, 'true\nactives', color=COLORS[2], fontsize=7.5, ha='center')
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-2.1, 1.9)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(title, fontsize=9)


def sets_for(nek, split):
    rfc, gpc = best['RF'][nek], best['GP'][nek]
    m = (pos.index.get_level_values('NEK') == nek) & (pos.index.get_level_values('split') == split)
    ids = pos.index[m].get_level_values('compound_id')
    a = set(ids[pos.loc[m, rfc].values == 1])
    b = set(ids[pos.loc[m, gpc].values == 1])
    c = set(ids[truth.loc[pos.index[m]].values == 1])
    return a, b, c, len(ids), rfc, gpc


rows = NEKS + ['all NEKs pooled']
fig, axes = plt.subplots(len(rows), 2, figsize=(8.6, 3.5 * len(rows)))
agree = []
for i, nek in enumerate(rows):
    for j, split in enumerate(SPLITS):
        if nek == 'all NEKs pooled':
            parts = [sets_for(n, split) for n in NEKS]
            tag = lambda n, s: {(n, x) for x in s}
            a, b, c = (set().union(*[tag(n, p[k]) for n, p in zip(NEKS, parts)]) for k in range(3))
            n_cmp, rfc, gpc = sum(p[3] for p in parts), 'best per NEK', 'best per NEK'
        else:
            a, b, c, n_cmp, rfc, gpc = sets_for(nek, split)
        draw_venn(axes[i, j], a, b, c, f"{nek} - {split} (n={n_cmp})", rfc, gpc)
        tp_a, tp_b, fp_a, fp_b = a & c, b & c, a - c, b - c
        jac = lambda x, y: len(x & y) / max(len(x | y), 1)
        rec = dict(NEK=nek, split=split, RF=rfc, GP=gpc, n=n_cmp, actives=len(c),
                   RF_pos=len(a), GP_pos=len(b), jaccard_positives=jac(a, b),
                   RF_TP=len(tp_a), GP_TP=len(tp_b), jaccard_TP=jac(tp_a, tp_b),
                   RF_FP=len(fp_a), GP_FP=len(fp_b), jaccard_FP=jac(fp_a, fp_b),
                   actives_missed_by_both=len(c - a - b), spearman_scores=np.nan)
        if nek != 'all NEKs pooled':
            m = (score.index.get_level_values('NEK') == nek) & (score.index.get_level_values('split') == split)
            rec['spearman_scores'] = spearmanr(score.loc[m, rfc], score.loc[m, gpc])[0]
        agree.append(rec)
fig.suptitle("Predicted positives at the CV threshold (MFP): best RF vs best GP per NEK vs true actives",
             fontsize=11, y=0.995)
fig.tight_layout()
fig.savefig(f"{OUT}/venn_best_RF_vs_best_GP.png", dpi=130)
plt.close(fig)
agree = pd.DataFrame(agree)
agree.to_csv(f"{OUT}/agreement_best_RF_vs_best_GP.csv", index=False)
pd.set_option('display.width', 250)
print(agree.round(3).to_string(index=False), "\n")

# ----------------------------------------------- all-config pairwise agreement
order = [c for c in ['RF-ORIG', 'RF_W-ORIG', 'BRF-ORIG', 'BRF_W-ORIG', 'RF-SMOTE', 'RF-UNDER',
                     'GP_M-ORIG', 'GP_M-SMOTE', 'GP_M-UNDER'] if c in prod_configs]


def pairwise(split):
    J = pd.DataFrame(index=order, columns=order, dtype=float)
    S = pd.DataFrame(index=order, columns=order, dtype=float)
    for x, y in itertools.product(order, order):
        js, ss = [], []
        for nek in NEKS:
            m = (pos.index.get_level_values('NEK') == nek) & (pos.index.get_level_values('split') == split)
            a, b = pos.loc[m, x] == 1, pos.loc[m, y] == 1
            js.append((a & b).sum() / max((a | b).sum(), 1))
            ss.append(spearmanr(score.loc[m, x], score.loc[m, y])[0])
        J.loc[x, y], S.loc[x, y] = np.mean(js), np.mean(ss)
    return J, S


fig, axes = plt.subplots(2, 2, figsize=(13, 11))
for j, split in enumerate(SPLITS):
    J, S = pairwise(split)
    J.to_csv(f"{OUT}/pairwise_jaccard_positives_{split}.csv")
    S.to_csv(f"{OUT}/pairwise_spearman_scores_{split}.csv")
    for i, (M, name, vmin) in enumerate([(J, 'Jaccard of predicted positives', 0.0),
                                         (S, 'Spearman correlation of scores', 0.4)]):
        ax = axes[i, j]
        im = ax.imshow(M.values.astype(float), vmin=vmin, vmax=1, cmap='viridis')
        ax.set_xticks(range(len(order)), order, rotation=45, ha='right', fontsize=8)
        ax.set_yticks(range(len(order)), order, fontsize=8)
        for (r, c), v in np.ndenumerate(M.values.astype(float)):
            ax.text(c, r, f"{v:.2f}", ha='center', va='center', fontsize=7,
                    color='white' if v < (vmin + 1) / 2 else 'black')
        ax.set_title(f"{name} - {split}\n(mean over the 6 NEKs)", fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046)
fig.tight_layout()
fig.savefig(f"{OUT}/pairwise_agreement_all_configs.png", dpi=130)
print(f"wrote figures and tables to {OUT}/")
