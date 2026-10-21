"""Forest plots of every thresholded metric with 95% CIs, from plots/threshold_ci_analysis.py's tables.

Rows = holdout / external, columns = MCC, balanced accuracy, recall, specificity, precision; each model shows the
0.5, balanced-accuracy-CV and MCC-CV thresholds. Run threshold_ci_analysis.py first.

Run from the repo root:  .venv/bin/python plots/threshold_ci_forest_all_metrics.py
"""
import matplotlib.pyplot as plt
import pandas as pd

OUT = "plots/model_agreement"
SPLITS = ['holdout', 'external']
THR = [('0.5', '#9aa0a6'), ('balanced accuracy', '#3b78b5'), ('MCC', '#e08a1e')]
METRICS = [('MCC', 'MCC'), ('balanced_accuracy', 'balanced accuracy'), ('recall', 'recall'),
           ('specificity', 'specificity'), ('precision', 'precision')]

tabs = {s: pd.read_csv(f"{OUT}/threshold_ci_{s}.csv") for s in SPLITS}
both = pd.concat(tabs.values())
order = both[both.threshold == 'MCC'].groupby('config').MCC.mean().sort_values().index.tolist()
order += [c for c in both.config.unique() if c not in order]

fig, axes = plt.subplots(len(SPLITS), len(METRICS), figsize=(4.3 * len(METRICS), 0.32 * len(order) * len(SPLITS) + 2.5), sharey=True, sharex='col')
for i, split in enumerate(SPLITS):
    t = tabs[split]
    for j, (m, mname) in enumerate(METRICS):
        ax = axes[i, j]
        for y, c in enumerate(order):
            for k, (lab, col) in enumerate(THR):
                r = t[(t.config == c) & (t.threshold == lab)]
                if r.empty or pd.isna(r[m].iloc[0]):
                    continue
                r = r.iloc[0]
                yy = y + (k - 1) * 0.25
                ax.plot([r[m + '_lo'], r[m + '_hi']], [yy, yy], color=col, lw=2)
                ax.plot(r[m], yy, 'o', color=col, ms=4, label=lab if (y == 0 and i == 0 and j == 0) else None)
        ax.set_title(f"{split}: {mname}", fontsize=10)
        ax.tick_params(labelbottom=True)
        ax.grid(axis='x', alpha=.3)
        if m in ('MCC',):
            ax.axvline(0, color='k', lw=0.5)
axes[0, 0].set_yticks(range(len(order)), order, fontsize=7)
axes[1, 0].set_yticks(range(len(order)), order, fontsize=7)
axes[0, 0].legend(title="threshold", loc="lower right", fontsize=8)
fig.suptitle("Thresholded performance with 95% paired-bootstrap CIs (mean over 6 NEKs; thresholds from k-fold OOF applied unchanged)\n"
             "same x-axis for holdout and external within each metric; precision is undefined where a model flags nothing (omitted)", fontsize=11, y=1.02)
fig.tight_layout()
fig.savefig(f"{OUT}/threshold_ci_forest_all_metrics.png", dpi=100, bbox_inches="tight")
print("wrote", f"{OUT}/threshold_ci_forest_all_metrics.png")
