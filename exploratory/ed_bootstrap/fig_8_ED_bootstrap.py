# Section 4.5: error-detection ROC / ED-AUROC with bootstrap 95% CIs, pooled across the six NEK models and per dataset,
# by predicted class: all predictions, predicted positives (errors are false positives) and predicted negatives (errors are
# false negatives). The true class is not used. Score: the SD (default) or the ADI (SI).
# Exploratory (dropped from the paper). Run from exploratory/ed_bootstrap:  python3 fig_8_ED_bootstrap.py [B] [SD|ADI]
# Outputs go to outputs/ (not committed).
#
# Inputs: ../../paper_results/all_{RF,GP}_prod_{holdout,external}_preds.csv, MFP models (same model set as Fig 8).
# Each NEK model is scored against its own NEK's labels; error = prediction != true_label; score = SD (pred_prob_std_class1)
# or ADI (ADdist; higher ADI flagged first, so an ED-AUROC below 0.5 means the errors sit at low ADI).
# The external set is four NanoBRET datasets (NEK2, NEK3, NEK5, NEK9) on the same 387 compounds; the NEK2 and NEK9
# datasets each score both the binding and the inhibition model.
#
# Bootstraps (B resamples, percentile 95% CI; resamples with no errors or no correct predictions are dropped):
#   compound    pooled; resample unique compounds (base_rdkit_smiles); all of a compound's rows are kept together
#   stratified  pooled; resample compounds within each dataset, then pool. Strata: the six holdout sets, or the four
#               NanoBRET datasets (a compound's NEK2 binding and NEK2 inhibition rows stay together, as do NEK9's)
#   per-dataset one NEK model at a time; resample that dataset's compounds
#
# Outputs (outputs/):
#   fig_8_pooled_ED_ROC_bootstrap.png      2x3 pooled ED ROC (Fig 8 layout) with 95% compound-bootstrap bands
#   fig_8_pooled_ED_AUROC_forest.png       pooled ED-AUROC, compound vs stratified CIs
#   fig_S5_per_dataset_ED_AUROC_forest.png   SI: ED-AUROC per NEK model/dataset
#   fig_8_pooled_ED_bootstrap.csv, table_S10_per_dataset_ED_bootstrap.csv
#   (the ADI run adds the suffix _ADI to every file name)
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

B = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
SCORE = sys.argv[2] if len(sys.argv) > 2 else 'SD'
SCORE_COL, SUFFIX = {'SD': ('pred_prob_std_class1', ''), 'ADI': ('ADdist', '_ADI')}[SCORE]
rng = np.random.default_rng(0)
Path('outputs').mkdir(exist_ok=True)

# Paper figure style (same as the section notebooks)
FIG_W = 6.5
plt.rcParams.update({
    'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'legend.fontsize': 7, 'legend.title_fontsize': 8, 'figure.titlesize': 10,
    'lines.linewidth': 1.2, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
})

LAB = {'GP_M': 'GP-M', 'RF': 'RF', 'RF_W': 'RF-W', 'BRF': 'BRF', 'BRF_W': 'BRF-W'}
KEEP = ['ORIG RF', 'ORIG RF-W', 'ORIG GP-M', 'SMOTE RF', 'SMOTE GP-M', 'ORIG BRF', 'ORIG BRF-W', 'UNDER RF', 'UNDER GP-M']
model_colors = {'ORIG RF': 'steelblue', 'ORIG RF-W': 'darkcyan',
                'ORIG BRF': 'blue', 'ORIG BRF-W': 'black',
                'UNDER RF': 'orange', 'SMOTE RF': 'hotpink', 'ORIG GP-M': 'lightgray',
                'UNDER GP-M': 'coral', 'SMOTE GP-M': 'purple'}
neks = ['NEK2_binding', 'NEK2_inhibition', 'NEK3_binding', 'NEK5_binding', 'NEK9_binding', 'NEK9_inhibition']
nek_names = {'NEK2_binding': 'NEK2 Binding', 'NEK2_inhibition': 'NEK2 Inhibition', 'NEK3_binding': 'NEK3 Binding',
             'NEK5_binding': 'NEK5 Binding', 'NEK9_binding': 'NEK9 Binding', 'NEK9_inhibition': 'NEK9 Inhibition'}
GROUPS = ['All', 'Predicted positive', 'Predicted negative']
SHORT = {'All': 'All', 'Predicted positive': 'Pred. positive', 'Predicted negative': 'Pred. negative'}
panels = [(split, g, f'{split.capitalize()}: {SHORT[g]}') for split in ['holdout', 'external'] for g in GROUPS]
GRID = np.linspace(0, 1, 201)
trapz = getattr(np, "trapezoid", None) or np.trapz  # numpy < 2 has only trapz


def load(split):
    d = pd.concat([pd.read_csv(f'../../paper_results/all_RF_prod_{split}_preds.csv'),
                   pd.read_csv(f'../../paper_results/all_GP_prod_{split}_preds.csv')], ignore_index=True)
    d = d[(d.feat_type == 'MFP') & d.model_spec.isin(LAB)].copy()
    d['model'] = d.strategy + ' ' + d.model_spec.map(LAB)
    d = d[d.model.isin(KEEP)].copy()
    d['err'] = (d.prediction != d.true_label).astype(int)
    # stratum for the stratified bootstrap: holdout sets are separate datasets; external = NanoBRET target
    d['dataset'] = d.NEK if split == 'holdout' else d.NEK.str.split('_').str[0]
    return d


def group_rows(g, label):
    if label == 'Predicted positive':
        return g[g.prediction == 1]
    if label == 'Predicted negative':
        return g[g.prediction == 0]
    return g


def weighted_roc(score, err, W):
    """ROC/AUROC for each row of the weight matrix W (resamples x rows). Returns auc (R,), fpr, tpr (R, k)."""
    o = np.argsort(-score, kind='mergesort')
    s, e, W = score[o], err[o], W[:, o]
    last = np.r_[s[1:] != s[:-1], True]  # collapse tied scores
    tp = np.cumsum(W * e, axis=1)[:, last]
    fp = np.cumsum(W * (1 - e), axis=1)[:, last]
    tp = np.hstack([np.zeros((len(W), 1)), tp])
    fp = np.hstack([np.zeros((len(W), 1)), fp])
    ok = (tp[:, -1] > 0) & (fp[:, -1] > 0)
    with np.errstate(invalid='ignore', divide='ignore'):
        tpr, fpr = tp / tp[:, -1:], fp / fp[:, -1:]
    auc = np.where(ok, trapz(tpr, fpr, axis=1), np.nan)
    return auc, fpr, tpr


def resample_weights(g, strata):
    """B x len(g) row weights: compounds resampled with replacement within each stratum."""
    W = np.zeros((B, len(g)))
    for _, gs in g.groupby(strata) if strata else [(None, g)]:
        codes, _ = pd.factorize(gs.base_rdkit_smiles)
        n = codes.max() + 1
        counts = rng.multinomial(n, np.full(n, 1 / n), size=B)  # B x compounds
        W[:, g.index.get_indexer(gs.index)] = counts[:, codes]
    return W


def boot(g, strata=None, band=False):
    if len(g) == 0:  # e.g. a model that predicts no positives
        return dict(ED_AUROC=np.nan, lo=np.nan, hi=np.nan), None
    score, err = g[SCORE_COL].values, g.err.values
    auc0, fpr0, tpr0 = weighted_roc(score, err, np.ones((1, len(g))))
    out = dict(ED_AUROC=auc0[0], lo=np.nan, hi=np.nan)
    if np.isnan(auc0[0]):
        return out, None
    aucs, fpr, tpr = weighted_roc(score, err, resample_weights(g, strata))
    ok = ~np.isnan(aucs)
    out.update(lo=np.percentile(aucs[ok], 2.5), hi=np.percentile(aucs[ok], 97.5), n_boot=int(ok.sum()))
    if not band:
        return out, None
    curves = np.array([np.interp(GRID, f, t) for f, t in zip(fpr[ok], tpr[ok])])
    lo_b, hi_b = np.percentile(curves, [2.5, 97.5], axis=0)
    return out, (fpr0[0], tpr0[0], lo_b, hi_b)


pooled, per_ds, curves = [], [], {}
for split in ['holdout', 'external']:
    d = load(split)
    for model in KEEP:
        for label in GROUPS:
            g = group_rows(d[d.model == model], label)
            row = dict(split=split, compounds=label, model=model, n=len(g),
                       n_compounds=g.base_rdkit_smiles.nunique(), n_errors=int(g.err.sum()))
            r, curves[(split, label, model)] = boot(g, band=True)
            row.update(ED_AUROC=r['ED_AUROC'], lo_compound=r['lo'], hi_compound=r['hi'])
            r, _ = boot(g, strata='dataset')
            row.update(lo_stratified=r['lo'], hi_stratified=r['hi'])
            pooled.append(row)
            for nek in neks:
                gn = g[g.NEK == nek]
                r, _ = boot(gn)
                ne = int(gn.err.sum())
                per_ds.append(dict(split=split, compounds=label, NEK=nek, model=model, n=len(gn), n_errors=ne,
                                   n_correct=len(gn) - ne, ED_AUROC=r['ED_AUROC'], lo=r['lo'], hi=r['hi']))
    print('done', split, flush=True)

P = pd.DataFrame(pooled)
P.round(3).to_csv(f'outputs/fig_8_pooled_ED_bootstrap{SUFFIX}.csv', index=False)
D = pd.DataFrame(per_ds)
D['few'] = D[['n_errors', 'n_correct']].min(axis=1) < 5
D.round(3).to_csv(f'outputs/table_S10_per_dataset_ED_bootstrap{SUFFIX}.csv', index=False)


def ci_point(ax, yy, est, lo, hi, color, mfc, ms, lw, cap):
    """Point estimate with its percentile interval. Drawn explicitly because a percentile bootstrap interval can
    exclude the point estimate when there are few errors, which errorbar's xerr cannot express."""
    ax.hlines(yy, lo, hi, color=color, lw=lw)
    ax.vlines([lo, hi], yy - cap, yy + cap, color=color, lw=lw)
    ax.plot(est, yy, 'o', ms=ms, mfc=mfc, color=color)


def get(df, **kw):
    m = np.ones(len(df), bool)
    for k, v in kw.items():
        m &= (df[k] == v).values
    return df[m].iloc[0]


# Fig 8 layout, pooled: ROC curves with 95% compound-bootstrap bands
fig, axes = plt.subplots(2, 3, figsize=(FIG_W, 4.9), sharex=True, sharey=True)
for ax, (split, label, title) in zip(axes.flat, panels):
    for model in KEEP:
        c = curves[(split, label, model)]
        if c is None:  # undefined: no errors or no correct predictions
            continue
        fpr, tpr, lo_b, hi_b = c
        ax.fill_between(GRID, lo_b, hi_b, color=model_colors[model], alpha=0.15, lw=0)
        ax.plot(fpr, tpr, color=model_colors[model])
    ax.plot([0, 1], [0, 1], linestyle='--', color='gray', linewidth=1)
    ax.set_title(title)
    ax.set_aspect('equal')
fig.supxlabel('Fraction of Correct Predictions Flagged', fontsize=plt.rcParams['axes.labelsize'])
fig.supylabel('Fraction of Incorrect Predictions Flagged', fontsize=plt.rcParams['axes.labelsize'])
fig.suptitle(f'Pooled NEK Datasets: Error Detection ({SCORE})')
plt.tight_layout(rect=[0, 0, 0.84, 1])
handles = [Line2D([0], [0], color=model_colors[m], lw=2) for m in KEEP]
fig.legend(handles, KEEP, loc='center left', bbox_to_anchor=(0.84, 0.5), title='Model', frameon=False)
fig.savefig(f'outputs/fig_8_pooled_ED_ROC_bootstrap{SUFFIX}.png')
plt.close(fig)

# Pooled ED-AUROC with 95% CIs: compound bootstrap (filled) and stratified by dataset (open)
fig, axes = plt.subplots(1, 6, figsize=(FIG_W, 2.9), sharey=True)
y = np.arange(len(KEEP))[::-1]
for ax, (split, label, title) in zip(axes, panels):
    for yy, model in zip(y, KEEP):
        r = get(P, split=split, compounds=label, model=model)
        if np.isnan(r.ED_AUROC):
            ax.text(0.5, yy, 'n/a', ha='center', va='center', fontsize=6, color='gray')
            continue
        for dy, by, mfc in [(0.17, 'compound', model_colors[model]), (-0.17, 'stratified', 'white')]:
            ci_point(ax, yy + dy, r.ED_AUROC, r[f'lo_{by}'], r[f'hi_{by}'], model_colors[model], mfc, ms=3, lw=1, cap=0.08)
    ax.axvline(0.5, ls='--', color='gray', lw=0.8)
    ax.set_xlim(-0.02, 1.02)
    ax.set_xticks([0, 0.5, 1])
    ax.set_title(title.replace(': ', '\n'), fontsize=7)
axes[0].set_yticks(y)
axes[0].set_yticklabels(KEEP)
fig.supxlabel('ED-AUROC (95% bootstrap CI)', fontsize=plt.rcParams['axes.labelsize'])
fig.suptitle(f'Pooled NEK Datasets: Error-Detection AUROC ({SCORE})')
plt.tight_layout(rect=[0, 0.04, 1, 1])
fig.legend([Line2D([0], [0], marker='o', color='k', ms=3, lw=1), Line2D([0], [0], marker='o', mfc='white', color='k', ms=3, lw=1)],
           ['Compound bootstrap', 'Compound bootstrap within each dataset'], loc='upper center', ncol=2, frameon=False,
           bbox_to_anchor=(0.5, 0.0))
fig.savefig(f'outputs/fig_8_pooled_ED_AUROC_forest{SUFFIX}.png')
plt.close(fig)

# SI: ED-AUROC per NEK model/dataset
fig, axes = plt.subplots(1, 6, figsize=(FIG_W, 8.5), sharey=True)
rows = [(n, m) for n in neks for m in KEEP]
y = np.arange(len(rows))[::-1]
for ax, (split, label, title) in zip(axes, panels):
    for yy, (nek, model) in zip(y, rows):
        r = get(D, split=split, compounds=label, NEK=nek, model=model)
        if np.isnan(r.ED_AUROC):
            ax.text(0.5, yy, 'n/a', ha='center', va='center', fontsize=5, color='gray')
            continue
        lo, hi = (r.ED_AUROC, r.ED_AUROC) if np.isnan(r.lo) else (r.lo, r.hi)
        ci_point(ax, yy, r.ED_AUROC, lo, hi, model_colors[model], 'white' if r.few else model_colors[model], ms=2.5, lw=0.8, cap=0.12)
    for b in range(1, len(neks)):
        ax.axhline(len(rows) - b * len(KEEP) - 0.5, color='lightgray', lw=0.6)
    ax.axvline(0.5, ls='--', color='gray', lw=0.8)
    ax.set_xlim(-0.02, 1.02)
    ax.set_xticks([0, 0.5, 1])
    ax.set_title(title.replace(': ', '\n'), fontsize=7)
axes[0].set_yticks(y)
axes[0].set_ylim(-0.7, len(rows) - 0.3)
axes[0].set_yticklabels([m for _, m in rows], fontsize=5.5)
for i, nek in enumerate(neks):
    axes[0].text(-1.1, len(rows) - i * len(KEEP) - (len(KEEP) + 1) / 2, nek_names[nek], transform=axes[0].get_yaxis_transform(),
                 rotation=90, ha='center', va='center', fontsize=7)
fig.supxlabel('ED-AUROC (95% bootstrap CI)', fontsize=plt.rcParams['axes.labelsize'])
fig.suptitle(f'Error-Detection AUROC per NEK Dataset ({SCORE})')
plt.tight_layout(rect=[0, 0.03, 1, 1])
fig.text(0.5, -0.005, 'Open markers: fewer than 5 errors or fewer than 5 correct predictions. n/a: no errors or no correct predictions.',
         ha='center', fontsize=6.5)
fig.savefig(f'outputs/fig_S5_per_dataset_ED_AUROC_forest{SUFFIX}.png')
plt.close(fig)

print(P.round(3).to_string())
