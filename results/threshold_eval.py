"""
Claude Opus 5 High 9/13/2026
Threshold-free and threshold-matched evaluation for the NEK sampling/UQ study.

Reads the prediction dumps directly:

    results/all_GP_prod_holdout_preds.csv
    results/all_GP_prod_external_preds.csv
    results/all_RF_prod_holdout_preds.csv
    results/all_RF_prod_external_preds.csv

Schema assumed (verified against all_GP_prod_holdout_preds.csv):

    NEK                  NEK2_binding ... NEK9_inhibition
    compound_id
    base_rdkit_smiles
    subset               'test'
    active               0/1  (identical to true_label)
    model                '<NEK>_<feat>_<strategy>_<spec>'
    feat_type            MFP | MOE
    strategy             ORIG | SMOTE | UNDER
    model_spec           matern | RBF          (GP files)
                         RF | RF-W | BRF | BRF-W or similar  (RF files)
    modeling_type        GP | RF
    set                  holdout | external
    ADdist               applicability-domain distance
    true_label           0/1
    prediction           0/1 hard label as emitted by the pipeline
    pred_prob_class0
    pred_prob_class1     <- used as THE score everywhere below
    pred_prob_std_class1 <- used as THE model uncertainty everywhere below
    pred_entropy
    prediction_type      TP | FP | TN | FN  (follows `prediction`)

Scoring convention
------------------
All metrics are computed from `pred_prob_class1`. The pipeline's own
`prediction` column disagrees with (pred_prob_class1 >= 0.5) in a minority of
near-threshold rows, so `audit_label_consistency()` reports that disagreement
per configuration and you should resolve it before publishing. Mixing the two
means the confusion-matrix figures and the ROC/PR figures describe slightly
different classifiers.

Usage
-----
    python threshold_eval.py --results-dir results --out-dir eval_out

    # once out-of-fold CV predictions exist in the same schema:
    python threshold_eval.py --results-dir results --cv-glob 'results/all_*_cv_preds.csv'

References
----------
Truchon & Bayly (2007) J Chem Inf Model 47:488  -- BEDROC
Dal Pozzolo et al. (2015) IEEE SSCI             -- undersampling prior correction
Saito & Rehmsmeier (2015) PLoS ONE 10:e0118432  -- PR over ROC under imbalance
"""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    matthews_corrcoef,
    roc_auc_score,
)

# ---------------------------------------------------------------------------
# Column names and grouping keys
# ---------------------------------------------------------------------------

SCORE = "pred_prob_class1"
UQ = "pred_prob_std_class1"
ADI = "ADdist"
LABEL = "active"

# A configuration is a (dataset, architecture, featurisation, sampling, spec)
# cell. `set` is kept separate so holdout and external can be paired.
CONFIG_KEYS = ["NEK", "modeling_type", "feat_type", "strategy", "model_spec"]
GROUP_KEYS = CONFIG_KEYS + ["set"]

# ORIG training-partition counts, transcribed from manuscript Table 1.
# Needed only for the analytic undersampling prior correction.
# VERIFY against the actual split files before trusting these.
TRAIN_COUNTS = {
    "NEK2_binding":    {"n_train": 1126, "n_actives": 46},
    "NEK3_binding":    {"n_train": 1123, "n_actives": 65},
    "NEK5_binding":    {"n_train":  989, "n_actives": 77},
    "NEK9_binding":    {"n_train": 1127, "n_actives": 49},
    "NEK2_inhibition": {"n_train": 1619, "n_actives": 112},
    "NEK9_inhibition": {"n_train":  314, "n_actives": 34},
}


def undersampling_beta(nek: str) -> float:
    """Fraction of negatives retained by random undersampling: n_act/n_inact."""
    c = TRAIN_COUNTS[nek]
    return c["n_actives"] / (c["n_train"] - c["n_actives"])


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_predictions(results_dir: str = "results", pattern: str | None = None) -> pd.DataFrame:
    """Concatenate the prod prediction dumps into one long frame."""
    pattern = pattern or os.path.join(results_dir, "all_*_prod_*_preds.csv")
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"no prediction files matched {pattern!r}")

    frames = []
    for p in paths:
        d = pd.read_csv(p)
        d["source_file"] = os.path.basename(p)
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df = df[df["subset"].isin(["test", "external"])]

    required = set(GROUP_KEYS) | {SCORE, UQ, LABEL, "compound_id", "prediction"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"missing expected columns: {sorted(missing)}")

    df["config"] = (
        df["modeling_type"] + "_" + df["feat_type"] + "_"
        + df["strategy"] + "_" + df["model_spec"]
    )
    # Short label matching the manuscript's naming, e.g. 'UNDER GP-M'.
    df["config_short"] = df["strategy"] + " " + df["modeling_type"] + "-" + df["model_spec"]
    return df


def load_cv_predictions(cv_glob: str) -> pd.DataFrame:
    """Out-of-fold CV predictions, same schema plus a fold (and ideally repeat) column.

    Used only as the source of decision thresholds. If you do not have this
    file yet, the driver still runs; it just cannot produce the CV-selected
    threshold columns, which are the ones that belong in the revised Table X.
    """
    paths = sorted(glob.glob(cv_glob))
    if not paths:
        raise FileNotFoundError(f"no CV files matched {cv_glob!r}")
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    df["config"] = (
        df["modeling_type"] + "_" + df["feat_type"] + "_"
        + df["strategy"] + "_" + df["model_spec"]
    )
    if "fold" not in df.columns:
        raise ValueError("CV file needs a 'fold' column (a 'repeat' column is better)")
    return df


# ---------------------------------------------------------------------------
# Data audits
# ---------------------------------------------------------------------------

def audit_label_consistency(df: pd.DataFrame) -> pd.DataFrame:
    """Where does the pipeline's `prediction` disagree with score >= 0.5?

    Non-zero counts mean the hard labels behind your confusion-matrix and
    prediction_type figures come from a different rule than the probabilities
    behind your ROC/PR figures. Resolve before publication.
    """
    d = df.copy()
    d["implied"] = (d[SCORE] >= 0.5).astype(int)
    d["disagree"] = (d["implied"] != d["prediction"]).astype(int)
    out = (
        d.groupby(GROUP_KEYS, as_index=False)
        .agg(n=("disagree", "size"),
             n_disagree=("disagree", "sum"),
             min_prob_when_disagree=(SCORE, lambda s: np.nan),
             )
        .drop(columns=["min_prob_when_disagree"])
    )
    out["frac_disagree"] = out["n_disagree"] / out["n"]
    return out.sort_values("frac_disagree", ascending=False)


def audit_composition(df: pd.DataFrame) -> pd.DataFrame:
    """Per dataset and evaluation set: n compounds, n actives, prevalence.

    Cross-check against manuscript Table 1. Also flags that NEK2 and NEK9
    reuse the same external compounds for both binding and inhibition, so
    external means across six datasets double-count two label sets.
    """
    d = df.drop_duplicates(["NEK", "set", "compound_id"])
    out = (
        d.groupby(["NEK", "set"], as_index=False)
        .agg(n=(LABEL, "size"), n_actives=(LABEL, "sum"))
    )
    out["prevalence"] = out["n_actives"] / out["n"]
    return out


# ---------------------------------------------------------------------------
# Threshold-free metrics
# ---------------------------------------------------------------------------

def _avg_ranks_descending(s: np.ndarray) -> np.ndarray:
    """1-indexed ranks, ties get their average rank, rank 1 = highest score."""
    order = np.argsort(-s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    ss = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def bedroc(y: np.ndarray, s: np.ndarray, alpha: float = 20.0) -> float:
    """BEDROC early-recognition metric; alpha=20 weights roughly the top 8%."""
    n, N = int(y.sum()), len(y)
    if n in (0, N):
        return np.nan
    Ra = n / N
    r = _avg_ranks_descending(s)[y == 1]
    rie = (np.exp(-alpha * r / N).sum() / n) / (
        (1 - np.exp(-alpha)) / (N * (np.exp(alpha / N) - 1))
    )
    scale = Ra * np.sinh(alpha / 2) / (
        np.cosh(alpha / 2) - np.cosh(alpha / 2 - alpha * Ra)
    )
    return float(rie * scale + 1 / (1 - np.exp(alpha * (1 - Ra))))


def enrichment_at(y, s, k=None, frac=None, n_tie_draws=200, seed=0) -> dict:
    """Recall, precision and EF in the top-k, averaging over random tie-breaks.

    Ties matter here: RF at n_estimators=100 emits probabilities in steps of
    0.01, and the UNDER models are fit on 68 to 224 compounds, so exact ties
    across the k-boundary are common.

    Prefer absolute k over frac on the small sets. NEK9 inhibition holdout has
    79 compounds, so frac=0.01 rounds to a single compound and EF@1% there is
    meaningless. The returned dict includes k so you can filter.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    N, n_act = len(y), int(y.sum())
    if k is None:
        if frac is None:
            raise ValueError("supply k or frac")
        k = max(1, int(round(frac * N)))
    k = min(k, N)

    hits = np.empty(n_tie_draws)
    for d in range(n_tie_draws):
        order = np.lexsort((rng.permutation(N), -s))
        hits[d] = y[order[:k]].sum()

    tp = float(hits.mean())
    prev = n_act / N
    return {
        "k": k, "k_frac": k / N, "n_actives": n_act,
        "TP_at_k": tp, "TP_at_k_sd_ties": float(hits.std()),
        "recall_at_k": tp / n_act if n_act else np.nan,
        "precision_at_k": tp / k,
        "EF_at_k": (tp / k) / prev if prev > 0 else np.nan,
    }


def threshold_free_panel(y, s, fracs=(0.01, 0.05, 0.10), ks=(10, 25, 50)) -> dict:
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    prev = float(y.mean())
    ap = float(average_precision_score(y, s))
    out = {
        "n": len(y), "n_actives": int(y.sum()), "prevalence": prev,
        "ROC_AUC": float(roc_auc_score(y, s)),
        "AP": ap,
        # Raw AP is not comparable across datasets: the no-skill baseline for
        # AP IS the prevalence, and prevalence spans 3.9-10.1% (holdout) and
        # 7.3-20.8% (external). The ratio is comparable; 1.0 is random.
        "AP_over_prevalence": ap / prev if prev else np.nan,
        "BEDROC_a20": bedroc(y, s, 20.0),
        "n_distinct_scores": int(len(np.unique(s))),  # ranking resolution
    }
    for f in fracs:
        r = enrichment_at(y, s, frac=f)
        out[f"k@{int(f*100)}pct"] = r["k"]
        out[f"EF@{int(f*100)}pct"] = r["EF_at_k"]
        out[f"recall@{int(f*100)}pct"] = r["recall_at_k"]
    for k in ks:
        if k <= len(y):
            r = enrichment_at(y, s, k=k)
            out[f"EF@top{k}"] = r["EF_at_k"]
            out[f"recall@top{k}"] = r["recall_at_k"]
    return out


# ---------------------------------------------------------------------------
# Threshold-dependent metrics and threshold selection
# ---------------------------------------------------------------------------

def metrics_at_threshold(y, s, t: float) -> dict:
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    pred = (s >= t).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    recall = tp / (tp + fn) if (tp + fn) else np.nan
    spec = tn / (tn + fp) if (tn + fp) else np.nan
    prec = tp / (tp + fp) if (tp + fp) else np.nan
    prev = float(y.mean())
    return {
        "threshold": float(t),
        "recall": recall, "specificity": spec, "precision": prec,
        "balanced_accuracy": np.nanmean([recall, spec]),
        "F1": (2 * prec * recall / (prec + recall)) if (prec and recall) else 0.0,
        "MCC": float(matthews_corrcoef(y, pred)) if len(np.unique(pred)) > 1 else 0.0,
        "predicted_positive_rate": (tp + fp) / len(y),
        # precision divided by base rate: the actual screening payoff
        "enrichment_over_base_rate": (prec / prev) if (prec and prev) else np.nan,
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
    }


def select_threshold(y_oof, s_oof, criterion="target_recall",
                     target_recall=0.80, target_ppr=None) -> float:
    """Pick one threshold from OUT-OF-FOLD training predictions only.

    criterion:
      target_recall -- highest threshold still reaching target_recall. Forces
                       every configuration to declare its specificity and
                       precision cost at fixed sensitivity. Most defensible
                       for a screening application.
      mcc           -- maximise MCC. Sensible default under heavy imbalance.
      youden        -- maximise balanced accuracy. Closest to the quantity
                       currently in Table X, so it keeps the comparison legible.
      target_ppr    -- fixed predicted-positive rate, i.e. a testing budget.

    Never call this on holdout or external predictions.
    """
    y = np.asarray(y_oof)
    s = np.asarray(s_oof, dtype=float)
    cand = np.unique(np.concatenate([[0.0], s, [1.0]]))

    if criterion == "target_recall":
        ok = [t for t in cand if metrics_at_threshold(y, s, t)["recall"] >= target_recall]
        return float(max(ok)) if ok else float(cand.min())
    if criterion == "target_ppr":
        if target_ppr is None:
            raise ValueError("target_ppr required")
        return float(min(cand, key=lambda t: abs(
            metrics_at_threshold(y, s, t)["predicted_positive_rate"] - target_ppr)))
    key = {"mcc": "MCC", "youden": "balanced_accuracy"}[criterion]
    return float(max(cand, key=lambda t: metrics_at_threshold(y, s, t)[key]))


def correct_undersampling_prior(p, beta: float):
    """Map probabilities from an undersampled prior back to the true prior.

        p_corrected = beta*p / (beta*p - p + 1)

    Strictly monotone in p, so it changes NEITHER AP nor ROC-AUC. Its only
    effect is to make a 0.5 cutoff meaningful again, which is precisely the
    confound. Say that in the text so the correction is not read as a
    performance gain.

    Applies to UNDER only. SMOTE adds synthetic minority points rather than
    subsampling the majority, and BRF resamples per tree; use the CV-selected
    threshold for those.
    """
    p = np.asarray(p, dtype=float)
    return beta * p / (beta * p - p + 1.0)


def specificity_at_matched_recall(y, s, target_recall: float) -> dict:
    """DIAGNOSTIC: where does this model sit if forced to another's recall?

    The threshold is chosen on the test set, so this is post hoc. Label it a
    diagnostic in the manuscript and keep the CV-threshold result as primary.
    It answers the reviewer objection directly: if ORIG at matched recall has
    the same specificity and precision as UNDER at 0.5, the sampling effect
    was an operating-point effect.
    """
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    cand = np.unique(np.concatenate([[0.0], s, [1.0]]))
    ok = [t for t in cand if metrics_at_threshold(y, s, t)["recall"] >= target_recall]
    out = metrics_at_threshold(y, s, float(max(ok)) if ok else float(cand.min()))
    out["matched"] = bool(ok)
    out["target_recall"] = target_recall
    return out


# ---------------------------------------------------------------------------
# Uncertainty: error detection
# ---------------------------------------------------------------------------

def ed_auroc(y, s, uq, subset="all", threshold=0.5) -> float:
    """Error-detection AUROC: can uncertainty rank incorrect above correct?

    subset='active' restricts to experimentally active compounds, which is the
    contrast in section 4.5. Returns nan when all predictions in the subset
    are correct or all are wrong, which is why ORIG GP is N/A for active-only.
    """
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    uq = np.asarray(uq, dtype=float)
    if subset == "active":
        m = y == 1
        y, s, uq = y[m], s[m], uq[m]
    if len(y) == 0:
        return np.nan
    err = ((s >= threshold).astype(int) != y).astype(int)
    if err.sum() in (0, len(err)):
        return np.nan
    return float(roc_auc_score(err, uq))


# ---------------------------------------------------------------------------
# Paired bootstrap
# ---------------------------------------------------------------------------

def paired_bootstrap(y, scores: dict, metric_fn=None, n_boot=2000,
                     alpha=0.05, seed=0):
    """CIs for several configurations on the SAME test set, paired by index.

    Uses the same resample indices for every configuration, so the pairwise
    differences are paired and far tighter than independent CIs. Resampling is
    stratified on the label so a small active set (8 actives in NEK9
    inhibition holdout) cannot vanish from a replicate.

    This is also the machinery for the '[bootstrap procedure/CI goes here]'
    placeholder in section 3.8.3: pass an ED-AUROC closure as metric_fn.
    """
    metric_fn = metric_fn or (lambda yy, ss: average_precision_score(yy, ss))
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    names = list(scores)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)

    draws = {m: np.full(n_boot, np.nan) for m in names}
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos), True),
                              rng.choice(neg, len(neg), True)])
        yb = y[idx]
        if yb.sum() in (0, len(yb)):
            continue
        for m in names:
            try:
                draws[m][b] = metric_fn(yb, np.asarray(scores[m], float)[idx])
            except ValueError:
                pass

    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    per_model = {
        m: {"point": float(metric_fn(y, np.asarray(scores[m], float))),
            "lo": float(np.nanpercentile(draws[m], lo)),
            "hi": float(np.nanpercentile(draws[m], hi))}
        for m in names
    }
    diffs = {}
    for i, a in enumerate(names):
        for b_ in names[i + 1:]:
            d = draws[a] - draws[b_]
            diffs[f"{a} - {b_}"] = {
                "mean_diff": float(np.nanmean(d)),
                "lo": float(np.nanpercentile(d, lo)),
                "hi": float(np.nanpercentile(d, hi)),
                "frac_favouring_first": float(np.nanmean(d > 0)),
            }
    return per_model, diffs


def paired_across_datasets(table: pd.DataFrame, metric: str,
                           ref_config: str, n_boot=5000, seed=0) -> pd.DataFrame:
    """Paired per-dataset comparison of every config against a reference.

    Replaces 'mean +/- SD across six NEK datasets', which treats six related,
    compound-overlapping datasets as independent. Pairing within dataset
    removes the between-dataset variance that dominates that SD. With n=6 the
    bootstrap CI is still wide; report the sign count as well.
    """
    rng = np.random.default_rng(seed)
    wide = table.pivot_table(index="NEK", columns="config_short", values=metric)
    if ref_config not in wide.columns:
        raise ValueError(f"{ref_config!r} not among {list(wide.columns)}")
    rows = []
    for c in wide.columns:
        if c == ref_config:
            continue
        d = (wide[c] - wide[ref_config]).dropna().values
        if len(d) == 0:
            continue
        boot = np.array([rng.choice(d, len(d), True).mean() for _ in range(n_boot)])
        rows.append({
            "config_short": c, "reference": ref_config, "metric": metric,
            "n_datasets": len(d), "mean_diff": d.mean(),
            "lo": np.percentile(boot, 2.5), "hi": np.percentile(boot, 97.5),
            "n_datasets_favouring_config": int((d > 0).sum()),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def build_tables(df: pd.DataFrame, cv: pd.DataFrame | None = None,
                 target_recall: float = 0.80) -> dict:
    """One row per (dataset, architecture, featurisation, sampling, spec, set)."""
    rows = []
    for keys, g in df.groupby(GROUP_KEYS, sort=False):
        nek, arch, feat, strat, spec, eval_set = keys
        y = g[LABEL].values
        s = g[SCORE].values
        if len(np.unique(y)) < 2:
            continue

        row = dict(zip(GROUP_KEYS, keys))
        row["config_short"] = f"{strat} {arch}-{spec}"
        row.update(threshold_free_panel(y, s))

        for k, v in metrics_at_threshold(y, s, 0.5).items():
            row[f"t0.5_{k}"] = v

        if cv is not None:
            oof = cv[(cv.NEK == nek) & (cv.modeling_type == arch)
                     & (cv.feat_type == feat) & (cv.strategy == strat)
                     & (cv.model_spec == spec)]
            if len(oof) and oof[LABEL].nunique() > 1:
                for crit, kw in [("target_recall", {"target_recall": target_recall}),
                                 ("mcc", {}), ("youden", {})]:
                    t = select_threshold(oof[LABEL].values, oof[SCORE].values,
                                         criterion=crit, **kw)
                    for k, v in metrics_at_threshold(y, s, t).items():
                        row[f"cv_{crit}_{k}"] = v

        if strat == "UNDER" and nek in TRAIN_COUNTS:
            beta = undersampling_beta(nek)
            row["undersampling_beta"] = beta
            sc = correct_undersampling_prior(s, beta)
            for k, v in metrics_at_threshold(y, sc, 0.5).items():
                row[f"priorcorr_{k}"] = v

        if UQ in g.columns:
            row["ED_AUROC_all"] = ed_auroc(y, s, g[UQ].values, "all")
            row["ED_AUROC_active"] = ed_auroc(y, s, g[UQ].values, "active")
            row["mean_UQ"] = float(np.mean(g[UQ].values))
        if ADI in g.columns:
            row["mean_ADdist"] = float(np.mean(g[ADI].values))
            # The abstract claims GP UQ tracks ADI and RF UQ does not.
            # This is the statistic that claim needs, and it is currently absent.
            v = pd.DataFrame({"uq": g[UQ].values, "adi": g[ADI].values})
            row["spearman_UQ_vs_ADdist"] = float(v.corr(method="spearman").iloc[0, 1])
        rows.append(row)

    per_config = pd.DataFrame(rows)

    # Matched-recall diagnostic: force every config to the recall that the
    # UNDER counterpart achieves at 0.5, within the same dataset/arch/feat.
    diag = []
    for (nek, arch, feat, eval_set), g in df.groupby(
            ["NEK", "modeling_type", "feat_type", "set"], sort=False):
        ref = g[g.strategy == "UNDER"]
        if ref.empty:
            continue
        rs = ref.groupby("model_spec").apply(
            lambda h: metrics_at_threshold(h[LABEL].values, h[SCORE].values, 0.5)["recall"],
            include_groups=False)
        tr = float(np.nanmean(rs.values))
        for spec_keys, h in g.groupby(["strategy", "model_spec"], sort=False):
            y, s = h[LABEL].values, h[SCORE].values
            if len(np.unique(y)) < 2:
                continue
            r = specificity_at_matched_recall(y, s, tr)
            diag.append({"NEK": nek, "modeling_type": arch, "feat_type": feat,
                         "set": eval_set, "strategy": spec_keys[0],
                         "model_spec": spec_keys[1],
                         "config_short": f"{spec_keys[0]} {arch}-{spec_keys[1]}",
                         **r})
    matched = pd.DataFrame(diag)

    return {"per_config": per_config, "matched_recall_diagnostic": matched}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--pattern", default=None,
                    help="override glob, e.g. 'results/all_GP_prod_holdout_preds.csv'")
    ap.add_argument("--cv-glob", default=None,
                    help="out-of-fold CV predictions, same schema plus 'fold'")
    ap.add_argument("--out-dir", default="eval_out")
    ap.add_argument("--feat", default="MFP", help="MFP, MOE, or 'all'")
    ap.add_argument("--target-recall", type=float, default=0.80)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = load_predictions(args.results_dir, args.pattern)
    if args.feat != "all":
        df = df[df.feat_type == args.feat]

    cv = load_cv_predictions(args.cv_glob) if args.cv_glob else None
    if cv is None:
        print("NOTE: no --cv-glob given. CV-selected-threshold columns are "
              "skipped; only the 0.5, prior-corrected and matched-recall "
              "diagnostics are produced.")

    audit_composition(df).to_csv(f"{args.out_dir}/audit_composition.csv", index=False)
    lab = audit_label_consistency(df)
    lab.to_csv(f"{args.out_dir}/audit_label_consistency.csv", index=False)
    bad = lab[lab.n_disagree > 0]
    if len(bad):
        print(f"\nWARNING: `prediction` disagrees with (score >= 0.5) in "
              f"{len(bad)} configurations, up to "
              f"{bad.frac_disagree.max():.1%} of rows.")
        print(bad.head(10).to_string(index=False))

    tables = build_tables(df, cv, args.target_recall)
    for name, t in tables.items():
        t.to_csv(f"{args.out_dir}/{name}.csv", index=False)

    pc = tables["per_config"]
    for metric in ["AP", "AP_over_prevalence", "ROC_AUC", "BEDROC_a20", "EF@5pct"]:
        parts = []
        for eval_set, g in pc.groupby("set"):
            for arch, h in g.groupby("modeling_type"):
                refs = [c for c in h.config_short.unique() if c.startswith("ORIG")]
                if not refs:
                    continue
                r = paired_across_datasets(h, metric, refs[0])
                r["set"] = eval_set
                r["modeling_type"] = arch
                parts.append(r)
        if parts:
            pd.concat(parts).to_csv(
                f"{args.out_dir}/paired_vs_ORIG_{metric.replace('@','at').replace('%','pct')}.csv",
                index=False)

    # Headline summary: does the sampling effect survive threshold-free scoring?
    cols = ["t0.5_recall", "t0.5_specificity", "t0.5_precision",
            "t0.5_enrichment_over_base_rate", "ROC_AUC", "AP",
            "AP_over_prevalence", "BEDROC_a20", "EF@5pct"]
    cols = [c for c in cols if c in pc.columns]
    summary = (pc.groupby(["set", "modeling_type", "strategy", "model_spec"])[cols]
                 .agg(["mean", "std"]).round(3))
    summary.to_csv(f"{args.out_dir}/headline_summary.csv")
    print("\n=== threshold-dependent vs threshold-free ===")
    print(summary.to_string())
    print(f"\nwrote {args.out_dir}/")


if __name__ == "__main__":
    main()