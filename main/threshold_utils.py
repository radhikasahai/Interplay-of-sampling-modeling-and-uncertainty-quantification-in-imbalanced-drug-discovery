"""Decision-threshold selection from cross-validation, and scoring at any threshold.

Why this module exists
----------------------
Every classification metric in this study was originally computed at a fixed
probability cutoff of 0.5. That cutoff is near-optimal for a model trained on
balanced data and near-worst-case for one trained at 4% prevalence, so
comparing ORIG, SMOTE and UNDER models at a common 0.5 compares operating
points rather than classifiers. The fix is not to drop the threshold-dependent
metrics — a deployed model needs a decision rule — but to select each model's
threshold on held-out data under a stated criterion, and to report both that
result and the 0.5 result side by side.

Threshold selection happens on OUT-OF-FOLD cross-validation predictions only,
never on the holdout or external sets. Within one repeat of five-fold CV every
training compound is held out exactly once, so the five folds pool into one
complete out-of-fold prediction set at full size. That pooled set is the unit
of selection; the median across repeats is the threshold carried forward.

Two things NOT done here:
  - Selecting per fold and averaging the 50 values. A single validation fold of
    NEK9 inhibition holds about 5 actives, and a threshold chosen on 5 actives
    is noise. Pooling within a repeat gives all 34.
  - Averaging the per-compound probabilities across repeats and selecting once.
    Averaging shrinks the score spread, so the threshold would be tuned to a
    narrower distribution than the final single model actually produces.

Transfer caveat worth stating in the Methods: CV models are fit on four fifths
of the training partition while the production models use all of it, so
carrying a CV threshold to a production model assumes comparable score
distributions between the two. That is standard practice, and more load-bearing
for UNDER, where the CV fits see four fifths of an already small active set.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from sklearn.exceptions import UndefinedMetricWarning

from model_utils import calculate_binary_classification_metrics, METRIC_COLS

# Selection criteria, in rough order of defensibility for a screening
# application. All three are computed into the threshold table because they are
# cheap; which one the prod/external runs apply is a flag.
#
#   target_recall -- the highest threshold still reaching a target recall.
#                    Forces every configuration to declare its precision and
#                    specificity cost at fixed sensitivity, which is the
#                    sharpest comparison when the objective is not missing
#                    actives.
#   mcc           -- maximises Matthews correlation. Uses all four confusion
#                    cells, so it cannot be gamed by a model that floods the
#                    pool or by one that predicts almost nothing. Sensible
#                    default under heavy imbalance.
#   youden        -- maximises recall + specificity - 1, i.e. balanced
#                    accuracy. Closest to the quantity the original tables
#                    reported, so it keeps the comparison against the 0.5
#                    results legible.
#   target_ppr    -- the lowest threshold whose predicted-positive rate stays
#                    within a testing budget, which maximises recall subject to
#                    that budget. The dual of target_recall: one fixes
#                    sensitivity and lets the burden vary, the other fixes the
#                    burden and lets sensitivity vary. Closest to a real triage
#                    constraint.
#   cost_ratio    -- analytic, no search. Under Elkan's rule the optimal
#                    threshold is C_FP/(C_FP + C_FN); with the cost ratio set
#                    to the inverse class ratio, which is what
#                    class_weight='balanced' assumes, that reduces exactly to
#                    the TRAINING prevalence. See elkan_threshold below.
CRITERIA = ("mcc", "balanced_accuracy", "target_recall", "target_ppr", "cost_ratio")

# 'youden' is the diagnostics name for the same quantity: Youden's J is
# sensitivity + specificity - 1 and balanced accuracy is their mean, so
# J = 2*BA - 1. A monotone transform, hence an identical argmax. The canonical
# name here is balanced_accuracy because that is what the manuscript's other
# tables report; 'youden' and 'j' are accepted as inputs.
CRITERION_ALIASES = {"youden": "balanced_accuracy", "j": "balanced_accuracy",
                     "bal_acc": "balanced_accuracy"}

# Accepted on the command line. Canonical names plus the aliases.
CRITERIA_INPUTS = tuple(CRITERIA) + tuple(CRITERION_ALIASES)


def normalize_criterion(c: str) -> str:
    """Map an input criterion name to its canonical form."""
    key = str(c).strip().lower()
    key = CRITERION_ALIASES.get(key, key)
    if key not in CRITERIA:
        raise ValueError(f"unknown criterion {c!r}; expected one of {CRITERIA_INPUTS}")
    return key


KEY_COLS = ["NEK", "modeling_type", "feat_type", "strategy", "model_spec"]

SCORE_COL = "pred_prob_class1"
LABEL_COL = "true_label"


# ---------------------------------------------------------------------------
# Candidate thresholds
# ---------------------------------------------------------------------------

def candidate_thresholds(score) -> np.ndarray:
    """Every threshold that produces a distinct partition under `score > t`.

    Returns a value just below the minimum score (predict everything positive)
    plus the midpoint between each pair of consecutive distinct scores. Midpoints rather than the
    score values themselves: a threshold sitting exactly on an observed score
    is fragile when transferred to new data, where a tied score may fall on
    either side. The midpoint sits in the gap, so the partition it induces is
    the same for any score distribution with the same ordering.

    A threshold above the maximum score is deliberately excluded, since
    "predict nothing positive" is never a useful selection and leaves precision
    undefined.
    """
    s = np.unique(np.asarray(score, dtype=float))
    if len(s) == 0:
        return np.array([0.5])
    # Under `score > t` a threshold equal to the minimum score would leave the
    # lowest-scoring compounds negative, so step just below it.
    lowest = np.nextafter(s[:1], -np.inf)
    if len(s) == 1:
        return lowest
    mids = (s[:-1] + s[1:]) / 2.0
    return np.concatenate([lowest, mids])


def _confusion_at(y, s, t):
    pred = (s > t).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return tp, fp, tn, fn


def _mcc_from_counts(tp, fp, tn, fn):
    num = tp * tn - fp * fn
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return 0.0 if den == 0 else num / den


# ---------------------------------------------------------------------------
# The analytic (cost-based) threshold
# ---------------------------------------------------------------------------

def elkan_threshold(cost_ratio=None, train_prevalence=None) -> float:
    """Optimal decision threshold from a declared cost ratio, no search.

    Elkan (2001), IJCAI 973-978: predict positive when the posterior reaches

        p* = C_FP / (C_FP + C_FN)

    where C_FP is the cost of a false positive and C_FN of a false negative.
    Passing `cost_ratio` = C_FN / C_FP gives p* = 1 / (1 + cost_ratio).

    With no cost ratio given, it is taken as the inverse class ratio of the
    TRAINING set, n_neg/n_pos = (1-p)/p, which is exactly the assumption
    `class_weight='balanced'` and balanced-accuracy maximization both make.
    Note this is (1-p)/p and NOT 1/p = n_all/n_pos; at p = 0.041 those are
    23.39 and 24.39. The algebra then collapses to

        p* = 1 / (1 + (1-p)/p) = p

    so the threshold IS the training prevalence. A model trained on the
    original 4.1%-active data should threshold near 0.041; one trained on a
    50:50 resampled set should threshold near 0.5. Same rule, different
    training prior, which is why a common 0.5 flatters the resampled models.

    Note `train_prevalence`, not the test prevalence. The scores of an UNDER or
    SMOTE model live on the resampled prior, so feeding the natural test rate
    here would be wrong twice over: use their own training prevalence (0.5), or
    prior-correct the probabilities first.

    IMPORTANT caveat for the manuscript: this is a statement about the TRUE
    posterior P(1|x). RF vote fractions and Dirichlet-GP Monte Carlo averages
    are both miscalibrated under imbalance, so p* is the right threshold for a
    calibrated model and only an approximation here. The distance between the
    empirically selected threshold and p* is therefore a usable miscalibration
    diagnostic rather than an error.
    """
    if cost_ratio is None:
        if train_prevalence is None or not np.isfinite(train_prevalence):
            return float("nan")
        p = float(train_prevalence)
        if not (0.0 < p < 1.0):
            return float("nan")
        cost_ratio = (1.0 - p) / p
    cost_ratio = float(cost_ratio)
    if cost_ratio <= 0 or not np.isfinite(cost_ratio):
        return float("nan")
    return 1.0 / (1.0 + cost_ratio)


def implied_cost_ratio(threshold, train_prevalence=None,
                       deployment_prevalence=None) -> float:
    """C_FN / C_FP implied by a threshold, inverting Elkan's rule.

    On the model's OWN probability scale the ratio is (1-t)/t.

    Mind which ratio that is. (1-p)/p is n_neg/n_pos, NOT 1/p = n_all/n_pos.
    At p = 0.041 those are 23.39 and 24.39, and only the first is the cost
    ratio that `class_weight='balanced'` and balanced-accuracy maximization
    assume. The n_all/n_pos form is a different, slightly larger claim.

    When the model was trained on a resampled prior its probabilities are
    shifted, so (1-t)/t is NOT the cost ratio on the deployment distribution.
    For the same class-conditional densities,

        p'/(1-p') = r * p/(1-p),   r = [p_tr/(1-p_tr)] / [p_dep/(1-p_dep)]

    so thresholding the model's output at t corresponds to a deployment-scale
    cost ratio of r*(1-t)/t. Pass both prevalences to get that; pass neither to
    get the model-scale value. For an ORIG model the two agree, because r = 1.

    Worked example at a deployment prevalence of 0.041:
        ORIG  (p_tr=0.041, r=1.00)  at t=0.041 -> 23.39
        UNDER (p_tr=0.5,  r=23.39)  at t=0.5   -> 23.39
    The same cost assumption, reached by moving the threshold in one case and
    the training prior in the other. Without the r factor the UNDER row reads
    1.00, which is what this function used to return and was wrong.

    Caveat: this is exact only for a calibrated model whose class-conditional
    densities are unchanged by resampling. That holds for random undersampling,
    which draws from the same negative distribution, and only approximately for
    SMOTE, which synthesises new minority points. The models themselves are
    also fit on different samples, so this describes what a threshold MEANS,
    not an equivalence between fitted models.
    """
    t = float(threshold)
    if not np.isfinite(t) or t <= 0.0 or t >= 1.0:
        return float("nan")
    ratio = (1.0 - t) / t
    if train_prevalence is None or deployment_prevalence is None:
        return ratio
    p_tr, p_dep = float(train_prevalence), float(deployment_prevalence)
    if not (0.0 < p_tr < 1.0) or not (0.0 < p_dep < 1.0):
        return float("nan")
    r = (p_tr / (1.0 - p_tr)) / (p_dep / (1.0 - p_dep))
    return r * ratio


def select_threshold(y, score, criterion="mcc", target_recall=0.80,
                     target_ppr=0.20, cost_ratio=None, train_prevalence=None):
    """Pick one threshold from a complete out-of-fold prediction set.

    Never call this on holdout or external predictions: the threshold would
    then be selected on the same data it is evaluated against.

    The five criteria split into two kinds. `mcc` and `balanced_accuracy`
    declare nothing and maximise a statistic on the data, which is convenient
    but asserts no position about the application. `target_recall`,
    `target_ppr` and `cost_ratio` each require declaring something concrete
    about the use case, and are correspondingly easier to defend:

        target_recall  the sensitivity you require; burden falls out
        target_ppr     the testing capacity you have; sensitivity falls out
        cost_ratio     the relative cost of the two errors; both fall out

    Vectorised over the candidate grid via a single sort, so this is cheap even
    with a few thousand candidates. `cost_ratio` needs no search at all.
    """
    criterion = normalize_criterion(criterion)

    # Analytic: determined by the declared costs, independent of these data.
    if criterion == "cost_ratio":
        return elkan_threshold(cost_ratio=cost_ratio,
                               train_prevalence=train_prevalence)

    y = np.asarray(y).reshape(-1).astype(int)
    s = np.asarray(score, dtype=float).reshape(-1)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return float("nan")

    cands = candidate_thresholds(s)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos

    # For each candidate, count predicted positives and true positives among
    # them. Sorting descending and taking cumulative sums gives all of them in
    # one pass.
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    cum_tp = np.concatenate([[0], np.cumsum(y_sorted)])
    # k = number of scores > t, found by binary search on the descending array
    k = np.searchsorted(-s_sorted, -cands, side="left")
    tp = cum_tp[k]
    fp = k - tp
    fn = n_pos - tp
    tn = n_neg - fp

    with np.errstate(divide="ignore", invalid="ignore"):
        recall = tp / n_pos if n_pos else np.zeros_like(tp, dtype=float)
        spec = np.where(n_neg > 0, tn / max(n_neg, 1), np.nan)

    if criterion == "target_recall":
        # Highest threshold still reaching the required sensitivity, i.e. the
        # smallest pool that achieves it.
        ok = np.flatnonzero(recall >= target_recall)
        if len(ok) == 0:
            # Target unreachable: fall back to the most permissive threshold,
            # which is the highest recall this model can produce.
            return float(cands.min())
        return float(cands[ok].max())

    if criterion == "target_ppr":
        # Lowest threshold whose predicted-positive rate stays within the
        # budget. Lower threshold means a larger pool, so the minimum
        # qualifying threshold spends the whole budget and therefore maximises
        # recall subject to it. The dual of target_recall.
        ppr = k / float(len(y))
        ok = np.flatnonzero(ppr <= target_ppr)
        if len(ok) == 0:
            # Budget smaller than one compound: be as conservative as possible.
            return float(cands.max())
        return float(cands[ok].min())

    if criterion == "mcc":
        num = tp.astype(float) * tn - fp.astype(float) * fn
        den = np.sqrt((tp + fp).astype(float) * (tp + fn) * (tn + fp) * (tn + fn))
        score_vec = np.divide(num, den, out=np.zeros_like(num, dtype=float), where=den > 0)
    elif criterion == "balanced_accuracy":
        # Youden's J = sens + spec - 1 = 2*balanced_accuracy - 1, a monotone
        # transform, so maximising either gives the same threshold.
        score_vec = recall + spec - 1.0
    else:
        raise ValueError(f"unknown criterion {criterion!r}; expected one of {CRITERIA}")

    best = np.nanmax(score_vec)
    # Ties: take the highest threshold achieving the best value, i.e. the most
    # conservative rule among equals. A lower threshold with the same MCC only
    # adds false positives.
    tied = np.flatnonzero(np.isclose(score_vec, best, equal_nan=False))
    return float(cands[tied].max())


# ---------------------------------------------------------------------------
# Thresholds from a pooled out-of-fold prediction frame
# ---------------------------------------------------------------------------

def thresholds_from_oof(preds, key_cols=KEY_COLS, criteria=CRITERIA,
                        target_recall=0.80, target_ppr=0.20, cost_ratio=None,
                        score_col=SCORE_COL, label_col=LABEL_COL,
                        train_prev_col="train_prevalence", verbose=True):
    """Select a threshold per (configuration, criterion) from OOF predictions.

    `preds` is the concatenated per-fold validation prediction frame, which
    must carry `iteration` and `fold` columns. Selection happens on each
    iteration's pooled folds; the value carried forward is the median across
    iterations.

    `train_prev_col` holds the prevalence of the TRAINING portion each fold's
    model saw, which the k-fold runners record per row. It is what the
    cost_ratio criterion needs, and it is NOT the same as the prevalence of the
    validation fold: an UNDER model's training set is 50% active while its
    validation fold stays at the natural rate. When the column is absent the
    cost_ratio threshold comes back NaN rather than silently using the wrong
    prevalence.

    Returns (summary, per_iteration):
      summary       one row per key_cols x criterion, with `threshold` (the
                    median), the spread across iterations, and the pooled
                    prevalence.
      per_iteration one row per key_cols x criterion x iteration.

    The spread columns are not bookkeeping. A wide threshold_iqr means the
    chosen operating point moves substantially with the data partition, which
    is itself a result: it quantifies how reproducible the operating point is,
    and is expected to be wider for undersampled models than for models trained
    on the full majority class.
    """
    needed = set(key_cols) | {"iteration", "fold", score_col, label_col}
    missing = needed - set(preds.columns)
    if missing:
        raise ValueError(f"OOF prediction frame missing columns: {sorted(missing)}")

    per_iter_rows = []
    incomplete = []
    for keys, g in preds.groupby(list(key_cols) + ["iteration"], sort=False):
        # Completeness guard: within an iteration each compound must be held
        # out exactly once. Duplicates mean the fold split did not partition,
        # and a threshold chosen on duplicated rows is weighted wrongly.
        if "compound_id" in g.columns:
            if len(g) != g["compound_id"].nunique():
                incomplete.append(keys)
        y = g[label_col].to_numpy()
        s = g[score_col].to_numpy(dtype=float)
        base = dict(zip(list(key_cols) + ["iteration"], keys))
        train_prev = (float(g[train_prev_col].median())
                      if train_prev_col in g.columns else np.nan)
        for crit in criteria:
            crit = normalize_criterion(crit)
            t = select_threshold(y, s, criterion=crit,
                                 target_recall=target_recall,
                                 target_ppr=target_ppr,
                                 cost_ratio=cost_ratio,
                                 train_prevalence=train_prev)
            per_iter_rows.append({
                **base,
                "criterion": crit,
                "threshold": t,
                # What this threshold asserts about relative error costs, so
                # the operating point is readable without the formula.
                "implied_cost_ratio_model_scale": implied_cost_ratio(t),
                "implied_cost_ratio": implied_cost_ratio(
                    t, train_prevalence=train_prev,
                    deployment_prevalence=(float(y.mean()) if len(y) else np.nan)),
                # Distance from the analytic (calibrated-model) threshold. Large
                # values mean the probabilities are miscalibrated relative to
                # what the training prior implies, which is a result in itself.
                "threshold_minus_train_prevalence": (
                    t - train_prev if np.isfinite(t) and np.isfinite(train_prev)
                    else np.nan),
                "train_prevalence": train_prev,
                "elkan_threshold": elkan_threshold(train_prevalence=train_prev),
                "n_oof": len(g),
                "n_actives_oof": int(y.sum()),
                "prevalence_oof": float(y.mean()) if len(y) else np.nan,
                "n_folds": int(g["fold"].nunique()),
            })

    if incomplete and verbose:
        print(f"WARNING: {len(incomplete)} configuration/iteration cells have "
              f"duplicate compounds in their pooled out-of-fold set; the fold "
              f"split did not partition cleanly. First: {incomplete[0]}")

    per_iteration = pd.DataFrame(per_iter_rows)
    if per_iteration.empty:
        return per_iteration, per_iteration

    summary = (per_iteration
               .groupby(list(key_cols) + ["criterion"], as_index=False)
               .agg(threshold=("threshold", "median"),
                    threshold_mean=("threshold", "mean"),
                    threshold_sd=("threshold", "std"),
                    threshold_min=("threshold", "min"),
                    threshold_max=("threshold", "max"),
                    threshold_iqr=("threshold", lambda x: float(
                        np.subtract(*np.percentile(x, [75, 25])))),
                    n_iterations=("threshold", "size"),
                    n_oof=("n_oof", "median"),
                    n_actives_oof=("n_actives_oof", "median"),
                    prevalence_oof=("prevalence_oof", "mean"),
                    train_prevalence=("train_prevalence", "median"),
                    elkan_threshold=("elkan_threshold", "median")))
    # Recomputed from the median threshold rather than averaged, since both are
    # nonlinear in the threshold and the median row is the one that is deployed.
    summary["implied_cost_ratio_model_scale"] = (
        summary["threshold"].map(implied_cost_ratio))
    summary["implied_cost_ratio"] = [
        implied_cost_ratio(t, train_prevalence=ptr, deployment_prevalence=pdep)
        for t, ptr, pdep in zip(summary["threshold"], summary["train_prevalence"],
                                summary["prevalence_oof"])]
    summary["threshold_minus_train_prevalence"] = (
        summary["threshold"] - summary["train_prevalence"])
    return summary, per_iteration


def lookup_threshold(table, criterion, key_cols=KEY_COLS, **keys):  # noqa: C901
    """Fetch one configuration's threshold from a summary table.

    Returns (threshold, note). `threshold` is None when the configuration has
    no CV counterpart, with `note` saying so, so the caller can emit the 0.5
    row and record why the CV row is missing rather than silently substituting
    0.5 and reporting it as a tuned result.
    """
    if table is None or len(table) == 0:
        return None, "no threshold table"
    try:
        criterion = normalize_criterion(criterion)
    except ValueError as exc:
        return None, str(exc)
    mask = table["criterion"] == criterion
    for col in key_cols:
        if col in keys and col in table.columns:
            mask &= table[col] == keys[col]
    hit = table[mask]
    if len(hit) == 0:
        desc = ", ".join(f"{c}={keys.get(c)!r}" for c in key_cols if c in keys)
        return None, f"no CV threshold for {desc} criterion={criterion}"
    if len(hit) > 1:
        return None, f"ambiguous CV threshold ({len(hit)} rows matched)"
    t = float(hit["threshold"].iloc[0])
    if not np.isfinite(t):
        return None, "CV threshold is not finite"
    return t, ""


# ---------------------------------------------------------------------------
# Scoring at an arbitrary threshold
# ---------------------------------------------------------------------------

def metrics_at(y_true, score, threshold, threshold_source, extra=None,
               train_prevalence=None, deployment_prevalence=None):
    """Full metric dict for one threshold, computed from saved probabilities.

    This is the single code path used for every threshold-dependent row in the
    study — the fixed-0.5 rows and the CV-threshold rows, in the k-fold,
    production and external runs alike. Labels are always derived as
    `score > threshold`, so the confusion-matrix metrics and the ranking
    metrics in one row always describe the same classifier.

    ROC_AUC and average_precision are threshold-independent, so they are
    identical across the rows for one model. They are repeated rather than
    omitted so that any single row is self-contained.
    """
    y = np.asarray(y_true).reshape(-1)
    s = np.asarray(score, dtype=float).reshape(-1)
    y_pred = (s > threshold).astype(int)

    m = calculate_binary_classification_metrics(
        y, y_pred, auc_input=s, include_counts=True)
    m["threshold"] = float(threshold)
    m["threshold_source"] = threshold_source
    # Two cost ratios, because they differ for a resampled model.
    #   _model_scale: (1-t)/t, read straight off this model's own threshold.
    #   implied_cost_ratio: corrected to the deployment prior, which is the
    #     cost assumption actually being made. Equal for ORIG, and larger by
    #     the prior-odds ratio for UNDER and SMOTE.
    # At a deployment prevalence of 0.041 a threshold of 0.041 means a missed
    # active is worth 23.4 wasted tests, that being n_neg/n_pos = (1-p)/p.
    m["implied_cost_ratio_model_scale"] = implied_cost_ratio(threshold)
    if deployment_prevalence is None:
        deployment_prevalence = m.get("prevalence")
    m["implied_cost_ratio"] = implied_cost_ratio(
        threshold, train_prevalence=train_prevalence,
        deployment_prevalence=deployment_prevalence)
    m["train_prevalence"] = (float(train_prevalence)
                             if train_prevalence is not None else np.nan)
    m["n_distinct_scores"] = int(len(np.unique(s)))
    m["n_tied_at_threshold"] = int((s == threshold).sum())
    if extra:
        m.update(extra)
    return m


def labels_at(y_true, score, threshold):
    """Hard labels and TP/FP/TN/FN strings at a second threshold.

    Used by the production and external runners to add CV-threshold prediction
    columns alongside the 0.5 columns, so the per-compound files support either
    operating point without re-scoring the models.
    """
    from model_utils import prediction_type  # imported here to avoid a cycle
    s = np.asarray(score, dtype=float).reshape(-1)
    y = np.asarray(y_true).reshape(-1)
    y_pred = (s > threshold).astype(int)
    return y_pred, prediction_type(y, y_pred)


# ---------------------------------------------------------------------------
# Helpers the runners share, so none of them re-implements the 0.5 / CV pair
# ---------------------------------------------------------------------------

def load_threshold_table(path, runner):
    """Read the CV threshold table written by `runner`, or None with a note."""
    import os
    if path and os.path.exists(path):
        table = pd.read_csv(path)
        print(f"loaded {len(table)} CV thresholds from {path}")
        return table
    print(f"NOTE: no threshold table at {path}; writing fixed-0.5 rows only. "
          f"Run {runner} first to produce it.")
    return None


def lookup_cv_threshold(table, criterion, missing, **keys):
    """lookup_threshold that also records and announces a missing entry."""
    t_cv, note = lookup_threshold(table, criterion, **keys)
    if t_cv is None and table is not None:
        missing.append(note)
        print(f"   WARNING: {note}; fixed-0.5 row only")
    return t_cv


def annotate_default_row(row, train_prevalence, threshold=0.5):
    """Label a one-row results frame, scored at the default threshold, so it
    lines up with the CV-threshold rows. Modifies and returns `row`.

    A 0.5 cutoff on a model's own scale asserts a missed active and a wasted
    test cost the same. The deployment-scale value differs for a resampled
    model, so both are recorded (see implied_cost_ratio).
    """
    row['threshold_source'] = f'fixed_{threshold}'
    row['threshold_criterion'] = ''
    row['implied_cost_ratio_model_scale'] = implied_cost_ratio(threshold)
    row['train_prevalence'] = train_prevalence
    row['implied_cost_ratio'] = implied_cost_ratio(
        threshold, train_prevalence=train_prevalence,
        deployment_prevalence=row['prevalence'].iloc[0])
    return row


def cv_threshold_row(y_true, score, t_cv, criterion, train_prevalence, meta):
    """One-row results frame at the CV-selected threshold, from saved
    probabilities, so it goes through the same scoring path as every other
    threshold in the study. `meta` carries the id columns (and any extra
    columns such as n_estimators) copied onto the row."""
    row = metrics_at(y_true, score, t_cv, f'cv_{criterion}',
                     train_prevalence=train_prevalence,
                     extra={**meta, 'threshold_criterion': criterion})
    return pd.DataFrame([row])


def add_cv_label_columns(pred_df, t_cv, score_col=SCORE_COL, label_col=LABEL_COL):
    """Add threshold_cv / prediction_cv / prediction_type_cv to a per-compound
    frame, so it supports either operating point without re-scoring."""
    pred_df['threshold_cv'] = t_cv if t_cv is not None else np.nan
    if t_cv is not None:
        yp, pt = labels_at(pred_df[label_col], pred_df[score_col], t_cv)
        pred_df['prediction_cv'] = yp
        pred_df['prediction_type_cv'] = pt
    return pred_df


def report_missing_thresholds(missing):
    if missing:
        print(f"\nWARNING: {len(missing)} configurations had no CV threshold "
              f"and were written at 0.5 only:")
        for note in missing[:10]:
            print(f"  {note}")


def print_threshold_comparison(results, group_cols, title):
    """Mean metrics per group at 0.5 vs the CV threshold."""
    print(f"\n=== {title}: 0.5 vs CV threshold ===")
    print("(ROC_AUC and average_precision are threshold-free, so they are "
          "identical across the two rows for one model by construction)")
    cols = ['threshold', 'recall', 'specificity', 'precision_defined',
            'enrichment_over_base', 'MCC', 'balanced_accuracy',
            'ROC_AUC', 'average_precision']
    print(results.groupby(list(group_cols) + ['threshold_source'])[cols]
          .mean().round(3).to_string())


def build_thresholded_rows(preds, thr_summary, emit_criteria, key_cols=KEY_COLS,
                           score_col=SCORE_COL, label_col=LABEL_COL,
                           modeling_type=None):
    """Metric rows at 0.5 and at each emitted CV threshold, from saved OOF preds.

    Two aggregation levels per configuration and iteration:
      aggregation='oof_pooled'  the five folds pooled, which is the complete
                                out-of-fold prediction set and the natural CV
                                performance estimate.
      aggregation='fold'        each validation fold on its own, which is what
                                gives a fit-to-fit spread.

    The CV threshold applied here is the median across iterations from
    `thr_summary`, i.e. the single value that would actually be deployed, not a
    per-iteration refit. Applying it back to the same predictions it was
    selected from makes these rows mildly optimistic; they are the CV operating
    point, and the honest out-of-sample numbers are the holdout and external
    runs, which apply this same threshold to data never used in selection.
    """
    # A single validation fold of a small dataset can contain zero actives
    # (NEK9 inhibition holds about 8 per fold), which makes sklearn emit
    # UndefinedMetricWarning for every such row. The metrics themselves are
    # handled correctly — `prevalence` and the TP/FN counts in each row make an
    # empty fold visible, and _safe_metric returns None where a metric cannot
    # be defined — so the warnings would only flood stdout across tens of
    # thousands of derived rows. Filter them here, not in the main fit loop.
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UndefinedMetricWarning)
        warnings.simplefilter("ignore", UserWarning)
        rows = _build_rows(preds, thr_summary, emit_criteria, key_cols,
                           score_col, label_col, modeling_type)
    return pd.DataFrame(rows)


def _build_rows(preds, thr_summary, emit_criteria, key_cols,
                score_col, label_col, modeling_type):
    rows = []
    for keys, g in preds.groupby(list(key_cols) + ["iteration"], sort=False):
        meta = dict(zip(list(key_cols) + ["iteration"], keys))
        lookup_keys = {k: meta[k] for k in key_cols}
        g_train_prev = (float(g["train_prevalence"].median())
                        if "train_prevalence" in g.columns else None)

        sources = [("fixed_0.5", 0.5, "")]
        for crit in emit_criteria:
            crit = normalize_criterion(crit)
            t, note = lookup_threshold(thr_summary, crit, key_cols=key_cols, **lookup_keys)
            if t is None:
                continue
            sources.append((f"cv_{crit}", t, crit))

        units = [("oof_pooled", np.nan, g)]
        units += [("fold", f, gf) for f, gf in g.groupby("fold", sort=True)]

        for agg, fold, unit in units:
            y = unit[label_col].to_numpy()
            s = unit[score_col].to_numpy(dtype=float)
            if len(y) == 0:
                continue
            for src, t, crit in sources:
                rows.append(metrics_at(y, s, t, src,
                                       train_prevalence=g_train_prev,
                                       extra={
                    **meta,
                    "fold": fold,
                    "aggregation": agg,
                    "threshold_criterion": crit,
                    "set": "foldvalidation",
                    **({"modeling_type": modeling_type} if modeling_type else {}),
                }))
    return rows


# Columns every threshold-dependent results file carries, so the k-fold,
# production and external tables can be concatenated and pivoted together.
THRESHOLD_RESULT_COLS = [
    "threshold", "threshold_source", "threshold_criterion",
    "implied_cost_ratio", "implied_cost_ratio_model_scale", "train_prevalence",
    "n_distinct_scores", "n_tied_at_threshold",
]


# ---------------------------------------------------------------------------
# Everything the k-fold runners do once the out-of-fold predictions exist
# ---------------------------------------------------------------------------

def add_threshold_cli_args(parser):
    """The k-fold runners' threshold-selection flags."""
    parser.add_argument("--target-recall", type=float, default=0.80,
                        help="required sensitivity for the target_recall criterion. "
                             "You declare the recall; the testing burden falls out.")
    parser.add_argument("--target-ppr", type=float, default=0.20,
                        help="testing budget as a fraction of the set, for the "
                             "target_ppr criterion. You declare the burden; the "
                             "recall falls out. The dual of --target-recall.")
    parser.add_argument("--cost-ratio", type=float, default=None,
                        help="C_FN/C_FP for the cost_ratio criterion. Omit to derive "
                             "it from the inverse class ratio of each model's own "
                             "training set, which is what class_weight='balanced' "
                             "assumes and which makes the threshold equal the "
                             "training prevalence.")
    parser.add_argument("--emit-criteria", nargs="+", default=["balanced_accuracy"],
                        choices=list(CRITERIA_INPUTS),
                        help="which CV criteria get their own metric rows in the "
                             "thresholded results file. All of them are always "
                             "written to the threshold table, so switching criterion "
                             "later needs no refit.")


def run_threshold_analysis(preds, results_path, modeling_type, args, stamp=None):
    """Select thresholds from the pooled out-of-fold predictions and write them.

    Selection happens on each iteration's pooled five folds, which together
    cover every training compound exactly once. The value carried forward is
    the median across iterations. Thresholds are selected ONLY here, never on
    the holdout or external sets.

    Writes {modeling_type}_kfold_thresholds(.csv|_per_iteration.csv), the
    thresholded results file (0.5 and each emitted CV threshold, per fold and
    pooled) and the fit-to-fit recall spread, and prints the summaries.
    `stamp` adds constant columns (e.g. n_estimators) to the threshold tables
    so the production run can check it against its own settings.
    """
    import os
    thr_summary, thr_per_iter = thresholds_from_oof(
        preds, key_cols=KEY_COLS, criteria=CRITERIA,
        target_recall=args.target_recall, target_ppr=args.target_ppr,
        cost_ratio=args.cost_ratio)
    for k, v in (stamp or {}).items():
        thr_summary[k] = v
        thr_per_iter[k] = v
    thr_summary.to_csv(os.path.join(
        results_path, f"{modeling_type}_kfold_thresholds.csv"), index=False)
    thr_per_iter.to_csv(os.path.join(
        results_path, f"{modeling_type}_kfold_thresholds_per_iteration.csv"), index=False)

    # Written separately from the per-fold fit results so neither file contains
    # duplicated rows: that one is authoritative for the fit diagnostics, this
    # one for comparing operating points.
    thresholded = build_thresholded_rows(
        preds, thr_summary, emit_criteria=args.emit_criteria,
        key_cols=KEY_COLS, modeling_type=modeling_type)
    thresholded.to_csv(os.path.join(
        results_path, f"all_{modeling_type}_kfold_val_results_thresholded.csv"), index=False)

    print("\n=== CV-selected thresholds (median across iterations) ===")
    for crit in args.emit_criteria:
        sub = thr_summary[thr_summary.criterion == crit]
        if sub.empty:
            continue
        print(f"\ncriterion = {crit}")
        print(sub.groupby(['feat_type', 'strategy', 'model_spec'])
              [['threshold', 'threshold_iqr', 'threshold_min', 'threshold_max',
                'train_prevalence', 'elkan_threshold',
                'threshold_minus_train_prevalence', 'implied_cost_ratio']]
              .mean().round(4).to_string())

    pooled = thresholded[thresholded.aggregation == 'oof_pooled']
    if len(pooled):
        print_threshold_comparison(pooled, ['feat_type', 'strategy', 'model_spec'],
                                   'pooled out-of-fold performance')

    # Fit-to-fit spread of recall: ORIG and UNDER see the SAME data partitions,
    # so the split contribution is common to both arms and a comparable spread
    # bounds how much variance the undersampling realization itself adds.
    per_fold = thresholded[thresholded.aggregation == 'fold']
    if len(per_fold):
        spread = (per_fold[per_fold.prevalence > 0]
                  .groupby(['feat_type', 'strategy', 'model_spec', 'threshold_source'])
                  ['recall'].agg(['mean', 'std', 'size']).round(3))
        spread.to_csv(os.path.join(results_path, f"{modeling_type}_kfold_fit_to_fit_spread.csv"))
        print("\n=== fit-to-fit recall spread across folds (empty folds excluded) ===")
        print(spread.to_string())
    return thr_summary, thresholded
