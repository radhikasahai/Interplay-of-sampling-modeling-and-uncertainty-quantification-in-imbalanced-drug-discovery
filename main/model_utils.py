import numpy as np
import pandas as pd
from functools import wraps
from time import time
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
)


def timing(f):
    @wraps(f)
    def wrap(*args, **kw):
        ts = time()
        result = f(*args, **kw)
        te = time()
        print('func:%r  took: %2.4f sec' % (f.__name__,  te-ts))
        return result
    return wrap


def to_numpy(x):
    """Convert tensors/series/arrays to a NumPy array for downstream tabular operations."""
    if hasattr(x, "detach") and hasattr(x, "cpu"):
        return x.detach().cpu().numpy()
    if isinstance(x, pd.Series):
        return x.to_numpy()
    return np.asarray(x)


def calculate_metrics(y_true, y_pred):
    y_true = pd.Series(y_true) if not isinstance(y_true, pd.Series) else y_true
    y_pred = pd.Series(y_pred) if not isinstance(y_pred, pd.Series) else y_pred

    tp = np.sum((y_true == 1) & (y_pred == 1))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))

    return tp, tn, fp, fn


def specificity_score(tn, fp):
    denom = tn + fp
    if denom == 0:
        return None
    return tn / denom


def enrichment_over_base(tp, tn, fp, fn):
    """Precision divided by the active base rate: the fold-enrichment of a
    model's positive predictions over picking compounds at random.

    Returns (enrichment, precision, prevalence, n_predicted_positive).

    Both precision and enrichment are None when the model predicts no
    positives, because TP/(TP+FP) is 0/0 and undefined, not zero. This differs
    from sklearn's precision_score, which returns 0.0 in that case; averaging
    those zeros across datasets understates nothing and overstates nothing, it
    simply reports a quantity that does not exist. 'Enrichment is undefined
    because the model returns no positive predictions' is the informative
    statement, so n_predicted_positive is returned alongside to make the
    denominator visible.

    Interpretation: 1.0 is no better than random selection at the test set's
    own prevalence; below 1.0 is worse than random. Unlike precision,
    enrichment is comparable across datasets of differing prevalence, so use
    it for any cross-dataset mean and report precision per dataset.
    """
    tp, tn, fp, fn = int(tp), int(tn), int(fp), int(fn)
    n = tp + tn + fp + fn
    n_pred_pos = tp + fp
    prevalence = (tp + fn) / n if n else None
    if n_pred_pos == 0:
        return None, None, prevalence, 0
    precision = tp / n_pred_pos
    if not prevalence:
        return None, precision, prevalence, n_pred_pos
    return precision / prevalence, precision, prevalence, n_pred_pos


# Metric columns written to every results file, in order. Shared by the k-fold,
# production and external runners so a metric added to
# calculate_binary_classification_metrics is not silently dropped by a
# hand-written column subset.
METRIC_COLS = [
    "cm", "TN", "FP", "FN", "TP",
    "recall", "1-specificity", "specificity", "accuracy",
    "precision", "precision_defined", "n_predicted_positive", "prevalence",
    "enrichment_over_base",
    "f1", "MCC", "balanced_accuracy",
    "ROC_AUC", "average_precision", "average_precision_over_base",
]


def prediction_type(true_labels, y_pred):
    return np.where(
        (true_labels == 0) & (y_pred == 0),
        "TN",
        np.where(
            (true_labels == 0) & (y_pred == 1),
            "FP",
            np.where(
                (true_labels == 1) & (y_pred == 0),
                "FN",
                np.where((true_labels == 1) & (y_pred == 1), "TP", "error"),
            ),
        ),
    )


def _safe_metric(metric_fn, *args):
    try:
        return metric_fn(*args)
    except ValueError:
        return None


def calculate_binary_classification_metrics(y_true, y_pred, auc_input=None, include_counts=False):
    """Calculate a consistent set of binary classification metrics from labels and a score input."""
    y_true_np = to_numpy(y_true).reshape(-1)
    y_pred_np = to_numpy(y_pred).reshape(-1)

    tp, tn, fp, fn = calculate_metrics(y_true_np, y_pred_np)
    specificity = specificity_score(tn, fp)
    spec_minus_1 = (1 - specificity) if specificity is not None else None
    auc_values = y_pred_np if auc_input is None else to_numpy(auc_input).reshape(-1)
    cm_flat = [int(tn), int(fp), int(fn), int(tp)]

    enrich, precision_defined, prevalence, n_pred_pos = enrichment_over_base(tp, tn, fp, fn)

    metrics = {
        "accuracy": _safe_metric(accuracy_score, y_true_np, y_pred_np),
        # sklearn's precision: 0.0 when nothing is predicted positive
        "precision": _safe_metric(precision_score, y_true_np, y_pred_np),
        # same quantity, but None rather than 0.0 when undefined; prefer this
        # for cross-dataset means
        "precision_defined": precision_defined,
        "n_predicted_positive": n_pred_pos,
        "prevalence": prevalence,
        "enrichment_over_base": enrich,
        "recall": _safe_metric(recall_score, y_true_np, y_pred_np),
        "specificity": specificity,
        "1-specificity": spec_minus_1,
        "f1": _safe_metric(f1_score, y_true_np, y_pred_np),
        "ROC_AUC": _safe_metric(roc_auc_score, y_true_np, auc_values),
        # Average precision: the threshold-free counterpart to precision. Its
        # no-skill baseline IS the prevalence, so raw AP is not comparable
        # across datasets of differing prevalence; average_precision_over_base
        # is (AP / prevalence) and is.
        "average_precision": _safe_metric(average_precision_score, y_true_np, auc_values),
        "MCC": _safe_metric(matthews_corrcoef, y_true_np, y_pred_np),
        "balanced_accuracy": _safe_metric(balanced_accuracy_score, y_true_np, y_pred_np),
        "cm": [cm_flat],
    }
    ap = metrics["average_precision"]
    metrics["average_precision_over_base"] = (
        ap / prevalence if (ap is not None and prevalence) else None)

    if include_counts:
        metrics.update({"TN": tn, "FN": fn, "FP": fp, "TP": tp})

    return metrics


def print_metrics(metrics):
    spec = metrics['specificity']
    acc = metrics['accuracy']
    precision = metrics['precision']
    recall = metrics['recall']
    enrich = metrics.get('enrichment_over_base')
    ap = metrics.get('average_precision')
    cm = metrics['cm'][0]
    spec_str = f"{spec:.4f}" if spec is not None else "None"
    acc_str = f"{acc:.4f}" if acc is not None else "None"
    precision_str = f"{precision:.4f}" if precision is not None else "None"
    recall_str = f"{recall:.4f}" if recall is not None else "None"
    enrich_str = f"{enrich:.2f}" if enrich is not None else "undefined"
    ap_str = f"{ap:.4f}" if ap is not None else "None"
    print(
        f"accuracy: {acc_str}, precision: {precision_str}, "
        f"recall: {recall_str}, specificity: {spec_str}, "
        f"AP: {ap_str}, enrichment: {enrich_str}, cm: {cm}"
    )
