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

    metrics = {
        "accuracy": _safe_metric(accuracy_score, y_true_np, y_pred_np),
        "precision": _safe_metric(precision_score, y_true_np, y_pred_np),
        "recall": _safe_metric(recall_score, y_true_np, y_pred_np),
        "specificity": specificity,
        "1-specificity": spec_minus_1,
        "f1": _safe_metric(f1_score, y_true_np, y_pred_np),
        "ROC_AUC": _safe_metric(roc_auc_score, y_true_np, auc_values),
        "MCC": _safe_metric(matthews_corrcoef, y_true_np, y_pred_np),
        "balanced_accuracy": _safe_metric(balanced_accuracy_score, y_true_np, y_pred_np),
        "cm": [cm_flat],
    }

    if include_counts:
        metrics.update({"TN": tn, "FN": fn, "FP": fp, "TP": tp})

    return metrics


def print_metrics(metrics):
    spec = metrics['specificity']
    acc = metrics['accuracy']
    precision = metrics['precision']
    recall = metrics['recall']
    cm = metrics['cm'][0]
    spec_str = f"{spec:.4f}" if spec is not None else "None"
    acc_str = f"{acc:.4f}" if acc is not None else "None"
    precision_str = f"{precision:.4f}" if precision is not None else "None"
    recall_str = f"{recall:.4f}" if recall is not None else "None"
    print(
        f"accuracy: {acc_str}, precision: {precision_str}, "
        f"recall: {recall_str}, specificity: {spec_str}, cm: {cm}"
    )