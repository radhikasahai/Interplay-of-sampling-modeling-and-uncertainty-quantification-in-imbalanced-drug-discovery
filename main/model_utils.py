import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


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


def build_perf_df(observed_pred, pred_means, probabilities, prob_stds, true_labels, metrics, subset):
    """Build a per-sample performance DataFrame and append scalar metric columns."""
    mean_np = to_numpy(observed_pred.mean)
    var_np = to_numpy(observed_pred.variance)
    probs_np = to_numpy(probabilities)
    prob_stds_np = to_numpy(prob_stds)
    true_np = to_numpy(true_labels).reshape(-1)
    pred_np = to_numpy(pred_means.max(0)[1])

    perf_df = pd.DataFrame(
        {
            "mean_pred_class0": mean_np[0, :],
            "mean_pred_class1": mean_np[1, :],
            "true_label": true_np,
            "prediction": pred_np,
            "var_pred_class0": var_np[0, :],
            "var_pred_class1": var_np[1, :],
            "pred_prob_class0": probs_np[0, :],
            "pred_prob_class1": probs_np[1, :],
            "pred_prob_std_class0": prob_stds_np[0, :],
            "pred_prob_std_class1": prob_stds_np[1, :],
        }
    )
    perf_df = perf_df.assign(subset=subset)

    for key, value in metrics.items():
        if key == "cm":
            # Keep full confusion-matrix list in each row cell, not expanded across rows.
            cm_value = value
            if isinstance(value, list) and len(value) == 1 and isinstance(value[0], list):
                cm_value = value[0]
            perf_df[key] = [cm_value] * len(perf_df)
        else:
            perf_df[key] = value

    return perf_df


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
        "cm": cm_flat,
    }

    if include_counts:
        metrics.update({"TN": tn, "FN": fn, "FP": fp, "TP": tp})

    return metrics
