import numpy as np
import pandas as pd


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
    return perf_df.assign(subset=subset, **metrics)
