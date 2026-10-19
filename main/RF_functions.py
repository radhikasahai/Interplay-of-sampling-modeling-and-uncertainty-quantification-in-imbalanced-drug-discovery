import numpy as np
from sklearn.ensemble import RandomForestClassifier
from imblearn.ensemble import BalancedRandomForestClassifier
from model_utils import timing, prediction_type, print_metrics, calculate_binary_classification_metrics, METRIC_COLS

# Columns that must never reach the feature matrix. pct_binding /
# pct_inhibition are what `active` is thresholded from, so their presence is
# label leakage. Mirrors FORBIDDEN_FEATURE_COLS in GP_functions.
FORBIDDEN_FEATURE_COLS = {
    "pct_binding", "pct_inhibition", "active", "fold", "subset",
    "NEK", "compound_id", "base_rdkit_smiles",
}


def feature_columns(df, nonfeat_cols):
    """Feature column names in DataFrame order, with leakage and dtype guards."""
    cols = [c for c in df.columns if c not in set(nonfeat_cols)]
    leaked = sorted(set(cols) & FORBIDDEN_FEATURE_COLS)
    if leaked:
        raise ValueError(
            f"these columns would be used as features but must not be: {leaked}. "
            f"Add them to nonfeat_cols (or drop them upstream)."
        )
    bad = [c for c in cols if not np.issubdtype(df[c].dtype, np.number)]
    if bad:
        raise ValueError(f"non-numeric feature columns: {bad[:10]}")
    return cols


def _rf_tree_prob_std(model, x_input, target_class=1):
    """Per-sample RF uncertainty: std of the tree-level class-1 probabilities.

    Note for the manuscript: for two classes each tree's p0 = 1 - p1, so
    std(p0) == std(p1) identically. There is no separate "uncertainty of the
    predicted class" to compute, and any Methods text describing one should be
    cut. This returns the class-1 dispersion, which is the only quantity there
    is.

    Resolution is bounded by n_estimators: with 100 trees the per-tree
    probabilities and hence this std come in coarse steps, which also produces
    many exact ties in `predict_proba` and blunts ranking metrics. Prefer
    >= 1000 trees, and keep the value identical between the k-fold and
    production runs.
    """
    x_values = x_input.to_numpy() if hasattr(x_input, "to_numpy") else x_input
    tree_probs = []
    for estimator in model.estimators_:
        est_prob = estimator.predict_proba(x_values)
        est_classes = estimator.classes_
        if target_class in est_classes:
            class_idx = int(np.where(est_classes == target_class)[0][0])
            tree_probs.append(est_prob[:, class_idx])
        else:
            # If a bootstrap sample had no positives, treat class-1 prob as 0 for that tree.
            tree_probs.append(np.zeros(x_values.shape[0], dtype=float))

    tree_prob_matrix = np.vstack(tree_probs)
    return tree_prob_matrix.std(axis=0)


def rf_results(model, x_input, y_true, printout=False, threshold=0.5):
    """Make predictions and get probabilities.

    The predicted label is derived from the probability, not from
    `model.predict()`. sklearn's `predict` is `np.argmax(predict_proba)`, which
    breaks exact ties toward class 0, so it disagreed with
    (pred_prob_class1 >= 0.5) on every row sitting exactly at 0.5. Small in
    count, but it meant the confusion-matrix metrics and the ROC-AUC in the
    same results row described slightly different classifiers.

    @params
    model: fitted model (fitted to train set)
    x_input, y_true: arrays of features and true labels
    printout: whether to print performance metrics
    threshold: decision threshold applied to pred_prob_class1
    @returns (metrics_dict, pred_dict)

    Per-sample tree-dispersion uncertainty is always computed.
    """
    prob = model.predict_proba(x_input)
    if prob.shape[1] != 2:
        raise ValueError(f"expected two classes, got {prob.shape[1]}")
    prob_safe = np.clip(prob, 1e-12, 1.0)
    entropy = -(prob_safe * np.log(prob_safe)).sum(axis=1)

    # Label from the probability, consistently with every threshold-free metric.
    y_pred = (prob[:, 1] >= threshold).astype(int)

    prob_std_class1 = _rf_tree_prob_std(model, x_input, target_class=1)
    pred_type = prediction_type(y_true, y_pred)

    metrics_dict = calculate_binary_classification_metrics(
        y_true,
        y_pred,
        auc_input=prob[:, 1],
        include_counts=True,
        )
    metrics_dict['threshold'] = float(threshold)
    metrics_dict['n_estimators'] = int(len(getattr(model, "estimators_", [])))
    # Ranking resolution: with few trees many compounds share a score, which
    # caps how well any early-retrieval metric can be estimated.
    metrics_dict['n_distinct_scores'] = int(len(np.unique(prob[:, 1])))
    metrics_dict['n_tied_at_threshold'] = int((prob[:, 1] == threshold).sum())

    if printout:
        print_metrics(metrics_dict)

    pred_dict = {
        'true_label': y_true,
        'prediction': y_pred,
        'pred_prob_class0': prob[:, 0],
        'pred_prob_class1': prob[:, 1],
        'pred_prob_std_class1': prob_std_class1,
        'pred_entropy': entropy,
        'prediction_type': pred_type
    }

    return metrics_dict, pred_dict


@timing
def rf_models(model, train_x, train_y, test_x, test_y, printout=False,
              threshold=0.5, score_train=True):
    """Fit a RF model, make predictions, get probabilities.

    @params:
    model: RF model object (not yet fitted)
    train_x/train_y, test_x/test_y: np arrays
    printout: whether to print performance metrics
    threshold: decision threshold applied to pred_prob_class1
    score_train: whether to also score the training set. Set False in the
        k-fold loop, where the training metrics are discarded; per-tree
        dispersion over a 2400-row SMOTE training set is the slow part.
    @returns: model, train_metrics, test_metrics, train_preds, test_preds
        (train_metrics and train_preds are None when score_train=False)
    """
    model.fit(train_x, train_y)

    if score_train:
        train_metrics, train_preds = rf_results(
            model, train_x, train_y,
            printout=printout, threshold=threshold)
    else:
        train_metrics, train_preds = None, None

    test_metrics, test_preds = rf_results(
        model, test_x, test_y,
        printout=printout, threshold=threshold)

    return model, train_metrics, test_metrics, train_preds, test_preds
