import warnings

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


def rf_predict(model, x_input, threshold=0.5):
    """RF counterpart of Trainer.predict in GP_functions: same outputs, same shapes.

    sklearn's and imblearn's predict() take no threshold. They return
    argmax(predict_proba), which for two classes is (pred_prob_class1 > 0.5)
    with exact ties going to class 0. This applies the same rule at any
    threshold, so threshold=0.5 reproduces model.predict() and the GP and RF
    labels follow one definition: class 1 iff pred_prob_class1 > threshold.

    Returns:
        class_pred (np.ndarray): Predicted labels, [n_points].
        probabilities (np.ndarray): Class probabilities, [2, n_points].
        prob_stds (np.ndarray): Std across trees of the tree-level class
            probabilities, [2, n_points]. This is the RF uncertainty (UQ)
            measure, the analogue of the std across GP posterior draws. For
            two classes each tree has p0 = 1 - p1, so both rows are identical.
        entropy (np.ndarray): Predictive entropy, [n_points].
        se (np.ndarray): prob_stds / sqrt(n_trees), [2, n_points]. The standard
            error of the forest's averaged probability when the trees are
            treated as draws, the analogue of the GP's Monte Carlo standard
            error. It is a measure of how stable the averaged probability is,
            not of model uncertainty, and shrinks as trees are added.
    """
    prob = model.predict_proba(x_input)
    if prob.shape[1] != 2:
        raise ValueError(f"expected two classes, got {prob.shape[1]}")
    probabilities = prob.T
    prob_safe = np.clip(prob, 1e-12, 1.0)
    entropy = -(prob_safe * np.log(prob_safe)).sum(axis=1)

    std1 = _rf_tree_prob_std(model, x_input, target_class=1)
    prob_stds = np.vstack([std1, std1])
    se = prob_stds / np.sqrt(float(len(model.estimators_)))

    class_pred = (probabilities[1] > threshold).astype(int)
    return class_pred, probabilities, prob_stds, entropy, se


def rf_results(model, x_input, y_true, printout=False, threshold=0.5):
    """Make predictions and get probabilities.

    @params
    model: fitted model (fitted to train set)
    x_input, y_true: arrays of features and true labels
    printout: whether to print performance metrics
    threshold: decision threshold; class 1 iff pred_prob_class1 > threshold
    @returns (metrics_dict, pred_dict), laid out like Trainer.gp_results
    """
    y_pred, probabilities, prob_stds, entropy, se = rf_predict(
        model, x_input, threshold=threshold)
    pred_prob_class1 = probabilities[1]

    if threshold == 0.5:
        # At the default threshold this must reproduce the library's own labels.
        n_disagree = int((y_pred != model.predict(x_input)).sum())
        if n_disagree:
            warnings.warn(
                f"{n_disagree} labels differ from model.predict() at threshold "
                f"0.5; expected only float-rounding edge cases.", RuntimeWarning)

    pred_type = prediction_type(y_true, y_pred)

    metrics_dict = calculate_binary_classification_metrics(
        y_true,
        y_pred,
        auc_input=pred_prob_class1,
        include_counts=True,
        )
    metrics_dict['threshold'] = float(threshold)
    metrics_dict['n_estimators'] = int(len(getattr(model, "estimators_", [])))
    # Labels within two standard errors of the boundary could flip with a
    # different forest seed.
    metrics_dict['n_prob_fragile'] = int(
        (np.abs(pred_prob_class1 - threshold) < 2 * se[1]).sum())
    metrics_dict['frac_prob_fragile'] = float(
        metrics_dict['n_prob_fragile'] / max(len(pred_prob_class1), 1))
    # Ranking resolution: with few trees many compounds share a score, which
    # caps how well any early-retrieval metric can be estimated.
    metrics_dict['n_distinct_scores'] = int(len(np.unique(pred_prob_class1)))
    metrics_dict['n_tied_at_threshold'] = int((pred_prob_class1 == threshold).sum())

    if printout:
        print_metrics(metrics_dict)

    pred_dict = {
        'true_label': y_true,
        'prediction': y_pred,
        'pred_prob_class0': probabilities[0],
        'pred_prob_class1': pred_prob_class1,
        'pred_prob_std_class1': prob_stds[1],
        'prob_se_class1': se[1],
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
