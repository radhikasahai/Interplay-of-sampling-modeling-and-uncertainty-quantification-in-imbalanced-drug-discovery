import numpy as np
from sklearn.ensemble import RandomForestClassifier
from imblearn.ensemble import BalancedRandomForestClassifier
from model_utils import timing, prediction_type, print_metrics, calculate_binary_classification_metrics


def _rf_tree_prob_std(model, x_input, target_class=1):
    """Estimate per-sample RF uncertainty as std of tree-level class probabilities."""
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


def rf_results(model, x_input, y_true, printout=False, compute_uq=True): 
    """Make predictions and get probabilities
    @params
    model: fitted model (fitted to train set)
    x_data, y_true: NumPy arrays containing the data and true labels for either train or test set
    printout: boolean, whether to print performance metrics
    compute_uq: boolean, whether to compute per-sample tree-dispersion uncertainty
    @returns dictionary of predicted results and performance metrics
    """
    y_pred = model.predict(x_input)
    prob = model.predict_proba(x_input)
    prob_safe = np.clip(prob, 1e-12, 1.0)
    entropy = -(prob_safe * np.log(prob_safe)).sum(axis=1)

    if compute_uq:
        prob_std_class1 = _rf_tree_prob_std(model, x_input, target_class=1)
    else:
        prob_std_class1 = np.full(prob.shape[0], np.nan, dtype=float)
    pred_type= prediction_type(y_true, y_pred)

    metrics_dict = calculate_binary_classification_metrics(
        y_true, 
        y_pred, 
        auc_input=prob[:, 1],
        include_counts=True,
        )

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
def rf_models(model, train_x, train_y, test_x, test_y, printout=False, compute_uq=True):
    """Fit a RF model, make predictions, get probabilities
    @params: 
    model: RF model object (not yet fitted)
    x_data,y_data: np arrays
    printout: boolean, whether to print performance metrics
    compute_uq: boolean, whether to compute per-sample tree-dispersion uncertainty
    @returns: model and dictionaries of train and test results 
    """
    model.fit(train_x,train_y)

    train_metrics, train_preds = rf_results(model, train_x, train_y, compute_uq=compute_uq, printout=printout)
    test_metrics, test_preds = rf_results(model, test_x, test_y, compute_uq=compute_uq, printout=printout)
    
    return model, train_metrics, test_metrics, train_preds, test_preds