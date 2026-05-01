import pandas as pd
from functools import wraps
from time import time
from sklearn.ensemble import RandomForestClassifier
from imblearn.ensemble import BalancedRandomForestClassifier
from model_utils import calculate_binary_classification_metrics, prediction_type

def timing(f):
    @wraps(f)
    def wrap(*args, **kw):
        ts = time()
        result = f(*args, **kw)
        te = time()
        print('func:%r  took: %2.4f sec' % (f.__name__,  te-ts))
        return result
    return wrap


def rf_results(model, x_input, true_labels, printout=False): 
    """Make predictions and get probabilities
    @params
    model: fitted model (fitted to train set)
    x_data, true_labels: NumPy arrays containing the data and true labels for either train or test set
    printout: boolean, whether to print performance metrics
    @returns dictionary of predicted results and performance metrics
    """
    pred = model.predict(x_input)
    prob = model.predict_proba(x_input)
    pred_type= prediction_type(true_labels, pred)

    metrics = calculate_binary_classification_metrics(true_labels, pred, auc_input=prob[:, 1])

    if printout: 
        spec = metrics['specificity']
        acc = metrics['accuracy']
        precision = metrics['precision']
        recall = metrics['recall']
        cm = metrics['cm']
        spec_str = f"{spec:.4f}" if spec is not None else "None"
        acc_str = f"{acc:.4f}" if acc is not None else "None"
        precision_str = f"{precision:.4f}" if precision is not None else "None"
        recall_str = f"{recall:.4f}" if recall is not None else "None"
        print(
            f"accuracy: {acc_str}, precision: {precision_str}, "
            f"recall: {recall_str}, specificity: {spec_str}, cm: {cm}"
        )

    results_dict = dict(metrics)
    results_dict['cm'] = [metrics['cm']]

    pred_dict = {
        'true_label': true_labels,
        'prediction': pred,
        'prob_class0': prob[:, 0],
        'prob_class1': prob[:, 1],
        'prediction_type': pred_type
    }
  
    return results_dict, pred_dict
    

@timing
def rf_models(model, train_x,train_y , test_x, test_y, printout=False):
    """Fit a RF model, make predictions, get probabilities
    @params: 
    model: RF model object (not yet fitted)
    x_data,y_data: np arrays
    printout: boolean, whether to print performance metrics
    @returns: model and dictionaries of train and test results 
    """
    model.fit(train_x,train_y )
    train_results, train_preds = rf_results(model, train_x,train_y )
    test_results, test_preds = rf_results(model, test_x, test_y)
    if printout: 
        print(f"acc: {train_results['accuracy']:.3f}, precision: {train_results['precision']:.3f}, recall: {train_results['recall']:.3f}, spec: {train_results['specificity']:.3f}")
        print(f"acc: {test_results['accuracy']:.3f}, precision: {test_results['precision']:.3f}, recall: {test_results['recall']:.3f}, spec: {test_results['specificity']:.3f}")
    return model, train_results, test_results, train_preds, test_preds