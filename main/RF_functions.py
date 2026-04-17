import pandas as pd
import numpy as np
from functools import wraps
from time import time
from sklearn.metrics import accuracy_score, balanced_accuracy_score,precision_score, f1_score, roc_auc_score, recall_score, confusion_matrix, matthews_corrcoef
from sklearn.ensemble import RandomForestClassifier
from imblearn.ensemble import BalancedRandomForestClassifier

def timing(f):
    @wraps(f)
    def wrap(*args, **kw):
        ts = time()
        result = f(*args, **kw)
        te = time()
        print('func:%r  took: %2.4f sec' % (f.__name__,  te-ts))
        return result
    return wrap


def calculate_metrics(y_true, y_pred): 
    y_true = pd.Series(y_true) if not isinstance(y_true, pd.Series) else y_true
    y_pred = pd.Series(y_pred) if not isinstance(y_pred, pd.Series) else y_pred
    
    tp = np.sum((y_true == 1) & (y_pred == 1))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    
    return tp, tn, fp, fn   


def specificity_score(tn, fp):
    val = (tn/(tn+fp))
    return val


def prediction_type(true_labels, y_pred): 
    return np.where((true_labels == 0) & (y_pred == 0), 'TN',
             np.where((true_labels == 0) & (y_pred == 1), 'FP',
                      np.where((true_labels == 1) & (y_pred == 0), 'FN',
                               np.where((true_labels == 1) & (y_pred == 1), 'TP', 'error'))))     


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

    try:
        tp, tn, fp, fn = calculate_metrics(true_labels, pred)
    except ValueError:
        tp, tn, fp, fn = None, None, None, None

    try:
        acc = accuracy_score(true_labels, pred)
    except ValueError:
        acc = None

    try:
        precision = precision_score(true_labels, pred)
    except ValueError:
        precision = None

    try:
        recall = recall_score(true_labels, pred)
    except ValueError:
        recall = None

    try:
        f1 = f1_score(true_labels, pred)
    except ValueError:
        f1 = None

    try:
        roc_auc = roc_auc_score(true_labels, prob[:,1])
    except ValueError:
        roc_auc = None

    try:
        mcc = matthews_corrcoef(true_labels, pred)
    except ValueError:
        mcc = None

    try:
        bal_acc = balanced_accuracy_score(true_labels, pred)
    except ValueError:
        bal_acc = None

    try: 
        specificity = specificity_score(tn, fp)
        spec_minus_1 = 1-specificity
    except ValueError:
        specificity = None
        spec_minus_1 = None

    if printout: 
        print(f'accuracy: {acc:.3f}, precision: {precision:.3f}, recall: {recall:.3f}, specificity: {specificity:.3f}')

    results_dict = {
        'accuracy': acc,
        'precision': precision,
        'recall': recall,
        'specificity':specificity,
        '1-specificity':spec_minus_1,
        'f1': f1, 
        'ROC_AUC': roc_auc,
        'MCC': mcc,
        'balanced_accuracy': bal_acc,
        'cm': [[tn, fp, fn, tp]]
    }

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