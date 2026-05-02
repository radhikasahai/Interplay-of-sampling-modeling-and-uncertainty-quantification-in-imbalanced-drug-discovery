import pandas as pd
from functools import wraps
from time import time
from sklearn import metrics
from sklearn.ensemble import RandomForestClassifier
from imblearn.ensemble import BalancedRandomForestClassifier
from model_utils import *


def rf_results(model, x_input, y_true, printout=False): 
    """Make predictions and get probabilities
    @params
    model: fitted model (fitted to train set)
    x_data, y_true: NumPy arrays containing the data and true labels for either train or test set
    printout: boolean, whether to print performance metrics
    @returns dictionary of predicted results and performance metrics
    """
    y_pred = model.predict(x_input)
    prob = model.predict_proba(x_input)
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
        'prediction_type': pred_type
    }
  
    return metrics_dict, pred_dict
    

@timing
def rf_models(model, train_x, train_y, test_x, test_y, printout=False):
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