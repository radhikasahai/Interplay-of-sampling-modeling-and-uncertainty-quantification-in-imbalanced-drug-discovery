import pandas as pd
import numpy as np

import sys
from functools import wraps
from time import time
from imblearn.over_sampling import SMOTEN, ADASYN, SMOTE
from sklearn.metrics import accuracy_score, balanced_accuracy_score,precision_score, f1_score, roc_auc_score, roc_curve, precision_recall_curve, auc, recall_score, confusion_matrix,matthews_corrcoef

import imblearn as imb

from sklearn.metrics import confusion_matrix
import itertools
from sklearn.metrics import accuracy_score, precision_score, f1_score, roc_auc_score, roc_curve, precision_recall_curve, auc, recall_score, confusion_matrix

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
def add_cm(df): 
    true_labels = df['true_label'] 
    predictions = df['prediction']
    cm = confusion_matrix(true_labels, predictions )
    cm_flattened = cm.flatten().tolist()
    df['cm'] = [cm_flattened]* len(df)
    return df


def prediction_type(true_labels, y_pred): 
    if (true_labels == 0 and y_pred == 0): 
        return 'TN'
    elif (true_labels == 0 and y_pred == 1): 
        return 'FP'
    elif (true_labels == 1 and y_pred ==0): 
        return 'FN'
    elif (true_labels == 1 and y_pred ==1): 
        return 'TP'
    else: 
        return 'error'     

def rf_results(model, x_input, true_labels, printout=False): 
    """Make predictions adn get probabilities
    @params
    model: fitted model (fitted to train set)
    x_data, y_data: np arrays
    @returns dictionary of predicted results and performance metrics
    """
    pred = model.predict(x_input)
    tp, tn, fp, fn = calculate_metrics(true_labels, pred)
    acc = accuracy_score(true_labels, pred)
    precision = precision_score(true_labels, pred)
    recall = recall_score(true_labels, pred)
    f1 = f1_score(true_labels, pred)
    roc_auc = roc_auc_score(true_labels, pred)
    specificity = specificity_score(tn, fp)
    prob = model.predict_proba(x_input) 
    mcc = matthews_corrcoef(true_labels, pred) 
    bal_acc = balanced_accuracy_score(true_labels, pred)
    spec_minus_1 = 1-specificity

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
        roc_auc = roc_auc_score(true_labels, pred)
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
        specificity = tn / (tn + fp)
    except ValueError:
        specificity = None
            
    if printout: 
        print(f'accuracy: {acc:.3f}, precision: {precision:.3f}, recall: {recall:.3f}, specificity: {specificity:.3f}')

    results_dict = {
        'prediction': pred,
        'accuracy': acc,
        'precision': precision,
        'recall': recall,
        'specificity':specificity,
        '1-specificity':spec_minus_1,
        'f1': f1, 'ROC_AUC': roc_auc,
        'MCC': mcc,'balanced_accuracy': bal_acc,
        'prob_class0': prob[:, 0],
        'prob_class1': prob[:, 1], 
        'true_label':true_labels

    }
    results_df = pd.DataFrame(results_dict)
    results_df = add_cm(results_df)
    tp, tn, fp, fn = calculate_metrics(true_labels, results_df['prediction'])
    results_df['TN'] = tn  
    results_df['FN'] = fn
    results_df['FP'] = fp 
    results_df['TP'] = tp   
    results_df['prediction_type'] = results_df.apply(lambda x: prediction_type(x['true_label'], x['prediction']), axis=1)  
    return results_df 
    # return {'prediction': pred,'accuracy' : acc, 'precision' :precision, 'recall' :recall, 
    #         'specificity': specificity,'f1':f1,'ROC_AUC': roc_auc,
    #         'MCC': mcc,'balanced_accuracy': bal_acc,'probability' :prob, '1-specificity':spec_minus_1 }

@timing
def rf_models(model, train_x,train_y , test_x, test_y,printout=False):
    """Fit a RF model, make predictions, get probabilities
    @params: 
    x_data,y_data: np arrays
    @returns: model and dictionaries of train and test results 
    """
    model.fit(train_x,train_y )
    train_results = rf_results(model, train_x,train_y )
    test_results = rf_results(model, test_x, test_y)
    if printout: 
        print(f"acc: {train_results['accuracy']:.3f}, precision: {train_results['precision']:.3f}, recall: {train_results['recall']:.3f}, spec: {train_results['specificity']:.3f}")
        print(f"acc: {test_results['accuracy']:.3f}, precision: {test_results['precision']:.3f}, recall: {test_results['recall']:.3f}, spec: {test_results['specificity']:.3f}")
    return model, train_results, test_results



