from GP_functions import *
from create_datasets import *
from RF_functions import *
import pickle
import pandas as pd

if __name__=='__main__': 
    gp_results = '.../results/'
    datapath = '.../'
    neks = ['NEK2_binding', 'NEK2_inhibition', 'NEK3_binding', 'NEK5_binding','NEK9_binding','NEK9_inhibition']
    feats = ['MOE','MFP']
    samps = ['Orig','UNDER', 'SMOTE']
    kernel_type = ['RBF','matern' ]
    final_cols = []
    train_results = []
    test_results = []
    final_cols=['model','NEK','strategy','feat_type','kernel_type', 'cm','recall', 'specificity', 'accuracy', 'precision', 
                    'f1', 'ROC_AUC', 'MCC', 'balanced_accuracy','modeling_type', '1-specificity']
    for nek in neks:
        for feat in feats:
            for samp in samps:
                for kernel in kernel_type:
                    root_name = f'{nek}_{feat}_{samp}'
                    trainX, trainy, testX, testy = make_torch_tens_float(datapath,f'{root_name}')
                    train_perf, test_perf, model, likelihood= save_results(trainX, trainy, testX, testy, root_name, kernel, n_iterations=300, n_samples=100)   
                    with open(f'{gp_results}{root_name}_{kernel}.pkl', 'wb') as f: 
                        pickle.dump(model,f)
                    with open(f'{gp_results}{root_name}_{kernel}_likelihood.pkl', 'wb') as f: 
                        pickle.dump(likelihood,f)
                
                    for i, df in enumerate(list([train_perf, test_perf])): 
                        df['NEK'] = nek
                        df['feat_type']=feat 
                        df['strategy']=samp
                        df['modeling_type']='GP'
                        df['kernel_type']=f'GP_{kernel}'
                        df['model'] =f'{root_name}_{kernel}'
                        if i == 0:
                            df.to_csv(f'{gp_results}{root_name}_{kernel}_prod_train.csv', index=False)
                            train_results.append(df.iloc[[0]][final_cols].values.flatten())
                        if i == 1: 
                            df.to_csv(f'{gp_results}{root_name}_{kernel}_prod_test.csv', index=False)
                            test_results.append(df.iloc[[0]][final_cols].values.flatten())
    all_train =  pd.DataFrame(train_results,columns=final_cols)
    all_test =  pd.DataFrame(test_results,columns=final_cols)
    all_train['set'] = 'prod' 
    all_test['set'] = 'prod' 
    all_train.to_csv(f'{gp_results}GP_prod_train_results_all_NEK.csv', index=False) 
    all_test.to_csv(f'{gp_results}GP_test_results_all_NEK.csv', index=False)      