from GP_functions import *
from create_datasets import *
from RF_functions import *
import pickle
import pandas as pd

if __name__=='__main__': 
    gp_results = '../results/'
    datapath = '../datasets/'
    neks = ['NEK2_binding', 'NEK2_inhibition', 'NEK3_binding', 'NEK5_binding','NEK9_binding','NEK9_inhibition']
    feats = ['MOE','MFP']
    samps = ['ORIG','UNDER', 'SMOTE']
    kernel_type = ['RBF','matern' ]
    final_cols = []
    train_results = []
    test_results = []
    final_cols=['NEK','model','strategy','feat_type','model_spec', 'cm','recall', 'specificity','1-specificity', 'accuracy', 'precision', 
                    'f1', 'ROC_AUC', 'MCC', 'balanced_accuracy','modeling_type', 'set']

    for nek in neks:
        for feat in feats:
            for samp in samps:
                for kernel in kernel_type:
                    root_name = f'{nek}_{feat}_{samp}'
                    new_path = f'../datasets/{samp}/'
                   
                    data_df = pd.read_csv(f'{new_path}{root_name}.csv')
                    nonfeat_cols =['NEK','compound_id','base_rdkit_smiles','subset','active']
                    cols_to_drop = [c for c in ['pct_binding', 'pct_inhibition'] if c in data_df.columns]
                    data_df = data_df.drop(columns=cols_to_drop)
                    trainX, trainy, testX, testy = make_torch_tens_float(df=data_df, nonfeat_cols=nonfeat_cols)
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
                        df['model_spec']=kernel
                        df['model'] =f'{root_name}_{kernel}'
                        df['set'] = 'holdout'
                        if i == 0:
                            result_row = df.iloc[0][final_cols].values.flatten()
                            df.to_csv(f'{gp_results}{root_name}_GP_{kernel}_holdout_train.csv', index=False)
                            train_results.append(result_row)
                        if i == 1: 
                            result_row = df.iloc[0][final_cols].values.flatten()
                            df.to_csv(f'{gp_results}{root_name}_GP_{kernel}_holdout.csv', index=False)
                            test_results.append(result_row)
    all_train =  pd.DataFrame(train_results,columns=final_cols)
    all_test =  pd.DataFrame(test_results,columns=final_cols)
    all_train.to_csv(f'{gp_results}all_GP_prod_train_results.csv', index=False) 
    all_test.to_csv(f'{gp_results}all_GP_holdout_results.csv', index=False)      
