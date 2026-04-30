from GP_functions import *
from create_datasets import *
from RF_functions import *
import pickle
import pandas as pd

def load_and_predict(model_path, likelihood_path, testX, testy, kernel='matern'):
    """
    Get pickled model+likelihood and run predictions new datasets

    @args:
        model_path (str): path topickled model file
        likelihood_path (str): Path to the pickled likelihood file.
        testX (torch.Tensor), testy (torch.Tensor)
        kernel (str): Kernel type RBF or matern
    @returns
        test_perf_df (pd.DataFrame): Prediction results and metrics on test data.
    """
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    with open(likelihood_path, 'rb') as f:
        likelihood = pickle.load(f)

    trainer = Trainer(model, likelihood, iterations=300)
    test_dist, test_observed_pred, test_pred_means, test_pred = trainer.predict(testX)
    test_results = trainer.gp_results(testX, testy)

    test_pred_samples = test_dist.sample(torch.Size((100,))).exp()

    test_probabilities = (test_pred_samples / test_pred_samples.sum(-2, keepdim=True)).mean(0)
    test_prob_stds = (test_pred_samples / test_pred_samples.sum(-2, keepdim=True)).std(0)

    test_perf_df = pd.DataFrame()
    test_perf_df['mean_pred_class0'] = test_observed_pred.mean.numpy()[0,]
    test_perf_df['mean_pred_class1'] = test_observed_pred.mean.numpy()[1,]
    test_perf_df['true_label'] = testy
    test_perf_df['prediction'] = test_pred_means.max(0)[1]
    test_perf_df['var_pred_class0'] = test_observed_pred.variance.numpy()[0,]
    test_perf_df['var_pred_class1'] = test_observed_pred.variance.numpy()[1,]
    test_perf_df['pred_prob_class0'] = test_probabilities.numpy()[0,]
    test_perf_df['pred_prob_class1'] = test_probabilities.numpy()[1,]
    test_perf_df['pred_prob_std_class0'] = test_prob_stds.numpy()[0,]
    test_perf_df['pred_prob_std_class1'] = test_prob_stds.numpy()[1,]
    #test_perf_df['subset'] = 'external'

    for k, val in test_results.items():
        test_perf_df[k] = val

    return test_perf_df


if __name__=='__main__': 
    gp_results = '../results/'
    datapath = '../datasets/0_external/'
    neks = ['NEK2_binding', 'NEK2_inhibition', 'NEK3_binding', 'NEK5_binding','NEK9_binding','NEK9_inhibition']
   
    samps = ['ORIG','UNDER', 'SMOTE']
    kernel_type = ['RBF','matern' ]
    final_cols = []
    train_results = []
    test_results = []
    final_cols=['NEK','model','strategy','feat_type','model_spec', 'cm','recall', 'specificity','1-specificity', 'accuracy', 'precision', 
                    'f1', 'ROC_AUC', 'MCC', 'balanced_accuracy','modeling_type', 'set']

    for nek in neks: 
        for samp in samps:
            og_df = pd.read_csv(f'../datasets/{samp}/{nek}_MFP_{samp}.csv')
            train_df = og_df[og_df['subset']=='train']
            for kernel in kernel_type:
                root_name = f'{nek}_MFP_{samp}'
                print(root_name)
                new_path = datapath
                
                extern_df = pd.read_csv(f'{new_path}{nek}_MFP_external.csv')
                extern_df['subset']='test'
                
                
                holdout_train_extern_test_df = pd.concat([train_df, extern_df])
                cols_to_drop = [c for c in ['pct_binding', 'pct_inhibition'] if c in holdout_train_extern_test_df.columns]
                holdout_train_extern_test_df = holdout_train_extern_test_df.drop(columns=cols_to_drop)

                nonfeat_cols =['NEK','compound_id','base_rdkit_smiles','subset','active']
                trainX, trainy, testX, testy = make_torch_tens_float(df=holdout_train_extern_test_df, nonfeat_cols=nonfeat_cols)


                gp_model = f'{gp_results}{nek}_MFP_{samp}_{kernel}.pkl'
                gp_likelihood = f'{gp_results}{nek}_MFP_{samp}_{kernel}_likelihood.pkl'
                test_perf_extern = load_and_predict(gp_model,gp_likelihood, testX,testy, kernel=kernel)
                
                test_perf_extern['NEK'] = nek
                test_perf_extern['feat_type']='MFP' 
                test_perf_extern['strategy']=samp
                test_perf_extern['modeling_type']='GP'
                test_perf_extern['model_spec']=kernel
                test_perf_extern['model'] =f'{root_name}_{kernel}'
                test_perf_extern['set'] = 'external'
             
                result_row = test_perf_extern.iloc[0][final_cols].values.flatten()
                test_perf_extern.to_csv(f'{gp_results}{root_name}_GP_{kernel}_external.csv', index=False)
                test_results.append(result_row) 
                print()  
    all_test =  pd.DataFrame(test_results,columns=final_cols)
    all_test.to_csv(f'{gp_results}all_GP_external_results.csv', index=False)      
