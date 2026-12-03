import pandas as pd 
import numpy as np
if __name__ == "__main__": 
    neks = ['NEK2_binding',  'NEK2_inhibition','NEK3_binding', 
            'NEK5_binding','NEK9_binding','NEK9_inhibition']
    feats = ['MOE', 'MFP']
    samps =['ORIG', 'SMOTE', 'UNDER']
    
    for nek in neks: 
        print(nek)
        test_lists = []
        for feat in feats: 
            for samp in samps: 
                df = pd.read_csv(f'../datasets/{samp}/{nek}_{feat}_{samp}.csv')
                test_df = df[df['subset']=='test']
                train_df = df[df['subset']=='train']
                test_lists.append(test_df)

                is_in_train = test_df[test_df['base_rdkit_smiles'].isin(train_df['base_rdkit_smiles'])]
                is_in_test = train_df[train_df['base_rdkit_smiles'].isin(test_df['base_rdkit_smiles'])]
                print(len(is_in_train), len(is_in_test))  # number of overlapping compounds (0 and 0 = no train/test overlap)
        # num_lists = len(test_lists)
        
        # for i in range(num_lists):  
        #     for j in range(i+1, num_lists): 
         
                # test_i = set(test_lists[i]['base_rdkit_smiles'].values)
                # test_j = set(test_lists[j]['base_rdkit_smiles'].values)
                # print(test_i==test_j)
                # is_equal = test_i.equals(test_j)
                # is_equal = test_i == test_j
                # print(is_equal)
    # test_lists = []
            