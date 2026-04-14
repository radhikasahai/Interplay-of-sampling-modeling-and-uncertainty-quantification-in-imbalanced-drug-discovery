import pandas as pd
import os
import numpy as np
import math
import pickle
import imblearn.over_sampling
from imblearn.over_sampling import SMOTEN, ADASYN, SMOTE
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from imblearn.under_sampling import RandomUnderSampler
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    auc,
    recall_score,
    confusion_matrix,
    matthews_corrcoef,
)
import rdkit
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem import rdFingerprintGenerator


def remove_duplicates(datapath=None, filename=None, df=None):
    """remove duplicates basedon 'base_rdkit_smiles col
    provide either (datapath+filename.csv) OR df to check
    returns df_cleaned: cleaned df with no duplicates"""
    if df is None:
        df = pd.read_csv(f"{datapath}{filename}")

    print(f"Original df size: {df.shape}")
    for col in ["base_rdkit_smiles", "compound_id"]:
        dup_mask = df.duplicated(subset=[col])
        if dup_mask.any():
            print(f"\nDuplicates found based on '{col}':")
            print(df[dup_mask])
            df = df.drop_duplicates(subset=[col])
            print(f"After removing duplicates on '{col}': {df.shape}")
        else:
            print(f"\nNo duplicates found for '{col}'")

    return df




def split_80_20(df, num_splits=5,test_fold=3, random_state=42): 
    """to create initial 80:20 train test split
    80:20 split because num_splits=5
    select one fold (20%) to be the test fold"""
    skf = StratifiedKFold(n_splits=num_splits, shuffle=True, random_state=random_state)
    for i, (train_index, test_index) in enumerate(skf.split(df, df["active"])):
        df.loc[df.index[test_index], "fold"] = i+1
    df["subset"] = df["fold"].apply(lambda x: "test" if x == test_fold else "train")
    df = df.drop(columns = "fold")
    return df

def scale_data(df):
    id_cols = ["NEK", "compound_id", "base_rdkit_smiles", "subset", "active"]
    if "fold" in df.columns:
        id_cols = ["NEK", "compound_id", "base_rdkit_smiles", "subset", "active", "fold"]
    feat_cols = [c for c in df.columns if c not in id_cols]

    train = df[df["subset"] == "train"]
    test = df[df["subset"] == "test"]
    #train_x and test_x are only the features
    train_x = train[feat_cols]
    test_x = test[feat_cols]

    scaler = StandardScaler().fit(train_x)

    train_scaled = pd.DataFrame(scaler.transform(train_x), columns=feat_cols)
    test_scaled = pd.DataFrame(scaler.transform(test_x), columns=feat_cols)

    final = pd.concat([
            pd.concat([train[id_cols].reset_index(drop=True), train_scaled], axis=1),
            pd.concat([test[id_cols].reset_index(drop=True), test_scaled], axis=1)
        ])

    return final, scaler



def smiles_to_fps(smiles_list, radius=2, nBits=2048):
    """Given a lsit of smiles strings (intended to be normalized, pka normalized
    return circular morgan fingerprint features 2048 bit vectors as features"""
    fps = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=nBits)
            # fp = rdkit.Chem.rdFingerprintGenerator.GetMorganGenerator(mol, radius, nBits=nBits)
            # arr = np.zeros((1,), dtype=np.int8)
            # Chem.DataStructs.ConvertToNumpyArray(fp, arr)
            fp_numpy = fpgen.GetFingerprintAsNumPy(mol)
            fps.append(fp_numpy)
    return np.array(fps)


def create_mfp(df,file_path=None, filename=None, mfp_radius=2, nBits=2048):
    if file_path is not None:
        df = pd.read_csv(file_path + filename)

    id_cols = ["NEK", "compound_id", "base_rdkit_smiles", "subset", "active"]
    if "fold" in df.columns:
        id_cols = ["NEK", "compound_id", "base_rdkit_smiles", "subset", "active", "fold"]
    smiles = df["base_rdkit_smiles"]
    mfp_feats = smiles_to_fps(smiles, mfp_radius, nBits)
    mfp_df = pd.DataFrame(mfp_feats)

    # valid_smiles = smiles[smiles.apply(lambda x: Chem.MolFromSmiles(x) is not None)]

    feat_cols = set(list(mfp_df.columns)) - set(id_cols)
    final_order_cols = list(id_cols) + list(feat_cols)

    mfp_df.reset_index(drop=True, inplace=True)
    df.reset_index(drop=True, inplace=True)
    final_df = pd.concat([df, mfp_df], axis=1)

    final_df = final_df[final_order_cols]
    return final_df




def create_kfolds(df, num_splits=5, random_state=42):
    """Stratified kfold splitter to ensure constant inactive:active ratio in all folds
    to be used for kfold splitting only
    df: df to split (5 is default) this is the 80% train data
    num_splits = number of splits
    random_state: random seed
    returns: 
    df: with fold column indicating which fold# that row is"""
    skf = StratifiedKFold(n_splits=num_splits, shuffle=True, random_state=random_state)
    for i, (train_index, test_index) in enumerate(skf.split(df, df["active"])):
        df.loc[df.index[test_index], "fold"] = i+1
    return df


def over_sampling(
    data_path=None, filename=None, df=None, random_state=42
):
    """Oversample the (already scaled) dataset using SMOTE 
    Keeps the feature names and id cols
    if providing filename, provide path (data_path) and filename (filename.csv) to read
    if providing a df, provide df
    sampling (str): 'SMOTE' 
    returns: oversampled dataframe, synthetic labels for synthetic samples
    """
    if filename is not None: 
        df = pd.read_csv(data_path + filename)
    id_cols = ["NEK", "compound_id", "base_rdkit_smiles", "subset", "active"]
    if "fold" in df.columns:
        id_cols = ["NEK", "compound_id", "base_rdkit_smiles", "subset", "active", "fold"]
        
    feat_cols = list(set(list(df.columns)) - set(id_cols))

    # train and test
    train = df[df["subset"] == "train"]
    test = df[df["subset"] == "test"]
    nek = df["NEK"].iloc[0]
    # separate just id cols
    just_ids = ["NEK", "compound_id", "base_rdkit_smiles", "subset"]
    if "fold" in df.columns:
        just_ids = ["NEK", "compound_id", "base_rdkit_smiles", "subset", "fold"]
    train_just_ids = train[just_ids]
    test_just_ids = test[just_ids]

    # just feats and 'active'
    trainX = train[feat_cols]
    testX = test[feat_cols]
    

    trainy = train["active"]
    testy = test["active"]
    oversample = SMOTE(random_state=random_state)
    print(trainX.isna().sum().sum())
    print(trainy.isna().sum().sum())
    trainX_temp, trainy_temp = oversample.fit_resample(
        trainX.to_numpy(), trainy.to_numpy().reshape(-1)
    )
    
    trainX_resamp = pd.DataFrame(trainX_temp, columns=feat_cols)
    trainy_resamp = pd.DataFrame(trainy_temp, columns=["active"])
#ask amanda about index(Amanda says okay 4/13/2026)
    num_real = len(train)
    num_synthetic = len(trainX_resamp) - num_real
    synthetic_ids = pd.DataFrame(
        {
            "NEK": [nek] * num_synthetic,
            "compound_id": [f"synthetic_SMOTE_{i}" for i in range(num_synthetic)],
            "base_rdkit_smiles": [f"synthetic_SMOTE"] * num_synthetic,
            "subset": ["train"] * num_synthetic,
        }
    )  

    real_ids = train_just_ids.reset_index(drop=True)
    combined_ids = pd.concat([real_ids, synthetic_ids], ignore_index=True)

    train_resamp = pd.concat(
        [combined_ids, trainX_resamp, trainy_resamp[["active"]]], axis=1
    )
#dont reset for the test (just do it outside)
# this is what we did in undersampling
    print(train_resamp.columns[train_resamp.columns.duplicated()])
    test_df_final = pd.concat(
        [
            test_just_ids.reset_index(drop=True),
            testX.reset_index(drop=True),
            testy.reset_index(drop=True),
        ],
        axis=1,
    )

    final_df = pd.concat([train_resamp, test_df_final]).reset_index(drop=True)
    return final_df[list(df.columns)]


def under_sampling(data_path=None, filename=None, df = None, random_state=42):
    """"""
    if filename is not None: 
        df = pd.read_csv(data_path + filename)  # this is the already scaled ver
    id_cols = ["NEK", "compound_id", "base_rdkit_smiles", "subset", "active"]
    if "fold" in df.columns:
        id_cols = ["NEK", "compound_id", "base_rdkit_smiles", "subset", "active", "fold"]

    feat_cols = list(set(list(df.columns)) - set(id_cols))

    # train and test
    train = df[df["subset"] == "train"]
    test = df[df["subset"] == "test"]

    # separate just id cols
    just_ids = ["NEK", "compound_id", "base_rdkit_smiles", "subset"]
    if "fold" in df.columns:
        just_ids = ["NEK", "compound_id", "base_rdkit_smiles", "subset", "fold"]
    train_just_ids = train[just_ids]
    test_just_ids = test[just_ids]

    # just feats and 'active'
    trainX = train[feat_cols]
    testX = test[feat_cols]

    trainy = train["active"]
    testy = test["active"]

    undersample = RandomUnderSampler(random_state=random_state)

    trainX_temp, trainy_temp = undersample.fit_resample(
        trainX.to_numpy(), trainy.to_numpy().reshape(-1)
    )

    trainX_resamp = pd.DataFrame(trainX_temp, columns=feat_cols)
    trainy_resamp = pd.DataFrame(trainy_temp, columns=["active"])

    train_ids_resamp = train_just_ids.iloc[undersample.sample_indices_].reset_index(drop=True)
    train_resamp = pd.concat([train_ids_resamp, trainX_resamp, trainy_resamp], axis=1)
    # train_resamp['subset'] = 'train'

    test_df_final = pd.concat(
        [
            test_just_ids.reset_index(drop=True),
            testX.reset_index(drop=True),
            testy.reset_index(drop=True),
        ],
        axis=1,
    )
    # test_df_final['subset'] = 'test'
    final_df = pd.concat([train_resamp, test_df_final]).reset_index(drop=True)
    return final_df[df.columns]


def get_arrays(file_path=None, root_name=None, df=None, nonfeat_cols=None):
    if file_path is not None:
        df = pd.read_csv(f"{file_path}{root_name}.csv")
    
    train = df[df["subset"] == "train"]
    test = df[df["subset"] == "test"]
    train_y = train["active"].to_numpy().reshape(-1)
    test_y = test["active"].to_numpy().reshape(-1)
    trainX = train.drop(columns=nonfeat_cols)
    testX = test.drop(columns=nonfeat_cols)
    return trainX, train_y, testX, test_y


if __name__ =="__main__":
    neks = ['NEK2_binding',  'NEK2_inhibition','NEK3_binding', 
            'NEK5_binding','NEK9_binding','NEK9_inhibition']
    feats = ['MOE', 'MFP']
    datapath = '../datasets/labeled_assay_datasets/'
    random_state= 42
    test_fold = 3
    
    for nek in neks: 
        assay_df = remove_duplicates(datapath=datapath, filename=f'{nek}_assay.csv', df=None)
        assay_df.to_csv(f'{datapath}{nek}_assay.csv',index=False)
        assay_moe_df = remove_duplicates(datapath=datapath, filename=f'{nek}_assay_moe_descriptors.csv', df=None)
        assay_moe_df.to_csv(f'{datapath}{nek}_assay_moe_descriptors.csv',index=False)

   
    for nek in neks: 
        print(nek)
        assay_df = remove_duplicates(datapath=datapath, filename=f'{nek}_assay.csv', df=None)
        df_80_20 = split_80_20(assay_df, num_splits=5,test_fold=test_fold, random_state=random_state)
        for feat in feats:
            print(feat)
            if feat == 'MOE': 
                moe_file = remove_duplicates(datapath=datapath, filename=f'{nek}_assay_moe_descriptors.csv', df=None)
                # moe_feat_df = pd.merge(df_80_20, moe_file, on=['NEK', 'compound_id','base_rdkit_smiles', 'active'], how='left') # concated with splits
                moe_feat_df = pd.merge(df_80_20, moe_file, on='base_rdkit_smiles', how='left')
                moe_feat_df = moe_feat_df.rename(columns={'subset_y': 'subset'})
                moe_feat_df = moe_feat_df.loc[:, ~moe_feat_df.columns.str.endswith('_y')]
                moe_feat_df.columns = moe_feat_df.columns.str.replace('_x', '', regex=False)

                # if scaling: # confirm method of scaling
                # print(list(moe_feat_df.columns))
                feat_df, scaler = scale_data(moe_feat_df)
                pickled_path = "../datasets/pickled_scalers/"
                with open(f"{pickled_path}{nek}_MOE_scaler.pkl", "wb") as f:
                    pickle.dump(scaler, f)
                feat_df.to_csv(f'../datasets/Orig/{nek}_{feat}_Orig.csv',index=False)
                smote_df = over_sampling(data_path='../datasets/Orig/', filename=f'{nek}_{feat}_Orig.csv', df=None, random_state=random_state)
                smote_df.to_csv(f'../datasets/SMOTE/{nek}_{feat}_SMOTE.csv',index=False)
                under_df = under_sampling(data_path='../datasets/Orig/',filename=f'{nek}_{feat}_Orig.csv',df=None, random_state=random_state) 
                under_df.to_csv(f'../datasets/UNDER/{nek}_{feat}_UNDER.csv',index=False)

            if feat == 'MFP': 
                feat_df = create_mfp(df_80_20,file_path=None, filename=None, mfp_radius=2, nBits=2048)
                feat_df.to_csv(f'../datasets/Orig/{nek}_{feat}_Orig.csv',index=False)
                smote_df = over_sampling(data_path='../datasets/Orig/', filename=f'{nek}_{feat}_Orig.csv', df=None, random_state=random_state)
                smote_df.to_csv(f'../datasets/SMOTE/{nek}_{feat}_SMOTE.csv',index=False)
                under_df = under_sampling(data_path='../datasets/Orig/',filename=f'{nek}_{feat}_Orig.csv', df=None,random_state=random_state) 
                under_df.to_csv(f'../datasets/UNDER/{nek}_{feat}_UNDER.csv',index=False)

         
# 1. check for duplicates remove_duplicates
# 2. featurize full datasets (for MOE: use featurized data from drive given to us)
#                            (for MFP, create 2048 bit vectors (confirm))
# 3. then split 80:20 split_80_20
# 4. scale the data and pickle
# 4. then sample: take 80:20 split and oversample with SMOTE and save df to csv, repeat for UNDER
# 5. save all intermediate csvs or just main ones (save all trainX, trainy, testX, testy)
# 4. then take 80% train data and split for kfold create_kfolds (diff function or after?)


