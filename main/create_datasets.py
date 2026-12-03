import pandas as pd
import os
import shutil
import numpy as np
import math
import pickle
from pathlib import Path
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


def remove_duplicates(df=None, file_path="../datasets/0_original_data/", filename="NEK2_binding_orig_with_MOE_descriptors.csv"):
    """remove duplicates basedon 'base_rdkit_smiles col
    provide either (file_path+filename.csv) OR df to check
    returns df_cleaned: cleaned df with no duplicates"""
    if df is None:
        df = pd.read_csv(os.path.join(file_path, filename))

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
    cols_to_drop = [c for c in ['pct_binding', 'pct_inhibition'] if c in df.columns]
    df = df.drop(columns=cols_to_drop)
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
    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=nBits)
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            # fp = rdkit.Chem.rdFingerprintGenerator.GetMorganGenerator(mol, radius, nBits=nBits)
            # arr = np.zeros((1,), dtype=np.int8)
            # Chem.DataStructs.ConvertToNumpyArray(fp, arr)
            fp_numpy = fpgen.GetFingerprintAsNumPy(mol)
            fps.append(fp_numpy)
    return np.array(fps)


def create_mfp(df=None, file_path="../datasets/1_deduplicated/", filename="NEK2_binding_assay.csv", mfp_radius=2, nBits=2048):
    if df is None:
        df = pd.read_csv(os.path.join(file_path, filename))

    id_cols = ["NEK", "compound_id", "base_rdkit_smiles", "active"]
    if "fold" in df.columns:
        id_cols = ["NEK", "compound_id", "base_rdkit_smiles", "subset", "active", "fold"]
    smiles = df["base_rdkit_smiles"]
    mfp_feats = smiles_to_fps(smiles, mfp_radius, nBits)
    # smiles_to_fps skips SMILES that RDKit cannot parse, which would silently misalign the features with df below
    assert len(mfp_feats) == len(df), f"{len(df) - len(mfp_feats)} SMILES could not be parsed, fingerprints would be misaligned with the rows"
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


def load_unscaled_moe(nek, datasets_root):
    """ORIG MOE split file (same rows, order, subset labels) with the scaled
    descriptors replaced by the raw ones from 1_deduplicated. For the k-fold,
    where the scaler has to be fit per fold; the prod/holdout/external models
    keep using the scaled ORIG file and its pickled scaler."""
    datasets_root = Path(datasets_root)
    split_df = pd.read_csv(datasets_root / "ORIG" / f"{nek}_MOE_ORIG.csv")
    raw_df = pd.read_csv(datasets_root / "1_deduplicated" / f"{nek}_assay_MOE_descriptors.csv")
    id_cols = ["NEK", "compound_id", "base_rdkit_smiles", "subset", "active"]
    feat_cols = [c for c in split_df.columns if c not in id_cols]
    merged = split_df[id_cols].merge(raw_df[["compound_id"] + feat_cols], on="compound_id", how="left")
    if len(merged) != len(split_df) or merged[feat_cols].isna().any().any():
        raise ValueError(f"{nek}: raw MOE descriptors do not cover the ORIG split")
    return merged[split_df.columns]


def scale_fold(df, nonfeat_cols):
    """Fit StandardScaler on the subset=='train' rows only (the k-fold's
    training folds) and apply it to every row, so the validation fold is
    transformed with statistics it did not contribute to."""
    feat_cols = [c for c in df.columns if c not in nonfeat_cols]
    is_train = df["subset"] == "train"
    scaler = StandardScaler().fit(df.loc[is_train, feat_cols])
    df = df.copy()
    df[feat_cols] = scaler.transform(df[feat_cols])
    return df, scaler


def over_sampling(df=None, file_path="../datasets/1_deduplicated/", filename="NEK2_binding_assay.csv", random_state=42):
    """Oversample the (already scaled) dataset using SMOTE 
    Keeps the feature names and id cols
    if providing filename, provide path (data_path) and filename (filename.csv) to read
    if providing a df, provide df
    sampling (str): 'SMOTE' 
    returns: oversampled dataframe, synthetic labels for synthetic samples
    """
    if df is None: 
        df = pd.read_csv(os.path.join(file_path, filename))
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
    print("NaNs in trainX:", trainX.isna().sum().sum())
    print("NaNs in trainy:", trainy.isna().sum().sum())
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
    print("Duplicated columns in train_resamp:", train_resamp.columns[train_resamp.columns.duplicated()].tolist())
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


def under_sampling(df=None, file_path="../datasets/1_deduplicated/", filename="NEK2_binding_assay.csv", random_state=42):
    """"""
    if df is None: 
        df = pd.read_csv(os.path.join(file_path, filename))  # this is the already scaled ver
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


def get_arrays(file_path="None", root_name=None, df=None, subsets=['train', 'test'], nonfeat_cols=None):
    if df is None:
        df = pd.read_csv(os.path.join(file_path, f"{root_name}.csv"))
    array_dict = {}
    for subset in subsets:
        if subset not in df["subset"].unique():
            raise ValueError(f"Subset '{subset}' not found in the DataFrame.")
        temp_df = df[df["subset"] == subset]
        y = temp_df["active"].to_numpy().reshape(-1)
        X = temp_df.drop(columns=nonfeat_cols)
        array_dict[subset] = (X, y)
    return array_dict


if __name__ =="__main__":
    # establish paths, neks, features, random state, test fold
    repo_root = Path(__file__).resolve().parents[1]
    datasets_root = repo_root / "datasets"
    orig_datapath = str(datasets_root / "0_original_data")
    datapath = str(datasets_root)
    neks = ['NEK2_binding',  'NEK2_inhibition','NEK3_binding', 
            'NEK5_binding','NEK9_binding','NEK9_inhibition']
    feats = ['MOE', 'MFP']
    random_state= 42
    test_fold = 1
    
    # make folders
    dedup_path=os.path.join(datapath, '1_deduplicated/')
    if not os.path.exists(dedup_path):
        os.makedirs(dedup_path)

    pickled_path = os.path.join(datapath, "2_pickled_scalers/")
    if not os.path.exists(pickled_path):
        os.makedirs(pickled_path)

    scaled_path=os.path.join(datapath, '3_scaled/')
    if not os.path.exists(scaled_path):
        os.makedirs(scaled_path)

    smote_path=os.path.join(datapath, 'SMOTE/')
    if not os.path.exists(smote_path):
        os.makedirs(smote_path)

    under_path=os.path.join(datapath, 'UNDER/')
    if not os.path.exists(under_path):
        os.makedirs(under_path)

    orig_path=os.path.join(datapath, 'ORIG/')
    if not os.path.exists(orig_path):
        os.makedirs(orig_path)

    # loop through each nek and feature type to create datasets
    for nek in neks: 
        print("\n" + nek + "\n")
        # remove duplicates and create CSVs
        assay_moe_df = remove_duplicates(file_path=orig_datapath, filename=f'{nek}_orig_with_MOE_descriptors.csv', df=None)
        assay_moe_df.to_csv(os.path.join(dedup_path, f'{nek}_assay_MOE_descriptors.csv'),index=False)
        if 'binding' in nek:
            assay_df=assay_moe_df[["NEK", "compound_id", "base_rdkit_smiles", "pct_binding", "active"]]
        else:
            assay_df=assay_moe_df[["NEK", "compound_id", "base_rdkit_smiles", "pct_inhibition", "active"]]
        assay_df.to_csv(os.path.join(dedup_path, f'{nek}_assay.csv'),index=False)

        # create MFP features and CSVs
        mfp_df = create_mfp(df=assay_df, mfp_radius=2, nBits=2048)
        mfp_df.to_csv(os.path.join(dedup_path, f'{nek}_assay_MFP_descriptors.csv'),index=False)

        # perform 80/20 split on assay data
        assay_df=pd.read_csv(os.path.join(dedup_path, f'{nek}_assay.csv'))
        df_80_20 = split_80_20(assay_df, num_splits=5,test_fold=test_fold, random_state=random_state)
        
        for feat in feats:
            print(feat)
            # get features
            feat_df=pd.read_csv(os.path.join(dedup_path, f'{nek}_assay_{feat}_descriptors.csv'))
            
            # merge features with 80/20 split df 
            feat_split_df=df_80_20.merge(feat_df, how='left') # defaults to merge on all common columns, which are ['NEK', 'compound_id', 'base_rdkit_smiles', 'pct_binding/pct_inhibition', 'active']
            cols_to_drop = [c for c in ['pct_binding', 'pct_inhibition'] if c in feat_split_df.columns]
            feat_split_df = feat_split_df.drop(columns=cols_to_drop)
            # scale (per-subset)
            if feat == 'MOE': 
                # if scaling: # confirm method of scaling
                feat_scaled_df, scaler = scale_data(feat_split_df)
                with open(os.path.join(pickled_path, f'{nek}_{feat}_scaler.pkl'), "wb") as f:
                    pickle.dump(scaler, f)
                feat_scaled_df.to_csv(os.path.join(scaled_path, f'{nek}_{feat}_scaled.csv'),index=False)
            else:
                feat_scaled_df=feat_split_df.copy()
                feat_scaled_df.to_csv(os.path.join(scaled_path, f'{nek}_{feat}_unscaled.csv'),index=False)

            # oversampling and undersampling
            smote_df = over_sampling(df=feat_scaled_df, random_state=random_state)
            smote_df.to_csv(os.path.join(datapath, 'SMOTE/', f'{nek}_{feat}_SMOTE.csv'),index=False)

            under_df = under_sampling(df=feat_scaled_df,random_state=random_state) 
            under_df.to_csv(os.path.join(datapath, 'UNDER/', f'{nek}_{feat}_UNDER.csv'),index=False)

    # consolidate scaled datasets into one folder "ORIG" to go along with SMOTE and UNDER
    for nek in neks:
        mfp_src = os.path.join(scaled_path, f"{nek}_MFP_unscaled.csv")
        mfp_dst = os.path.join(orig_path, f"{nek}_MFP_ORIG.csv")
        if os.path.exists(mfp_src):
            shutil.copy2(mfp_src, mfp_dst)

        moe_src = os.path.join(scaled_path, f"{nek}_MOE_scaled.csv")
        moe_dst = os.path.join(orig_path, f"{nek}_MOE_ORIG.csv")
        if os.path.exists(moe_src):
            shutil.copy2(moe_src, moe_dst)
    
    # # consider: remove intermediate datasets
    # shutil.rmtree(dedup_path)
    # shutil.rmtree(pickled_path)
    # shutil.rmtree(scaled_path)