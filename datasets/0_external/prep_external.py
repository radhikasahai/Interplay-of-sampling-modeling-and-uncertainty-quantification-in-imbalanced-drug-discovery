import pandas as pd 
import os 
import pickle
import sys
sys.path.append('../../main/')
from create_datasets import *

    

if __name__ == "__main__": 

    repo_root = Path(__file__).resolve().parents[1]
    datasets_root = repo_root / "datasets"
    orig_datapath = str(datasets_root / "0_external")
    datapath = str(datasets_root)
    neks = ['NEK2_binding',  'NEK2_inhibition','NEK3_binding', 
            'NEK5_binding','NEK9_binding','NEK9_inhibition']
    neks2= ['NEK2','NEK3', 'NEK5', 'NEK9']
    feats = ['MOE', 'MFP']
    og_datapath = '../1_deduplicated/'

    neks = ['NEK2_binding', 'NEK2_inhibition', 'NEK3_binding', 'NEK5_binding', 'NEK9_binding', 'NEK9_inhibition']
    all_og_smiles_lists = []
    all_extern_smiles_lists = []
    new_nek_df=pd.read_csv('20260306_round1_final_pIC50s_for_ML.csv').rename(columns={'Compound':'compound_id', 'smiles': 'base_rdkit_smiles'})
    all_extern_smiles_lists= list(new_nek_df['base_rdkit_smiles'].values)
        
    for nek in neks: 
        og_nek_df = pd.read_csv(os.path.join(f'{og_datapath}{nek}_assay_MOE_descriptors.csv'))
        all_og_smiles_lists.append(og_nek_df['base_rdkit_smiles'].values)
        
    all_og_smiles = [] # this is a list of all smiles molecules in 1_deduplicated NEKs
    all_extern_smiles = [] 
    
    for sublist in all_og_smiles_lists:
        all_og_smiles.extend(sublist)
    print(len(all_og_smiles))

    for sublist2 in all_extern_smiles_lists:
        all_extern_smiles.extend(sublist2)
    print(len(all_extern_smiles))

    # mol_in_og_data = df[df['base_rdkit_smiles'].isin(all_smiles)]
    print(f'nanobret before filtering: {new_nek_df.shape}')
    filtered_extern_df = new_nek_df[~new_nek_df['base_rdkit_smiles'].isin(all_og_smiles)]
    print(f'new nanobret data size after filtering: {filtered_extern_df.shape}')
    # Compounds not tested on a NEK have a NaN pIC50, which the >= 6 rule below
    # labels inactive. Keep only the shared set measured on all four modelled NEKs.
    pic50_cols = [f'{n}_mean_pIC50' for n in neks2]
    filtered_extern_df = filtered_extern_df[filtered_extern_df[pic50_cols].notna().all(axis=1)]
    print(f'shared set measured on {neks2}: {filtered_extern_df.shape}')
    for nek3 in [x for x in filtered_extern_df.columns if x.startswith('NEK') and not 'relation' in x]:
        filtered_extern_df[f'{nek3}_active']=filtered_extern_df[nek3].apply(lambda x: 1 if x>=6 else 0)
   
    keep_cols = ['compound_id', 'base_rdkit_smiles']
    for nek4 in [x for x in filtered_extern_df.columns if x.endswith('active')]: 
        keep_cols.append(nek4)
    filtered_extern_df = filtered_extern_df[keep_cols]
    
    moe_feats = pd.read_csv("20260306_round1_final_pIC50s_for_ML_with_moe_descriptors.csv")
    scaler_dir = '../2_pickled_scalers/'


    def write_external(nek_bi, nek_df):
        """Write the MFP and MOE external files for one NEK dataset.

        The models are fit on MOE descriptors standardised with that NEK's
        TRAINING scaler (2_pickled_scalers/{nek}_MOE_scaler.pkl), so the
        external descriptors must go through the same scaler; feeding raw
        descriptors silently gives wrong predictions (trees split on scaled
        thresholds, the GP kernel sees a different length scale).
        """
        mfp_df = create_mfp(nek_df, file_path=None, filename=None, mfp_radius=2, nBits=2048)
        mfp_df.to_csv(os.path.join('', f'{nek_bi}_MFP_external.csv'), index=False)

        moe_df = nek_df.merge(moe_feats, on=['compound_id', 'base_rdkit_smiles'], how='left')
        with open(os.path.join(scaler_dir, f'{nek_bi}_MOE_scaler.pkl'), 'rb') as f:
            scaler = pickle.load(f)
        cols = list(scaler.feature_names_in_)
        missing = [c for c in cols if c not in moe_df.columns]
        if missing:
            raise ValueError(f'{nek_bi}: {len(missing)} scaler features missing from the MOE table, e.g. {missing[:5]}')
        if moe_df[cols].isna().any().any():
            raise ValueError(f'{nek_bi}: {int(moe_df[cols].isna().any(axis=1).sum())} compounds have no MOE descriptors')
        moe_df[cols] = scaler.transform(moe_df[cols])
        moe_df = moe_df[['compound_id', 'base_rdkit_smiles', 'active', 'NEK'] + cols]
        moe_df.to_csv(os.path.join('', f'{nek_bi}_MOE_external.csv'), index=False)


    # The external table has ONE activity column per NEK, so the binding and
    # inhibition datasets of a NEK share the same compounds AND the same labels;
    # only the feature scaling (and the model that scores them) differs.
    for nek in neks2:
        nek_col = [x for x in filtered_extern_df.columns if x.startswith(nek)]
        print(nek_col[0])
        nek_df = filtered_extern_df.rename(columns={nek_col[0]: 'active'})
        nek_df = nek_df[['compound_id', 'base_rdkit_smiles', 'active']]
        for kind in (['binding', 'inhibition'] if nek in ('NEK2', 'NEK9') else ['binding']):
            nek_bi = f'{nek}_{kind}'
            nek_df_k = nek_df.copy()
            nek_df_k['NEK'] = nek_bi
            write_external(nek_bi, nek_df_k)
