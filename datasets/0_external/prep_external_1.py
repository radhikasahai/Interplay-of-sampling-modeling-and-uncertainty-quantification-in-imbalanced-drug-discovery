import pandas as pd 
import os 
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
    for nek3 in [x for x in filtered_extern_df.columns if x.startswith('NEK') and not 'relation' in x]:
        filtered_extern_df[f'{nek3}_active']=filtered_extern_df[nek3].apply(lambda x: 1 if x>=6 else 0)
   
    keep_cols = ['compound_id', 'base_rdkit_smiles']
    for nek4 in [x for x in filtered_extern_df.columns if x.endswith('active')]: 
        keep_cols.append(nek4)
    filtered_extern_df = filtered_extern_df[keep_cols]
    
    for nek in neks2: 
        
        nek_col = [x for x in filtered_extern_df.columns if x.startswith(nek)]
        print(nek_col[0])
        
        nek_bi = f'{nek}_binding'
    
        nek_df = filtered_extern_df.rename(columns={nek_col[0]: 'active'})
        print(nek_df.columns)

        nek_df = nek_df[['compound_id', 'base_rdkit_smiles', 'active']]
        nek_df['NEK'] = nek_bi
        
        mfp_df = create_mfp(nek_df, file_path=None, filename=None, mfp_radius=2, nBits=2048)
        mfp_df.to_csv(os.path.join('', f'{nek_bi}_MFP_external.csv'),index=False)

        moe_feats=pd.read_csv("20260306_round1_final_pIC50s_for_ML_with_moe_descriptors.csv")
        moe_df = nek_df.merge(moe_feats, on=['compound_id','base_rdkit_smiles'], how='left')
        moe_df.to_csv(os.path.join('', f'{nek_bi}_MOE_external.csv'),index=False)

    for nek in ['NEK2','NEK9']:
    
        nek_col = [x for x in filtered_extern_df.columns if x.startswith(nek)]
        print(nek_col[0])
        
        nek_bi = f'{nek}_inhibition'
    
        nek_df = filtered_extern_df.rename(columns={nek_col[0]: 'active'})
        print(nek_df.columns)

        nek_df = nek_df[['compound_id', 'base_rdkit_smiles', 'active']]
        nek_df['NEK'] = nek_bi
        
        mfp_df = create_mfp(nek_df, file_path=None, filename=None, mfp_radius=2, nBits=2048)
        mfp_df.to_csv(os.path.join('', f'{nek_bi}_MFP_external.csv'),index=False)
     