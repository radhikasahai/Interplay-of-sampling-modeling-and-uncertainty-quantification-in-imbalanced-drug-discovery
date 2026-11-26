import json,pandas as pd,numpy as np
from rdkit import Chem, RDLogger; RDLogger.DisableLog('rdApp.*')
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
_DATA = str(_HERE.parents[2] / 'datasets') + '/'  # gitignored; build with main/create_datasets.py
_IN = str(_HERE.parent / 'inputs') + '/'          # external exports, not in the repo (see README)
_OUT = _HERE.parent / 'outputs'
_OUT.mkdir(exist_ok=True)
from rdkit.Chem.SaltRemover import SaltRemover
from rdkit.Chem.MolStandardize import rdMolStandardize
R=_IN
D=_DATA + '1_deduplicated/'
lf=rdMolStandardize.LargestFragmentChooser()
def can(s,iso=True):
    m=Chem.MolFromSmiles(s) if s else None
    if m is None: return None
    m=lf.choose(m); return Chem.MolToSmiles(m,isomericSmiles=iso)
for nek,f in [('NEK9','mcp-ChEMBL-get_bioactivity-1793034841157.txt'),('NEK2','mcp-ChEMBL-get_bioactivity-1793034858645.txt')]:
    a=pd.DataFrame(json.load(open(R+f))['activities'])
    a=a[a.assay_description.str.startswith('GSK_PKIS',na=False)].copy()
    a['key']=a.canonical_smiles.map(lambda s:can(s,False))
    a['val']=a.standard_value.astype(float)
    print(nek,'PKIS rows pulled',len(a),a.groupby('assay_chembl_id').molecule_chembl_id.nunique().to_dict())
    me=pd.read_csv(D+f'{nek}_inhibition_assay.csv'); me['key']=me.base_rdkit_smiles.map(lambda s:can(s,False))
    globals()[nek]=(me,a)
n2,_=NEK2; n9,_=NEK9
shared=set(n2.base_rdkit_smiles)&set(n9.base_rdkit_smiles); print('shared',len(shared))
for nek in ['NEK2','NEK9']:
    me,a=globals()[nek]; s=me[me.base_rdkit_smiles.isin(shared)]
    print(nek,'n compounds in dataset',len(me),'shared rows',len(s))
    for asy,g in a.groupby('assay_chembl_id'):
        gg=g.groupby('key').val.mean()
        hit=s[s.key.isin(gg.index)]
        x=hit.pct_inhibition.values; y=gg.loc[hit.key].values
        print(' ',asy,g.assay_description.iloc[0][:60],'matched shared',len(hit),'| all dataset matched',me.key.isin(gg.index).sum(),'| mean|diff|',np.round(np.mean(np.abs(x-y)),2),'corr',np.round(np.corrcoef(x,y)[0,1],3))
    print('  kdb id prefixes', me.compound_id.str.split('_').str[0].value_counts().to_dict())
print()
me,a=NEK9
p=a.pivot_table(index='key',columns='assay_chembl_id',values='val',aggfunc='mean')
mol=a.groupby('key').molecule_chembl_id.first()
j=me.merge(p,left_on='key',right_index=True,how='left').merge(mol,left_on='key',right_index=True,how='left')
print(j[['compound_id','pct_inhibition','active','CHEMBL1962094','CHEMBL1962095','molecule_chembl_id']].head(15).to_string())
print('distinct pct values',me.pct_inhibition.round(4).nunique(), me.pct_inhibition.describe().round(2).to_dict())
print('active threshold check', me[me.active==1].pct_inhibition.min(), me[me.active==0].pct_inhibition.max())
print('PKIS 1uM >=50 count among matched', (j.CHEMBL1962095>=50).sum(), 'ours active', me.active.sum())
print(pd.crosstab(j.active, j.CHEMBL1962095>=50))
print('----exact')
for nek,(c01,c1) in [('NEK2',('CHEMBL1962088','CHEMBL1962089')),('NEK9',('CHEMBL1962094','CHEMBL1962095'))]:
    me,a=globals()[nek]
    p=a.pivot_table(index='key',columns='assay_chembl_id',values='val',aggfunc='mean')
    j=me.merge(p,left_on='key',right_index=True,how='inner')
    j=j[j.base_rdkit_smiles.isin(shared)]
    for c in (c01,c1): print(nek,c,'n',len(j),'|diff|<0.05:',(abs(j.pct_inhibition-j[c])<0.05).sum())
    print(' crosstab ours active vs PKIS1uM>=50'); print(pd.crosstab(j.active,j[c1]>=50).to_string())
    print(' ours active among matched',j.active.sum(),' extreme vals >150:',(me.pct_inhibition>150).sum(), me.nlargest(3,'pct_inhibition')[['compound_id','pct_inhibition']].values.tolist())
print('----clean')
me,a=NEK9; pk=set(a.key)
s=me[me.base_rdkit_smiles.isin(shared)].copy(); s['inPKIS']=s.key.isin(pk)
print('NEK9 shared: inPKIS',s.inPKIS.sum(),'not',(~s.inPKIS).sum()); print(pd.crosstab(s.active,s.inPKIS).to_string())
me2,_=NEK2; t=me2[me2.base_rdkit_smiles.isin(shared)].merge(s[['base_rdkit_smiles','active','inPKIS']],on='base_rdkit_smiles',suffixes=('_2','_9'))
print(pd.crosstab([t.inPKIS,t.active_2],t.active_9).to_string())
print('not-in-PKIS shared examples', s[~s.inPKIS].compound_id.tolist()[:30])
