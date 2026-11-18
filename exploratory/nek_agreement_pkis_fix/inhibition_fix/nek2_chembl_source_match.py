import pandas as pd,numpy as np,re
from rdkit import Chem, RDLogger; RDLogger.DisableLog('rdApp.*')
from rdkit.Chem.MolStandardize import rdMolStandardize
lf=rdMolStandardize.LargestFragmentChooser()
def can(s):
    m=Chem.MolFromSmiles(s) if isinstance(s,str) and s else None
    return Chem.MolToSmiles(lf.choose(m)) if m is not None else None
a=pd.read_csv('/mnt/user-data/uploads/hearth/fa765071-43e5-4c49-8df0-91449798926f/fa765071-43e5-4c49-8df0-91449798926f.csv',sep=';',low_memory=False)
a['key']=a.Smiles.map(can); a['rel']=a['Standard Relation'].astype(str).str.strip("'")
me=pd.read_csv('/mnt/user-data/uploads/ATOM_2026v1/datasets/1_deduplicated/NEK2_inhibition_assay.csv'); me['key']=me.base_rdkit_smiles.map(can)
m=a[a.key.isin(set(me.key))]
print('rows',len(a),'matched rows',len(m),'dataset cpds matched',me.key.isin(set(a.key)).sum(),'/',len(me))
print(m.groupby(['Standard Type','Standard Units'],dropna=False).size().sort_values(ascending=False).head(15))
print(m.groupby(['Assay ChEMBL ID']).agg(n=('key','nunique'),d=('Assay Description',lambda s:s.iloc[0][:70]),t=('Standard Type','first')).sort_values('n',ascending=False).head(25).to_string())
m.to_pickle('/tmp/claude-0/-home-claude/3e14674e-c36b-52b5-9f3c-0db340216c94/scratchpad/n2m.pkl'); me.to_pickle('/tmp/claude-0/-home-claude/3e14674e-c36b-52b5-9f3c-0db340216c94/scratchpad/n2me.pkl')
