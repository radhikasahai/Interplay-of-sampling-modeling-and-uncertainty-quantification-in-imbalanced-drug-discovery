import pandas as pd,numpy as np,re
from rdkit import Chem, RDLogger; RDLogger.DisableLog('rdApp.*')
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
_DATA = str(_HERE.parents[2] / 'datasets') + '/'  # gitignored; build with main/create_datasets.py
_IN = str(_HERE.parent / 'inputs') + '/'          # external exports, not in the repo (see README)
_OUT = _HERE.parent / 'outputs'
_OUT.mkdir(exist_ok=True)
from rdkit.Chem.MolStandardize import rdMolStandardize
lf=rdMolStandardize.LargestFragmentChooser()
def can(s):
    m=Chem.MolFromSmiles(s) if isinstance(s,str) and s else None
    return Chem.MolToSmiles(lf.choose(m)) if m is not None else None
a=pd.read_csv(_IN + 'nek2_chembl_export.csv',sep=';',low_memory=False)
a['key']=a.Smiles.map(can); a['rel']=a['Standard Relation'].astype(str).str.strip("'")
me=pd.read_csv(_DATA + '1_deduplicated/NEK2_inhibition_assay.csv'); me['key']=me.base_rdkit_smiles.map(can)
m=a[a.key.isin(set(me.key))]
print('rows',len(a),'matched rows',len(m),'dataset cpds matched',me.key.isin(set(a.key)).sum(),'/',len(me))
print(m.groupby(['Standard Type','Standard Units'],dropna=False).size().sort_values(ascending=False).head(15))
print(m.groupby(['Assay ChEMBL ID']).agg(n=('key','nunique'),d=('Assay Description',lambda s:s.iloc[0][:70]),t=('Standard Type','first')).sort_values('n',ascending=False).head(25).to_string())
m.to_pickle(str(_OUT / 'n2m.pkl')); me.to_pickle(str(_OUT / 'n2me.pkl'))
