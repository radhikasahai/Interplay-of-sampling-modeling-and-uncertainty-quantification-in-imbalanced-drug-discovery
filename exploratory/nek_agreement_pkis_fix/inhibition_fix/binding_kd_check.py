import json,pandas as pd,numpy as np
from rdkit import Chem, RDLogger; RDLogger.DisableLog('rdApp.*')
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
_DATA = str(_HERE.parents[2] / 'datasets') + '/'  # gitignored; build with main/create_datasets.py
_IN = str(_HERE.parent / 'inputs') + '/'          # external exports, not in the repo (see README)
_OUT = _HERE.parent / 'outputs'
_OUT.mkdir(exist_ok=True)
from rdkit.Chem.MolStandardize import rdMolStandardize
R=_IN
D=_DATA + '1_deduplicated/'
lf=rdMolStandardize.LargestFragmentChooser()
def can(s):
    m=Chem.MolFromSmiles(s) if isinstance(s,str) else None
    return Chem.MolToSmiles(lf.choose(m)) if m is not None else None
files={'NEK2':'mcp-ChEMBL-get_bioactivity-1793037085623.txt','NEK3':'mcp-ChEMBL-get_bioactivity-1793037108463.txt','NEK5':'mcp-ChEMBL-get_bioactivity-1793037105919.txt','NEK9':'mcp-ChEMBL-get_bioactivity-1793037108948.txt'}
for n,f in files.items():
    j=json.load(open(R+f)); a=pd.DataFrame(j['activities']); 
    a=a[a.standard_units=='nM'].copy(); a['v']=a.standard_value.astype(float); a['key']=a.canonical_smiles.map(can)
    me=pd.read_csv(D+f'{n}_binding_assay.csv'); me['key']=me.base_rdkit_smiles.map(can)
    strong=a[(a.standard_relation=='=')&(a.v<=1000)]
    g=strong.groupby('key').agg(minKd=('v','min'),n=('v','size'),assays=('assay_chembl_id',lambda s:','.join(sorted(set(s)))))
    m=me.merge(g,left_on='key',right_index=True)
    bad=m[m.active==0]
    print(f'{n}: pulled {j["count"]}/{j["total"]} Kd rows; dataset cpds with a measured Kd<=1uM: {len(m)}, labeled inactive: {len(bad)}')
    if len(bad):
        cens=a[a.standard_relation=='>'].groupby('key').assay_chembl_id.agg(lambda s:','.join(sorted(set(s))))
        bad=bad.assign(censored_in=bad.key.map(cens))
        print(bad[['compound_id','pct_binding','minKd','assays','censored_in']].round(2).to_string(index=False))
        bad.assign(dataset=n+"_binding")[["dataset","compound_id","base_rdkit_smiles","pct_binding","minKd","assays","censored_in"]].to_csv(f"{_OUT}/binding_masked_actives_{n}.csv",index=False)
