import pandas as pd,numpy as np,re
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
_DATA = str(_HERE.parents[2] / 'datasets') + '/'  # gitignored; build with main/create_datasets.py
_IN = str(_HERE.parent / 'inputs') + '/'          # external exports, not in the repo (see README)
_OUT = _HERE.parent / 'outputs'
_OUT.mkdir(exist_ok=True)
S=str(_OUT) + '/'
m=pd.read_pickle(S+'n2m.pkl'); me=pd.read_pickle(S+'n2me.pkl')
m['v']=pd.to_numeric(m['Standard Value'],errors='coerce'); d=m['Assay Description'].fillna('')
def conc(s):
    x=re.search(r'at (\d*\.?\d+) ?(uM|nM)',s) or re.search(r'(\d*\.?\d+) ?(uM|nM) inhibitor',s) or re.search(r'at (\d*\.?\d+)(uM|nM)',s)
    if not x: return np.nan
    c=float(x.group(1)); return c/1000 if x.group(2)=='nM' else c
m['c']=d.map(conc)
t=m['Standard Type']
def conv(p,c): return 100*p/(p*(1-c)+100*c)
pct=np.where(t.isin(['Residual Activity'])|((t=='Activity')&d.str.contains('remaining|residual',case=False)),100-m.v,
     np.where(t.isin(['Inhibition','% of inhibition']),m.v,np.nan))
m['p']=pct
m['src']=np.select([t.isin(['Ki','Kd','IC50'])&(m['Standard Units']=='nM'), ~np.isnan(pct)&m.c.notna()],['K','pt'],'other')
m['conv']=np.where(m.src=='K',100/(1+m.v/1000),np.where(m.src=='pt',conv(m.p,m.c),np.nan))
m['blow']=(m.src=='pt')&((m.conv>100.5)|(m.conv<-11.2))
use=m[m.src!='other']
g=use.groupby('key').conv.mean()
j=me.merge(g.rename('pred'),left_on='key',right_index=True,how='left')
ok=(j.pred-j.pct_inhibition).abs()<1
print('dataset',len(me),'with usable chembl sources',j.pred.notna().sum(),'reproduced <1pt',ok.sum())
print('blow-up source rows among dataset cpds:',m.blow.sum())
b=m[m.blow].merge(me[['key','compound_id','pct_inhibition','active']],on='key')
print(b[['compound_id','pct_inhibition','active','Assay ChEMBL ID','Standard Type','v','c','p','conv']].round(2).to_string(index=False))
# unreproduced breakdown by source assay
bad=j[j.pred.notna()&~ok]
print('\nunreproduced',len(bad)); 
srcs=use[use.key.isin(bad.key)].groupby('Assay ChEMBL ID').key.nunique().sort_values(ascending=False).head(10); print(srcs)
j.to_pickle(S+'n2j.pkl'); m.to_pickle(S+'n2m2.pkl')
import pandas as pd,numpy as np
S=str(_OUT) + '/'
j0=pd.read_pickle(S+'n2j.pkl')[['compound_id','key','pct_inhibition','active']]; m=pd.read_pickle(S+'n2m2.pkl')
t=m['Standard Type']
m['conv2']=np.where(t=='Ki',100/(1+m.v*1.0417/1000),np.where(t=='IC50',100/(1+m.v/1000),np.where(m.src=='pt',m.conv,np.nan)))
use=m[m.conv2.notna()&(t!='Kd')]
j=j0.merge(use.groupby('key').conv2.mean().rename('pred'),left_on='key',right_index=True,how='left')
ok=(j.pred-j.pct_inhibition).abs()<1
print('with sources',j.pred.notna().sum(),'reproduced',ok.sum())
bad=j[j.pred.notna()&~ok]; flip=bad[(bad.pred>=50)!=(bad.active==1)]
print('unreproduced',len(bad),'label differs',len(flip))
print(flip[['compound_id','pct_inhibition','active','pred']].round(2).to_string(index=False))
print(m[m['Assay ChEMBL ID']=='CHEMBL960866'][['Assay Description','Document ChEMBL ID','Document Year']].drop_duplicates().to_string())
# which assays appear in unreproduced
print(use[use.key.isin(bad.key)].groupby(['Assay ChEMBL ID','Standard Type']).key.nunique().sort_values(ascending=False).head(8))
