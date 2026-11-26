import pandas as pd, numpy as np, itertools, sys
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
_DATA = str(_HERE.parents[2] / 'datasets') + '/'  # gitignored; build with main/create_datasets.py
_IN = str(_HERE.parent / 'inputs') + '/'          # external exports, not in the repo (see README)
_OUT = _HERE.parent / 'outputs'
_OUT.mkdir(exist_ok=True)
D=sys.argv[1] if len(sys.argv)>1 else _DATA+'1_deduplicated'
def kappa(a,b):
    po=np.mean(a==b); pe=a.mean()*b.mean()+(1-a.mean())*(1-b.mean()); return (po-pe)/(1-pe)
def mcc(a,b):
    tp=((a==1)&(b==1)).sum(); tn=((a==0)&(b==0)).sum(); fp=((a==0)&(b==1)).sum(); fn=((a==1)&(b==0)).sum()
    den=np.sqrt(float((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))); return (tp*tn-fp*fn)/den if den else np.nan
def fleiss(K,R=4):
    N=len(K); c=np.stack([R-K,K],1); Pb=(((c**2).sum(1)-R)/(R*(R-1))).mean(); pj=c.sum(0)/(N*R); pe=(pj**2).sum(); return (Pb-pe)/(1-pe)
d={}
for n in ['NEK2','NEK3','NEK5','NEK9']:
    df=pd.read_csv(f'{D}/{n}_binding_assay.csv'); assert df.base_rdkit_smiles.is_unique
    print(n,len(df),'act',df.active.sum(),'| active pct min',df[df.active==1].pct_binding.min(),'inactive max',df[df.active==0].pct_binding.max())
    d[n]=df.set_index('base_rdkit_smiles')
m=pd.concat({n:d[n]['active'] for n in d},axis=1); p=pd.concat({n:d[n]['pct_binding'] for n in d},axis=1)
print('union',len(m),'shared all 4',m.dropna().shape[0])
def pairwise(m,p,label):
    rows=[]
    for a,b in itertools.combinations(m.columns,2):
        s=m[[a,b]].dropna().astype(int); q=p.loc[s.index,[a,b]]
        x,y=s[a].values,s[b].values; both=((x==1)&(y==1)).sum(); either=((x==1)|(y==1)).sum()
        rows.append(dict(pair=f'{a}-{b}',n=len(s),actA=x.sum(),actB=y.sum(),both=both,jacc=both/either,agree=np.mean(x==y),kappa=kappa(x,y),mcc=mcc(x,y),rho=q[a].rank().corr(q[b].rank())))
    r=pd.DataFrame(rows); print('\n==',label); print(r.round(3).to_string()); print(r[['jacc','agree','kappa','mcc','rho']].agg(['mean','std']).round(3).to_string())
pairwise(m,p,'pairwise, all compounds shared by the pair')
s=m.dropna().astype(int); K=s.sum(1).values
print('\nshared-4 actives',s.sum().to_dict(),'count dist',pd.Series(K).value_counts().sort_index().to_dict())
fk=fleiss(K); rng=np.random.default_rng(0); bs=[fleiss(K[rng.integers(0,len(K),len(K))]) for _ in range(2000)]
print('Fleiss all shared',round(fk,3),'CI',np.percentile(bs,[2.5,97.5]).round(3))
print('all-4 Jaccard (active in all 4 / active in any)',(K==4).sum(),'/',(K>0).sum())
sa=s[K>0]; Ka=sa.sum(1).values
print('\nany-active subset n',len(sa)); print('Fleiss any-active',round(fleiss(Ka),3))
pairwise(sa,p.loc[sa.index],'pairwise within any-of-4-active subset')
print('\nspearman pct_binding, shared 4:'); print(p.loc[s.index].rank().corr().round(3))
