from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
exec(open(str(_HERE / 'inhibition_chembl_match.py')).read().split("n2,_=NEK2")[0])
me,a=NEK9
a['ikey']=a.canonical_smiles.map(lambda s:can(s,True))
me['ikey']=me.base_rdkit_smiles.map(lambda s:can(s,True))
p=a.pivot_table(index='ikey',columns='assay_chembl_id',values='val',aggfunc='mean')
j=me.merge(p,left_on='ikey',right_index=True,how='inner')
print('iso-matched',len(j))
x=j.pct_inhibition; 
for c in ['CHEMBL1962094','CHEMBL1962095']:
    y=j[c]; ok=x.abs()<200
    print(c,'pearson(no outliers)',round(x[ok].corr(y[ok]),3),'spearman',round(x.rank().corr(y.rank()),3),'median diff',round((x-y).median(),2),'exact',(abs(x-y)<0.01).sum())
# permutation check: are dataset values a reshuffle of PKIS values?
pk1=set(a[a.assay_chembl_id=='CHEMBL1962095'].val.round(2)); pk01=set(a[a.assay_chembl_id=='CHEMBL1962094'].val.round(2))
v=me.pct_inhibition.round(2)
print('dataset values found anywhere in PKIS 1uM values',v.isin(pk1).sum(),'| 0.1uM',v.isin(pk01).sum(),'of',len(v))
# other assays in pull: any match?
allv=a  # only PKIS kept; check full pull
import json
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
_DATA = str(_HERE.parents[2] / 'datasets') + '/'  # gitignored; build with main/create_datasets.py
_IN = str(_HERE.parent / 'inputs') + '/'          # external exports, not in the repo (see README)
_OUT = _HERE.parent / 'outputs'
_OUT.mkdir(exist_ok=True)
full=pd.DataFrame(json.load(open(R+'NEK9_inhibition_chembl.json'))['activities'])
full['v']=full.standard_value.astype(float).round(2)
hits=full[full.v.isin(set(v))].groupby('assay_chembl_id').size().sort_values(ascending=False).head(5); print(hits)
j['d']=x-j['CHEMBL1962095']
print(j[['compound_id','pct_inhibition','CHEMBL1962094','CHEMBL1962095','d']].sample(15,random_state=1).round(2).to_string())
# is there a consistent mapping like a shift in index order?
j=j.sort_values('compound_id')
print('---fit')
ok=j.pct_inhibition.abs()<200
for c in ['CHEMBL1962094','CHEMBL1962095']:
    b=np.polyfit(j.loc[ok,c],j.loc[ok,'pct_inhibition'],1); r=j.loc[ok,'pct_inhibition']-np.polyval(b,j.loc[ok,c])
    print(c,'slope %.3f int %.2f resid sd %.2f'%(b[0],b[1],r.std()))
X=np.c_[j.loc[ok,['CHEMBL1962094','CHEMBL1962095']].values,np.ones(ok.sum())]
co,*_=np.linalg.lstsq(X,j.loc[ok,'pct_inhibition'].values,rcond=None); print('both',co.round(3),'resid sd',(j.loc[ok,'pct_inhibition'].values-X@co).std().round(2))
# rank-based percentile? compare dataset value to percentile rank of 0.1uM
pr=j['CHEMBL1962094'].rank(pct=True)*100; print('corr with percentile of 0.1uM',round(j.pct_inhibition[ok].corr(pr[ok]),3))
print('which compounds match exactly:',j[abs(j.pct_inhibition-j.CHEMBL1962095)<0.01].compound_id.tolist(), j[j.pct_inhibition.round(2).isin(set(a.val.round(2)))].compound_id.tolist()[:20])
print('---cross')
lut=a.assign(v=a.val.round(2)).groupby('v').agg(mol=('molecule_chembl_id','first'),asy=('assay_chembl_id','first'))
k2mol=a.groupby('ikey').molecule_chembl_id.first()
jj=me[me.pct_inhibition.round(2).isin(lut.index)].copy()
jj['val_owner']=jj.pct_inhibition.round(2).map(lut.mol); jj['val_assay']=jj.pct_inhibition.round(2).map(lut.asy); jj['own_mol']=jj.ikey.map(k2mol)
print(jj[['compound_id','pct_inhibition','own_mol','val_owner','val_assay']].to_string())
print('---hill')
def at1(p,c):  # p=% inh at conc c (uM) -> % at 1uM, Hill=1
    p=np.clip(p,0.01,99.99); ic=c*(100/p-1); return 100/(1+ic)
y=j.pct_inhibition; ok=y.abs()<200
m01=at1(j.CHEMBL1962094,0.1); m1=j.CHEMBL1962095
for name,mm in [('from 0.1uM',m01),('1uM direct',m1),('mean of both',(m01+m1)/2)]:
    d=(y-mm)[ok]; print(name,'median|d| %.2f  within1pt %d  r %.3f'%(d.abs().median(),(d.abs()<1).sum(),y[ok].corr(mm[ok])))
# implied IC50 from dataset values for patent series bins
for v in [95.238095,89.928058,66.666667,30.864198,16.666667,3.225806452,8.759124088]: print(v,'-> IC50 uM %.3f'%(100/v-1))
# fit IC50 from both points (Hill=1 least squares in logit) and predict at 1uM
def fit(p01,p1):
    best=None
    for lic in np.linspace(-4,3,2000):
        ic=10**lic; e=(100/(1+ic/0.1)-p01)**2+(100/(1+ic)-p1)**2
        if best is None or e<best[0]: best=(e,ic)
    return 100/(1+best[1])
mf=np.array([fit(a_,b_) for a_,b_ in zip(j.CHEMBL1962094,j.CHEMBL1962095)])
d=(y.values-mf)[ok.values]; print('2-pt Hill fit -> 1uM: median|d| %.2f within1 %d r %.3f'%(np.median(abs(d)),(abs(d)<1).sum(),np.corrcoef(y.values[ok.values],mf[ok.values])[0,1]))
print('---resid')
j['pred']=(m01+m1)/2; j['d']=y-j.pred
r=j[j.d.abs()>=1]; print(len(r)); print(r[['compound_id','pct_inhibition','CHEMBL1962094','CHEMBL1962095','pred','d']].round(2).to_string())
print('---unclipped')
u01=100/(1+0.1*(100/j.CHEMBL1962094-1)); pu=(u01+m1)/2; du=y-pu
print('within 1pt',(du.abs()<1).sum(),'of',len(j),'| within 5%:',((du.abs()/y.abs().clip(lower=1))<0.05).sum())
print(j.assign(pu=pu,du=du)[du.abs()>=1][['compound_id','pct_inhibition','CHEMBL1962094','CHEMBL1962095','pu']].round(2).to_string())
