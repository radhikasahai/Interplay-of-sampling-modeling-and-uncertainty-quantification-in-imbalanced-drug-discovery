import pandas as pd, numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.ML.Cluster import Butina
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
_DATA = str(_HERE.parents[2] / 'datasets') + '/'  # gitignored; build with main/create_datasets.py
_IN = str(_HERE.parent / 'inputs') + '/'          # external exports, not in the repo (see README)
_OUT = _HERE.parent / 'outputs'
_OUT.mkdir(exist_ok=True)
d=_DATA + '1_deduplicated/'
a=pd.read_csv(d+'NEK2_inhibition_assay.csv'); b=pd.read_csv(d+'NEK9_inhibition_assay.csv')
print(len(a),a.active.sum(),len(b),b.active.sum())
m=a.merge(b,on='base_rdkit_smiles',suffixes=('_2','_9'),how='outer')
m['cid']=m.compound_id_2.fillna(m.compound_id_9)
m['both_active']=(m.active_2==1)&(m.active_9==1)
m['either']=(m.active_2==1)|(m.active_9==1)
m['shared']=m.active_2.notna()&m.active_9.notna()
print('shared',m.shared.sum(),'either(shared)',(m.either&m.shared).sum(),'both',m.both_active.sum())
num=m.cid.str.extract(r'kdb_(\d+)')[0].astype(float)
m['series']=(num>=3747)&(num<=3775)
print('series cpds (ID range)',m.series.sum(),'of which both-active',(m.series&m.both_active).sum())
gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
fps=[gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in m.base_rdkit_smiles]
n=len(fps); dists=[]
for i in range(1,n):
    dists.extend(1-np.array(DataStructs.BulkTanimotoSimilarity(fps[i],fps[:i])))
for cut in (0.6,0.4):
    cl=Butina.ClusterData(dists,n,cut,isDistData=True)
    lab=np.empty(n,int)
    for k,c in enumerate(cl): lab[list(c)]=k
    m['cl']=lab
    ba=m[m.both_active]
    vc=ba.cl.value_counts()
    top=vc.index[0]
    sz=(m.cl==top).sum()
    inrange=m[m.series]
    print(f'--- cutoff {cut}: {len(cl)} clusters; both-active in {len(vc)} clusters: {vc.to_dict()}')
    print(f'top cluster {top}: size {sz}, both-active {vc.iloc[0]}/28, ID-range cpds in it {(m[(m.cl==top)].series).sum()}/{m.series.sum()}, non-range cpds {(m[(m.cl==top)&~m.series]).shape[0]}')
    print(' ID-range cpds spread over clusters:',inrange.cl.value_counts().to_dict())
    print(' both-active not in top cluster:',ba[ba.cl!=top][['cid','series']].values.tolist())
print('=== other cutoffs / connected components')
D=np.zeros((n,n))
k=0
for i in range(1,n):
    D[i,:i]=dists[k:k+i]; k+=i
D=D+D.T
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix
for cut in (0.65,0.7,0.75,0.8):
    cl=Butina.ClusterData(dists,n,cut,isDistData=True)
    lab=np.empty(n,int)
    for kk,c in enumerate(cl): lab[list(c)]=kk
    m['cl']=lab; ba=m[m.both_active]; vc=ba.cl.value_counts(); top=vc.index[0]
    print(f'Butina {cut}: top cluster size {(m.cl==top).sum()}, both-active {vc.iloc[0]}/28, ID-range cpds in it {m[m.cl==top].series.sum()}/29, non-range {(m[(m.cl==top)&~m.series]).shape[0]}')
for cut in (0.6,0.7):
    nc,lab=connected_components(csr_matrix(D<=cut))
    m['cc']=lab; ba=m[m.both_active]; vc=ba.cc.value_counts(); top=vc.index[0]
    print(f'single-linkage components @{cut}: top size {(m.cc==top).sum()}, both-active {vc.iloc[0]}/28, ID-range {m[m.cc==top].series.sum()}/29')
cl=Butina.ClusterData(dists,n,0.6,isDistData=True)
lab=np.empty(n,int)
for kk,c in enumerate(cl): lab[list(c)]=kk
m['cl']=lab
print(m[(m.cl==20)&~m.series][['cid','active_2','active_9','base_rdkit_smiles']].to_string())
print(m[m.cl==27][['cid','active_2','active_9']].to_string())
print('within-series max dist (ID range):',D[np.ix_(m.series.values,m.series.values)].max().round(2))
print('=== MCS')
from rdkit.Chem import rdFMCS
ms=[Chem.MolFromSmiles(s) for s in m[m.series].base_rdkit_smiles]
for thr in (1.0,0.9):
    r=rdFMCS.FindMCS(ms,threshold=thr,timeout=30,ringMatchesRingOnly=True,completeRingsOnly=True)
    q=Chem.MolFromSmarts(r.smartsString)
    print(thr,r.numAtoms,r.smartsString)
    hit=np.array([Chem.MolFromSmiles(s).HasSubstructMatch(q) for s in m.base_rdkit_smiles])
    print(' matches overall',hit.sum(),'in ID range',(hit&m.series.values).sum(),'both-active matches',(hit&m.both_active.values).sum(),'outside range',(hit&~m.series.values).sum())
