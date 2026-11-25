import sys; sys.argv=['x']
exec(open('fig7_embeddings3.py').read().split("tsne = TSNE")[0])
import itertools
def run(perp,dof,ee):
    t=TSNE(perplexity=perp,metric='jaccard',initialization='pca',neighbors='exact',random_state=42,n_jobs=4,dof=dof,early_exaggeration=ee,verbose=False)
    e=t.fit(Xtr.astype(bool)); Y=np.asarray(e.transform(Xex.astype(bool))); E=np.vstack([np.asarray(e),Y]); m=metrics(E)
    m['cluster0_within_radius']=np.linalg.norm(E[lab==0]-E[lab==0].mean(0),axis=1).mean(); m['span']=np.ptp(E,0).mean(); return E,m
rows=[]
for perp,dof,ee in [(30,1,4),(40,1,6),(50,1,6)]:
    E,m=run(perp,dof,ee); np.save(f"/tmp/relax_{perp}_{dof}_{ee}.npy",E); m.update(perp=perp,dof=dof,ee=ee); rows.append(m); print({k:round(v,2) for k,v in m.items()},flush=True)
