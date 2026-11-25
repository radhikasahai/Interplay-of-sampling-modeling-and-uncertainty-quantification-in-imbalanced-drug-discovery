import sys; sys.argv=['x']
exec(open('fig7_embeddings3.py').read().split("tsne = TSNE")[0])
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
# near-duplicate check among cluster-0 consistent FPs
i0 = np.where((lab == 0) & isfp)[0]; Dd = D[np.ix_(i0, i0)]; iu = np.triu_indices(len(i0), 1); dv = Dd[iu]
print(f"cluster-0 FPs n={len(i0)}: Tanimoto distance min {dv.min():.3f} median {np.median(dv):.3f} max {dv.max():.3f}; pairs with dist<=0.1: {(dv<=0.1).sum()}/{len(dv)}, <=0.2: {(dv<=0.2).sum()}/{len(dv)}; identical fingerprints: {(dv==0).sum()}")
nn = np.sort(Dd + np.eye(len(i0)) * 9, 1)[:, 0]; print("per-FP nearest-FP distance: median %.3f max %.3f" % (np.median(nn), nn.max()))
def run(perp, ee, dof):
    t = TSNE(perplexity=perp, metric='jaccard', initialization='pca', neighbors='exact', random_state=42, n_jobs=4, early_exaggeration=ee, dof=dof, verbose=False)
    e = t.fit(Xtr.astype(bool)); Y = np.asarray(e.transform(Xex.astype(bool))); return np.vstack([np.asarray(e), Y])
S = [('p15 ee4', 15, 4, 1), ('p30 ee4 (current)', 30, 4, 1), ('p50 ee4', 50, 4, 1), ('p100 ee4', 100, 4, 1), ('p30 ee1', 30, 1, 1), ('p30 ee12 (openTSNE default)', 30, 12, 1), ('p30 ee4 dof1.5', 30, 4, 1.5)]
rows = []; fig, axs = plt.subplots(2, 4, figsize=(16, 8))
for a, (nm, p, ee, dof) in zip(axs.ravel(), S):
    E = run(p, ee, dof); np.save(f"umap_fp/sweep/E_{nm.split()[0]}_{ee}_{dof}.npy", E); m = metrics(E); span = np.ptp(E, 0).mean()
    rad = lambda g: np.linalg.norm(E[lab == g] - E[lab == g].mean(0), axis=1).mean() / span
    m.update(setting=nm, r0_pct=100 * rad(0), r1_pct=100 * rad(1)); rows.append(m)
    a.scatter(*E[lab < 0].T, s=2, c='#ccc') if False else a.scatter(E[:, 0], E[:, 1], s=2, c='#d0d0d0')
    for g, c_ in ((0, '#d7191c'), (1, '#2c7bb6'), (21, '#1a9641')): a.scatter(*E[lab == g].T, s=7, c=c_)
    a.scatter(*E[isfp].T, s=14, facecolors='none', edgecolors='k', linewidths=0.5); a.set_title(f"{nm}\nsil {m['silhouette_3_butina_clusters']:.2f} r0 {100*rad(0):.1f}% r1 {100*rad(1):.1f}%", fontsize=8); a.set_xticks([]); a.set_yticks([])
axs.ravel()[-1].axis('off'); fig.tight_layout(); fig.savefig('umap_fp/sweep/sweep_contact_sheet.png', dpi=110)
R = pd.DataFrame(rows)[['setting', 'r0_pct', 'r1_pct', 'silhouette_3_butina_clusters', 'between_over_within_mean_pairwise_distance', 'knn5_purity_consistent_FPs']]; print(R.round(2).to_string(index=False)); R.to_csv('umap_fp/sweep/sweep_metrics.csv', index=False)
