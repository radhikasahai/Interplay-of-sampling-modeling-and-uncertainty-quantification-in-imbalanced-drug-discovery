"""How different is the ADI from a nearest-neighbor Tanimoto distance?

Against the ORIG training set of each dataset, for the holdout and external compounds: Spearman correlation of the Tanimoto ADI
(mean of the 7 nearest, z-scored, unclipped) with (a) the 1-NN Tanimoto distance, (b) the mean Tanimoto distance to the 7 nearest
(un-standardized), and of the Euclidean 1-NN distance with the Tanimoto 1-NN distance (metric effect only).
Output: outputs/adi_vs_nn_tanimoto.csv and a summary printed.
"""
from scipy.stats import spearmanr
from sklearn.metrics import pairwise_distances

from common import *  # noqa: F401,F403

K = 7
rows = []
for nek in NEKS:
    d = pd.read_csv(REPO / f'datasets/ORIG/{nek}_MFP_ORIG.csv')
    train_X = features(d[d.subset == 'train'])
    ext = pd.read_csv(REPO / f'datasets/0_external/{nek}_MFP_external.csv')
    for split, q in [('holdout', d[d.subset == 'test']), ('external', ext)]:
        X = features(q)
        adi = calc_AD_kmean_dist_new(train_X, X, K, dist_metric='jaccard')[0]
        tani = pairwise_distances(X.astype(bool), train_X.astype(bool), metric='jaccard')
        nn1, mean7 = tani.min(axis=1), np.partition(tani, K - 1, axis=1)[:, :K].mean(axis=1)
        euc_nn1 = pairwise_distances(X, train_X).min(axis=1)
        rows.append(dict(NEK=nek, set=split, n=len(X), rho_adi_nn1=spearmanr(adi, nn1)[0], rho_adi_mean7=spearmanr(adi, mean7)[0],
                         rho_nn1_euclid_vs_tanimoto=spearmanr(euc_nn1, nn1)[0], median_nn1=np.median(nn1)))
r = pd.DataFrame(rows)
r.round(4).to_csv(OUT / 'adi_vs_nn_tanimoto.csv', index=False)
print(r.round(2).to_string(index=False))
print(r.groupby('set')[['rho_adi_nn1', 'rho_adi_mean7', 'rho_nn1_euclid_vs_tanimoto']].mean().round(2).to_string())
