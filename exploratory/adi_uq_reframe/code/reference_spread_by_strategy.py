"""What does one ADI unit mean in each sampling strategy's training set?

For each dataset and strategy (ORIG, SMOTE, UNDER): training set size, the mean (mu) and SD (sigma) of the training compounds' own mean
Tanimoto distance to their 7 nearest other training compounds (the reference the z-score divides by), and the SD of the holdout and
external ADI. sigma is the Tanimoto distance per ADI unit; a large sigma (SMOTE, whose training set mixes real and synthetic compounds)
compresses the ADI of real query compounds, so ADI values are not comparable across strategies.
Output: outputs/reference_spread_by_strategy.csv and a summary printed.
"""
from common import *  # noqa: F401,F403

K = 7
rows = []
for nek in NEKS:
    ext = features(pd.read_csv(REPO / f'datasets/0_external/{nek}_MFP_external.csv'))
    for samp in STRATEGIES:
        d = pd.read_csv(REPO / f'datasets/{samp}/{nek}_MFP_{samp}.csv')
        X = features(d[d.subset == 'train'])
        hold, ref, _ = calc_AD_kmean_dist_new(X, features(d[d.subset == 'test']), K, dist_metric='jaccard')
        extd = calc_AD_kmean_dist_new(X, ext, K, dist_metric='jaccard')[0]
        rows.append(dict(NEK=nek, strategy=samp, n_train=len(X), mu=np.mean(ref), sigma=np.std(ref),
                         sd_adi_holdout=np.std(hold), sd_adi_external=np.std(extd),
                         median_adi_holdout=np.median(hold), median_adi_external=np.median(extd)))
r = pd.DataFrame(rows)
r.round(4).to_csv(OUT / 'reference_spread_by_strategy.csv', index=False)
print(r.groupby('strategy')[['n_train', 'mu', 'sigma', 'sd_adi_holdout', 'sd_adi_external']].mean().round(2).to_string())
