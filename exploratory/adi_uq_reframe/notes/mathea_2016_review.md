# Mathea, Klingspohn and Baumann 2016: review for the ADI justification

Citation: Mol. Inf. 2016, 35, 160-180, doi:10.1002/minf.201501019 (review article, open access).

Scope of this review: I read the full body text (all sections, pages 1 to 19) from the PDF you attached, extracted as text. I did not look at the figures themselves (only the captions of Figs 1 to 4), several equations came out garbled in the extraction (I understood them from the surrounding text), and I only skimmed the reference list for the references that matter here (Tax and Duin 1998, Sheridan 2004, Sushko 2010, Sahigara 2014). Page numbers below are the journal pages.

## 1. What the paper is

A review of how the "applicability domain" (AD) of classifiers is defined in chemoinformatics. It splits the field into two kinds of measure:

- **Novelty detection** (section 2): the AD is defined only in descriptor space, using no class labels. Range-based methods, convex hull, distance-based methods (1-NN or k-NN distance, Mahalanobis), local density, kernel density, one-class SVMs. Our ADI belongs here.
- **Confidence estimation** (section 3): the AD is defined by how reliable a single prediction is, using the classifier and the class labels. Posterior probabilities, k-NN classifier, random forest vote fractions and prediction scores, LDA, naive Bayes, neural nets, SVM margins, ensemble standard deviation. Our prediction SD belongs here.
- Section 4 covers benchmarking criteria (accuracy-versus-coverage curves and ROC curves of reliability rankings). Section 5 is conformal prediction. Section 6 is the conclusions.

It is a review, not a benchmark. It proposes no new index and runs no experiment of its own (Figs 3 and 4 are illustrations of the criteria).

## 2. What it says that bears on the ADI

**k-NN distance versus a single nearest neighbor (section 2.3, p. 163).**
- The simplest distance-based method uses the distance to the single nearest training object (1-NN).
- It is also possible to use the mean (or sum) or the maximum of the distances to the k nearest neighbors.
- The stated advantage of the k-NN distance is that it reflects local density (larger distances mean lower density). The mean "provides a smoothed estimate" of local density, while the maximum considers only the neighbor in the sparsest region.
- This is the paper's only argument for k > 1. It does not claim a measured advantage, and it does not discuss outlier robustness or give a recommended k.

**Thresholds (section 2.3, p. 165-166).**
- There are "no general rules" for the cutoff, apart from parametric tests. The usual approach is to derive it from the empirical distribution of the training molecules' own distances (k-NN distances within the training set).
- Options listed: the largest within-training k-NN distance (conservative); the 1-alpha quantile of that distribution (alpha 0.01, 0.05, 0.1); if the distances are roughly normal (the text says this should be checked), the mean plus x times the SD with x = 2 or 3; or the third quartile plus 1.5 times the IQR.
- So a z-score of the mean k-NN distance, thresholded at 2 or 3, is the "mean plus x SD" option written as a score. It is not a more complicated alternative to the plain average; it is the same quantity after a shift and rescale (so identical ranking), which is how the threshold is expressed. The paper's attribution for this rule is Tax and Duin 1998 (ref 41), not a named ADI. The text says "the exact choice certainly depends on the application."

**Local density (section 2.4, p. 166).**
- The stated problem with all distance-based methods is varying data density: a distance that is normal in a sparse region is unusual in a dense one, and a single global threshold fits only one of them.
- The remedy is a relative score: the unseen compound's distance to its nearest neighbor divided by that neighbor's own distance to its nearest neighbor, with a k-neighbor version for smoothing (mean over the k neighbors divided by the mean of their k-NN distances). The threshold for this ratio is then taken from training-set quantiles or mean plus x SD of the same score.
- This is exactly the AMPL local-density function we tested. The paper's motivation for the more complicated version is varying density, which a global z-score does not address because it uses one global mean and SD.

**Distance measure for fingerprints (sections 2.3 and 2.5, p. 163-167).**
- Euclidean distance is listed as the most common measure for continuous data. For binary variables, the paper says "plain Tanimoto similarity" is the common choice, and Jaccard/Tanimoto is "most often used" for fingerprints.
- It also says no distance or similarity measure is consistently best and that performance differences between measures are gradual (benchmarks of similarity searching with fragment descriptors).
- Section 2.5 (curse of dimensionality): distance-based methods can become unstable in high dimensions because distances concentrate and near and far neighbors become hard to tell apart. The text says this loss of contrast can be shown for unweighted Euclidean and Manhattan distances, and that Dice and Tanimoto, which ignore the common absent features, are less susceptible. It suggests removing irrelevant variables or using a model-dependent weighting, and says a model-dependent novelty detector is expected to outperform a model-independent distance.
- Relevance to us: our ADI uses Euclidean distance on 2048-bit ECFP vectors, which is not what this review recommends for binary data, and it is model-independent. A reviewer who knows this paper could raise both points. A caveat from me, not from the paper: on 0/1 vectors the Euclidean distance is the square root of the number of mismatched bits, so it does not count shared zeros the way the simple matching coefficient the paper criticizes does. On our data, 1-NN Euclidean and 1-NN Tanimoto distances rank compounds similarly (Spearman 0.88 to 0.94), and the 7-NN ADI correlates 0.82 to 0.90 with the mean 7-NN Tanimoto distance. We have not recomputed the paper's findings using a Tanimoto-based ADI.

**Scaling (p. 163).** Distances are not scale invariant; continuous descriptors should be scaled (to mean 0 and SD 1, or to [0,1]) using training-set parameters for new objects. Relevant to MOE, which we scale with training folds only.

## 3. The central message: novelty detection versus confidence estimation

- Section 6: novelty scores express the degree of remoteness from the training data, "a valuable information", but if the goal is to reduce the error rate, novelty detection is not the most efficient way, because a remote object can still lie on the correct side of the decision boundary. Confidence estimation uses the class labels; its unreliable predictions are close to the decision boundary, so rejecting them should reduce errors more efficiently than rejecting remote objects.
- It points out that most common classifiers have built-in confidence scores (posterior probabilities; for random forests the vote fraction or the mean leaf class proportion) that are rarely used to define the AD, and that rank order is useful even when the probabilities are not calibrated.
- Evidence base: the paper says benchmarks are missing, and the one large study it relies on (Sushko et al. 2010, ref 13) used a single data set. That study confirmed the tendency that novelty detection performs worse than confidence estimation for error reduction. The review states plainly that it remains unclear which scores perform well in the long run.

How this matches our results:
- It predicts what we found: prediction SD is a better general error flag than the ADI (SD beat ADI for all-error detection in 98% of holdout cells and 87% of external cells).
- Section 3.8: for ensembles, the standard deviation of the members' output is a natural confidence measure, and for two classes the variance of the ensemble members and the fraction of votes are directly related. That is the arc we saw in the P versus Std(P) plots (SD is nearly a function of P).
- The paper's own illustration (Figs 3 and 4 captions) pits the random forest prediction score as the confidence measure against the mean Euclidean distance to the 5 nearest training neighbors as the novelty measure, and compares them with ROC curves. That is very close to our design, and our ED-AUROC comparison is the same kind of analysis.
- Section 4: to get a ROC ranking from a novelty score, the paper sorts compounds *predicted positive* from closest to farthest from the training set and appends the *predicted negatives* in the reverse order. This assumes that remote predictions are unreliable for both classes, so positives near the training set are the most reliable. Our UNDER and SMOTE external results are the opposite for predicted positives: the false positives are the ones closer to the training set (low ADI). That is a place where our data run against the expectation built into the paper's ranking, so it is worth saying explicitly, as an observation rather than a contradiction of the paper (the paper makes no claim about resampled training sets).

## 4. What it does not say

- It does not claim that the mean k-NN distance, or the z-score, is better than a single nearest-neighbor distance beyond the local-density smoothing argument.
- It says nothing about class imbalance, SMOTE or undersampling, or about computing a reference distribution on a resampled training set, so it neither supports nor contradicts our decision to compute each model's ADI on its own training set.
- It does not recommend a value of k. (Sahigara 2012 uses 5; the paper's own figure uses 5; we use 7.)
- It makes no statement about the 1e-6 floor, which comes from the AMPL code.

## 5. Suggested uses in the manuscript

1. **Support for averaging over k neighbors:** cite section 2.3 (p. 163): the mean of the k nearest distances is a smoothed estimate of local density, in contrast to a single nearest neighbor. This replaces "more robust to outliers", which the paper does not say.
2. **Support for the standardization:** cite section 2.3 (p. 165-166): thresholds are commonly based on the training set's own k-NN distance distribution, including mean plus x times SD when roughly normal. This supports "rectified or plain Z-score", but the paper says the normality should be checked, and I have not checked that for our reference distributions.
3. **Framing the ADI and the SD as different kinds of measure:** the paper's own taxonomy (novelty detection versus confidence estimation) is the best way to say "complementary", and its conclusion that confidence estimation is expected to be more efficient for error reduction is consistent with our results.
4. **Anticipate the Tanimoto question:** either justify Euclidean on fingerprint bits (it is what the AMPL implementation uses and it tracks the Tanimoto distances closely on our data) or recompute with a Tanimoto-based ADI.
5. **Wording of the citation:** "following Mathea et al." is accurate for the idea (a distance-to-training-data novelty index with a threshold taken from the training set's own distances). The specific form we use (z-score of the mean 7-NN distance on Euclidean bits) is our instantiation, not a named method in the paper.

## 6. Checks I could run next (not done)

- Test whether the training sets' mean 7-NN distances are close to normal (the paper says to check), per dataset and strategy.
- Recompute the ADI with Tanimoto distance and see whether the findings change: the external-versus-holdout comparison, ED-AUROC, and the UNDER false-positive result.
- Compute the paper's signed ranking (predicted positives ordered by distance, predicted negatives in reverse) as an additional novelty-score ED-AUROC for comparison with ours.
