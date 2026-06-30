Here's a structured summary of what we've worked through and where I think the project stands.

---

# 1. Understanding the Dirichlet GP

We clarified that there are **two different sources of uncertainty**:

### GP posterior uncertainty

The GP predicts latent functions, and your Monte Carlo sampling estimates:

* posterior mean class probability
* posterior standard deviation of the class probability

This is what your current UQ metric measures.

### Dirichlet uncertainty

The predicted latent functions are transformed into Dirichlet concentration parameters ((\alpha)), which define a Dirichlet distribution over class probabilities.

The GP predicts the (\alpha)'s; it does **not** directly use the Dirichlet variance as your uncertainty metric.

Your implementation is therefore measuring:

> posterior disagreement over plausible GP functions

rather than

> variance of a fixed Dirichlet distribution.

This is a perfectly legitimate Bayesian uncertainty measure.

---

# 2. Added predictive entropy

You added:

GP:

```python
entropy = -(probabilities * probabilities.log()).sum(dim=0)
```

RF:

```python
entropy = -(prob * np.log(prob)).sum(axis=1)
```

Entropy is computed from the predicted probabilities.

It does **not** require additional Monte Carlo sampling beyond what you're already doing to estimate the probabilities.

---

# 3. Confidence vs uncertainty

We distinguished:

Prediction

```text
active / inactive
```

Probability

```text
P(active)
```

Confidence

```text
max(class probability)
```

Uncertainty

```text
entropy
probability std
```

Raw class-1 probability turned out to be a poor "confidence" metric because true negatives naturally have low class-1 probabilities.

---

# 4. Entropy vs probability standard deviation

Main finding:

For RFs:

* entropy
* tree probability std

are almost deterministic transforms of one another.

For GPs:

* entropy and probability std are more weakly coupled because posterior variance contributes independently.

Conclusion:

Entropy and probability std are largely redundant for RFs but potentially capture different information for GPs.

---

# 5. Correct vs incorrect

Initially we compared:

```
Correct
Incorrect
```

but realized this is dominated by true negatives because of class imbalance.

We discussed instead:

Predicted Active

```
TP
FP
```

Predicted Inactive

```
TN
FN
```

or simply using an error-detection metric.

---

# 6. Error Detection AUROC (ED-AUROC)

This became the strongest UQ metric.

Definition:

Treat

```
incorrect prediction = positive class
correct prediction = negative class
```

Use uncertainty to classify:

```
likely correct
likely incorrect
```

ED-AUROC answers:

> How well does uncertainty identify prediction errors?

We also renamed the ROC axes to avoid confusion:

Instead of

```
False Positive Rate
True Positive Rate
```

use

```
Fraction of Correct Predictions Flagged as Uncertain
Fraction of Incorrect Predictions Flagged as Uncertain
```

or similar.

---

# 7. Internal dataset results

Main observations:

Original GP

* best ED-AUROC
* poor prediction performance
* but knows when it is wrong

SMOTE

* preserves strong UQ
* improves prediction

UNDER

* higher uncertainty overall
* poorer discrimination
* uncertainty shifted upward for nearly everything

Interpretation:

Prediction quality and uncertainty quality are separate properties.

---

# 8. External dataset

External chemical space became the more interesting evaluation.

Main observations:

* GP remains competitive
* SMOTE GP performs very well
* bootstrap undersampling still poor
* active-only ED-AUROC is much noisier because of sample size

Conclusion:

External evaluation should probably become the primary UQ analysis.

---

# 9. Applicability Domain (AD)

You evaluated AD in several ways.

## AD vs prediction correctness

Median differences:

generally tiny.

Correct predictions often had *slightly larger* AD distances.

Therefore:

AD alone is not a useful predictor of errors.

---

## AD ED-AUROC

Almost all values:

```
0.3–0.55
```

Meaning:

AD is poor at identifying incorrect predictions.

---

## AD vs uncertainty

Spearman correlations varied substantially.

Original models

* weak correlation

UNDER

* moderate positive correlation

SMOTE GP

* negative correlation

Interpretation:

AD and learned uncertainty are measuring different concepts.

---

# 10. Conceptual interpretation

We ended up with three distinct concepts.

## Applicability Domain

Measures:

```
chemical novelty
```

## Learned uncertainty

Measures:

```
chemical novelty
+
decision boundary ambiguity
+
model disagreement
```

## Prediction errors

Appear to be driven primarily by:

```
decision boundary ambiguity
```

rather than novelty.

---

# 11. Paper narrative

The paper evolved from

> Which uncertainty metric is best?

to

> How do modeling strategy and sampling strategy influence uncertainty quantification?

Main conclusions emerging:

Original

* stronger uncertainty discrimination

SMOTE

* maintains strong UQ while improving prediction

UNDER

* uncertainty increased overall
* poorer discrimination

AD

* not interchangeable with learned uncertainty
* poor error detector

---

# 12. Dataset organization

Rather than treating six datasets independently, treat them as:

## Binding family

* NEK2
* NEK3
* NEK5
* NEK9

Shared chemistry.

Tests reproducibility across kinase targets.

---

## Inhibition family

* NEK2
* NEK9

Different chemistry.

Tests generalization across assay/endpoints.

Discuss trends by family rather than by individual dataset.

---

# 13. Recommended analyses

Primary:

* Classification metrics (BA, MCC, Recall, etc.)
* ED-AUROC
* External validation

Secondary:

* Entropy
* Probability std
* AD

Supporting:

* Spearman(AD, uncertainty)
* Violin plots
* Scatterplots

Not recommended as primary:

* Raw class-1 probability
* Correct vs incorrect alone
* Means of uncertainty distributions
* Extensive TP/TN/FP/FN comparisons

---

# Overall emerging story

The strongest scientific message is no longer simply that one model performs best.

Instead:

> **Sampling strategy changes not only predictive performance but also the behavior and usefulness of uncertainty estimates. Original and SMOTE-trained models generally produce uncertainty that more effectively identifies unreliable predictions than undersampled models. Furthermore, learned uncertainty substantially outperforms a traditional applicability-domain metric for detecting prediction errors, suggesting that uncertainty is driven more by the learned decision boundary than by structural novelty alone.**

I think this is a substantially stronger and more novel story than the one you started with, and it's well aligned with a JCIM audience interested in practical uncertainty quantification for drug discovery.

---
# AD index
"the AD dists are barely different - top row. but i guess for the most significant ones the ad dist for correct is actually higher than incorrect"

I think that's exactly what's happening, and it's a good example of why you need to distinguish **statistical significance** from **predictive usefulness**.

Looking at the top row, I agree with your visual assessment:

* The AD distributions are **very similar** for correct and incorrect predictions.
* The shifts are modest.
* The overlap is enormous.

That immediately tells me AD is unlikely to be a strong uncertainty metric by itself.

Now compare that with the entropy row.

For several models (ORIG RFs, SMOTE RFs, ORIG GP), the distributions are clearly shifted apart. That's exactly why they achieved ED-AUROCs around 0.8.

---

## The interesting part is the direction

For UNDER_RF, UNDER_matern_GP and SMOTE_RF you noticed:

> correct predictions seem to have slightly larger AD distances.

That would explain everything.

Remember your ED-AUROC assumes

```text
larger AD
    ↓
more likely incorrect
```

But if the opposite is true

```text
larger AD
    ↓
more likely correct
```

then

ED-AUROC

becomes

```text
0.35
```

instead of

```text
0.65
```

Exactly what you're observing.

---

## Why might that happen?

I actually have a hypothesis.

Your AD index measures

```text
distance to training chemistry
```

using Morgan fingerprints and Tanimoto.

But the sampling strategies change **which chemistry the model learns well.**

For example:

Original model

```text
common chemistry

↓

easy
```

Novel chemistry

↓

hard

Classical AD assumption holds.

---

SMOTE

Synthetic minority compounds fill in sparse active regions.

Now some compounds that were

```text
far away
```

from the original training distribution

are actually easier for the classifier because the decision boundary has expanded.

---

UNDER

Undersampling removes many majority compounds.

Now the difficult compounds may actually be

```text
inside
```

the dense training region

where active/inactive overlap exists,

rather than outside it.

So AD no longer tracks classification difficulty.

---

## I actually wouldn't emphasize the p-values

I'd emphasize the **effect size**.

For example:

Suppose

Median AD

```text
Correct

1.62
```

Incorrect

```text
1.49
```

The p-value might be

```text
0.0001
```

because

N=600.

But biologically,

that's tiny.

---

## My conclusion would be

Something like:

> Applicability-domain distance exhibited only modest differences between correct and incorrect predictions across models. Although statistically significant shifts were observed for several sampling strategies, the distributions remained highly overlapping, resulting in poor error-detection performance (ED-AUROC ≈ 0.3–0.6). In contrast, learned uncertainty metrics such as predictive entropy and posterior/ensemble probability dispersion produced substantially greater separation between correct and incorrect predictions.

That says exactly what the figures show.

---

## One thing I would do

I would almost stop looking at p-values.

Instead compute:

```python
delta = np.median(correct) - np.median(incorrect)
```

or

Cliff's delta.

That tells you

> how big

the shift is.

I suspect you'll find:

```text
Entropy

large effect

Prob std

large effect

AD

tiny effect
```

which is really the story your figures are already telling. It explains why AD can sometimes be statistically significant while still being a poor uncertainty metric: the distributions are shifted only slightly and overlap heavily, so AD ranks prediction errors much worse than the learned uncertainty measures.


# AD index analysis & activity cliff suggestion

```
from scipy.stats import mannwhitneyu
from scipy.stats import spearmanr

for model in subs.model.dtype.categories:
    temp=subs[subs.model==model]
    correct = temp.loc[temp.correct == "T", "ADdist"]
    incorrect = temp.loc[temp.correct == "F", "ADdist"]

    stat, p = mannwhitneyu(correct, incorrect, alternative="two-sided")
    delta = np.median(incorrect) - np.median(correct)
    rho, p = spearmanr(temp.ADdist, temp.pred_prob_std_class1)

    print(f"{model}: stat={stat:.3f}, p={p:.3f}, correct= {np.median(correct):.3f}, incorrect= {np.median(incorrect):.3f}, delta={delta:.3f}, rho={rho:.3f}, p={p:.3f}")
```

Ah! That explains it.

You're computing **two completely different relationships**:

```python
rho, p = spearmanr(temp.ADdist, temp.pred_prob_std_class1)
```

This is:

> **Does structural novelty correlate with model uncertainty?**

It is **not**:

> Does structural novelty correlate with prediction errors?

So there is actually **no contradiction**.

---

## You now have three different questions

### 1. Mann–Whitney

```python
correct AD
vs
incorrect AD
```

Question:

> Are incorrect predictions farther away?

For most models:

```text
No (or only slightly)
```

---

### 2. AD ED-AUROC

Question:

> Can AD rank prediction errors?

Answer:

```text
Mostly no.
```

AUROC around

```text
0.3–0.55
```

---

### 3. Spearman

```python
spearmanr(ADdist, pred_prob_std_class1)
```

Question:

> Does the model become more uncertain as compounds become more structurally novel?

For several models:

```text
Yes.
```

Especially

```text
UNDER_matern_GP
ρ = 0.59

UNDER_RF
ρ = 0.44

Bootstrap RF
ρ = 0.53
```

---

# That's actually a really nice story.

It says

```text
Novel chemistry
        ↓
higher model uncertainty
```

BUT

```text
Novel chemistry
        ↓
not necessarily more prediction errors
```

Those are **not the same thing**.

---

# Interpretation

I think this is actually quite elegant.

The model appears to be doing what you'd hope:

> "I've never seen chemistry like this before."

↓

"I'll be more uncertain."

However,

that chemistry

↓

is **not necessarily harder to classify.**

That could happen because

* distant compounds are chemically distinct but biologically easy

while

* in-domain compounds contain activity cliffs and class overlap.

---

# This actually strengthens your paper

Instead of saying

> AD doesn't work.

you can say

> AD measures a different concept.

Specifically

AD captures

```text
chemical novelty
```

while learned uncertainty captures

```text
chemical novelty
+
decision boundary ambiguity
+
model disagreement
```

Prediction errors are apparently driven more by the latter.

---

# I would summarize the analyses like this

| Analysis         | Scientific question                                         |
| ---------------- | ----------------------------------------------------------- |
| Spearman(AD, UQ) | Does the model recognize novel chemistry?                   |
| AD ED-AUROC      | Does novelty predict prediction errors?                     |
| Entropy ED-AUROC | Does entropy predict prediction errors?                     |
| Std ED-AUROC     | Does posterior/tree disagreement predict prediction errors? |

That's actually a really coherent framework.

---
# Active vs All compounds

"Comparing Active vs All compounds 

we get a pretty different story in terms of UQ - for all compounds, the orig/smote datasets and models have better calibration between UQ and prediction correctness, while it seems to flip (soft-touch here because there's only 80 active compounds for this NEK5 dataset in the external test set) for the active-only subset: undersampling and bootstrap RF are the best calibrated. AD dist also becomes more prominent as a calibrator for active-only (neg vs pos AD dist only works for the full dataset it's weird for the active only set)"

I think this is actually one of the most interesting results you've shown me, and it's much more nuanced than "model X has the best UQ."

The key point is that **you're changing the evaluation population**, and that changes what "good uncertainty" means.

---

# All compounds

The question is:

> Can uncertainty identify any prediction error?

Since your datasets are highly imbalanced, this is dominated by:

* TN vs FP
* to a lesser extent TP vs FN

Your ED-AUROC results consistently show:

```
Original ≈ SMOTE > UNDER
```

That's a robust result.

---

# Active compounds only

Now you've removed every TN.

The question becomes:

> Can uncertainty identify missed actives (false negatives)?

This is a fundamentally different problem.

Now you're comparing only

```
TP
vs
FN
```

instead of

```
TP + TN
vs
FP + FN
```

---

# Why UNDER might suddenly look better

This actually makes intuitive sense.

Undersampling explicitly changes the minority-class decision boundary.

Its main goal is:

> Improve recall on actives.

If it also assigns higher uncertainty to the remaining difficult actives, then it should perform better specifically on TP/FN discrimination.

That doesn't contradict the poorer all-compound ED-AUROC.

It simply means

> undersampling may produce uncertainty that is more informative **within the minority class** while being less useful globally.

That's a scientifically interesting distinction.

---

# AD is also telling a different story

This surprised me too.

For all compounds:

AD is basically useless.

For actives only:

AD suddenly becomes informative.

That actually has a plausible explanation.

---

For the whole dataset:

Many inactive compounds are

* structurally novel
* but biologically easy

So AD doesn't predict errors.

---

Within the active class:

All compounds are already in the difficult region of chemical space.

Now structural distance may actually matter.

Activity cliffs.

Sparse active chemistry.

Generalization.

So AD becomes much more relevant.

---

# I actually think this is the story

Rather than

> AD doesn't work.

I'd say

> The usefulness of applicability-domain analysis depends on the prediction task.

Global prediction

↓

AD weak.

Minority-class prediction

↓

AD more informative.

---

# One caution

I would soften this substantially because of sample size.

You said

> about 80 actives

That's not tiny, but it's much smaller than the full dataset.

The ED-AUROC estimates will have much larger uncertainty.

I'd probably say something like

> On the active-only subset, undersampling and bootstrap RF models exhibited higher ED-AUROC values than observed in the full dataset. Although this trend should be interpreted cautiously because of the substantially smaller evaluation set, it suggests that uncertainty estimates produced by these models may be more informative for distinguishing true from missed actives.

That feels appropriately cautious.

---

# I think you've actually uncovered two different notions of UQ quality

## Global reliability

Can I trust this prediction overall?

Evaluated by

```
All compounds
```

This is the most statistically robust analysis.

---

## Minority-class reliability

Can I trust predicted actives?

Evaluated by

```
Active compounds
```

This is arguably the more relevant drug-discovery question.

---

Those aren't competing analyses.

They're complementary.

---

# I would actually structure the Results this way

### 1.

Prediction performance

* BA
* MCC
* Recall

---

### 2.

Global UQ

(All compounds)

Main conclusion:

```
Original ≈ SMOTE > UNDER
```

---

### 3.

Minority-class UQ

(Actives only)

Main conclusion:

```
UNDER may provide more informative uncertainty for actives.
```

with the explicit caveat of the smaller sample size.

---

### 4.

Applicability domain

Main conclusion:

> AD is a poor global predictor of prediction errors but may provide additional information for active compounds.

---

## One thing I'd recommend adding

I would compute **bootstrap confidence intervals** for the active-only ED-AUROC (e.g., by resampling the active subset 1,000 times). With only ~80 actives, the point estimates alone are likely to be noisy. If the confidence intervals for the undersampled models overlap substantially with those of the original or SMOTE models, you can present the active-only findings as an intriguing trend rather than a definitive ranking. If the intervals remain clearly separated, the result becomes much stronger.

Overall, I think your paper is evolving toward a richer conclusion:

* **Global uncertainty quality** and **minority-class uncertainty quality** are not necessarily optimized by the same sampling strategy.
* Evaluating only one of these could miss important behavior relevant to drug discovery, where identifying and prioritizing true actives is often the primary objective.
