This is actually one of the most important things to understand if you're going to discuss the UQ results in your paper.

## What are Dirichlet concentration parameters?

A Dirichlet distribution is a probability distribution **over probability vectors**.

For binary classification:

[
(p_{inactive}, p_{active})
]

must satisfy:

[
p_{inactive}+p_{active}=1
]

The Dirichlet distribution describes uncertainty about those probabilities.

It is parameterized by concentration parameters:

[
\alpha = (\alpha_1,\alpha_2)
]

where each (\alpha_i > 0). ([ResearchGate][1])

---

### Intuition

Suppose:

[
\alpha = (100,5)
]

Then:

* strong evidence for class 1
* little evidence for class 2

Expected probability:

[
E[p_1]=\frac{100}{105}=0.95
]

and uncertainty is low.

---

Suppose:

[
\alpha=(1,1)
]

Then:

[
E[p_1]=0.5
]

but uncertainty is very high.

---

Suppose:

[
\alpha=(1000,1000)
]

Then:

[
E[p_1]=0.5
]

yet uncertainty is actually low because there is enormous evidence that the probability really is close to 0.5.

This is why Dirichlet models are interesting:

**the mean prediction and confidence are separated.**

Two samples can both have predicted probability 0.5 but radically different uncertainty.

---

## What were Dirichlet distributions originally for?

Historically they were developed as priors for multinomial/categorical probabilities.

Examples:

* coin flips
* dice
* survey responses
* topic modeling
* Bayesian multinomial inference

If you observe counts

| class | count |
| ----- | ----- |
| A     | 50    |
| B     | 10    |
| C     | 5     |

then the natural Bayesian posterior over class probabilities is

[
Dir(50+\alpha_0,;10+\alpha_0,;5+\alpha_0)
]

The (\alpha)'s can be interpreted as **pseudo-counts** or **evidence counts**.

That's the key intuition.

---

## Why does this connect nicely to classification?

Classification labels are categorical outcomes.

Your kinase data is essentially:

[
y \in {inactive, active}
]

or

[
y \in {nonbinder, binder}
]

So a Dirichlet distribution is a natural Bayesian object describing uncertainty in class probabilities.

---

# Why was Dirichlet GP invented?

The motivation wasn't chemistry.

It was a machine learning problem.

The authors wanted:

1. calibration
2. uncertainty estimates
3. GP-like performance
4. much lower computational cost

than standard GP classification. ([EURECOM][2])

---

Traditional GP classification uses:

[
p(y|f)
======

Bernoulli(\sigma(f))
]

or multinomial likelihoods.

Inference becomes expensive because the posterior is no longer Gaussian.

You need:

* Laplace approximation
* Expectation Propagation
* Variational inference

etc. ([ResearchGate][1])

---

Milios et al. realized:

> What if we transform the classification labels into Dirichlet parameters and then do GP regression instead of GP classification?

That is the central idea. ([ResearchGate][1])

---

# How do they convert labels into Dirichlet parameters?

Suppose binary classification.

Active compound:

[
y=(1,0)
]

Inactive compound:

[
y=(0,1)
]

They map these one-hot labels into Dirichlet concentration parameters:

Active:

[
\alpha=(1+\epsilon,\epsilon)
]

Inactive:

[
\alpha=(\epsilon,1+\epsilon)
]

where (\epsilon) is a tiny positive number. ([ResearchGate][1])

So every training point becomes a set of Dirichlet evidence values.

---

# What does the GP actually learn?

This is the subtle part.

The GP is **not learning activity directly**.

It is learning a function that predicts:

[
\log(\alpha_k)
]

for each class. ([NeurIPS Papers][3])

At a new molecule:

[
x_*
]

the GP predicts:

[
\alpha_{active}
]

and

[
\alpha_{inactive}
]

with uncertainty.

Then these are converted into probabilities:

[
p(active)
=========

\frac{\alpha_{active}}
{\alpha_{active}+\alpha_{inactive}}
]

---

# For binding affinity classification

Nothing fundamentally changes.

Your problem:

[
\text{Molecule} \rightarrow \text{Active / Inactive}
]

or

[
\text{Binder} \rightarrow \text{Nonbinder}
]

is still a categorical prediction problem.

The model interprets each compound as providing evidence for one class.

Examples:

### Known active kinase inhibitor

Prediction:

[
\alpha=(80,2)
]

Probability:

[
p(active)=0.98
]

Strong evidence.

---

### Borderline scaffold

Prediction:

[
\alpha=(3,2)
]

Probability:

[
p(active)=0.60
]

Weak evidence.

---

### Novel chemistry far from training data

Prediction:

[
\alpha=(0.6,0.6)
]

Probability:

[
p(active)=0.50
]

Very little evidence.

This is exactly where the uncertainty quantification becomes useful for drug discovery.

---

## Why might Dirichlet GP work well on your imbalanced kinase datasets?

This is actually an interesting discussion point for your paper.

The Dirichlet framework explicitly models:

1. class probabilities
2. evidence supporting those probabilities

rather than just outputting a probability.

In heavily imbalanced datasets (which your NEK datasets are), distinguishing:

* "I think this is inactive"
* "I have overwhelming evidence this is inactive"

can matter a lot.

A standard classifier may give 0.95 probability simply because most compounds are inactive.

A Dirichlet GP can additionally express whether that 0.95 comes from high evidence ((\alpha_0) large) or low evidence ((\alpha_0) small). That extra evidence representation may be one reason you observed surprisingly strong UQ performance, especially if your test compounds include sparse regions of chemical space.

In fact, if I were writing the discussion section, I'd explicitly explore whether the superior UQ you're seeing is associated with the model's ability to estimate both **class probability** and **evidence strength**, rather than probability alone. That's a mechanistic explanation that is consistent with the original Dirichlet GP formulation and with what you're observing experimentally. ([ResearchGate][1])

[1]: https://www.researchgate.net/publication/325413670_Dirichlet-based_Gaussian_Processes_for_Large-scale_Calibrated_Classification?utm_source=chatgpt.com "(PDF) Dirichlet-based Gaussian Processes for Large-scale Calibrated Classification"
[2]: https://www.eurecom.edu/en/publication/5561?utm_source=chatgpt.com "Dirichlet-based Gaussian processes for large-scale calibrated classification | EURECOM"
[3]: https://papers.nips.cc/paper_files/paper/2018/file/b6617980ce90f637e68c3ebe8b9be745-Reviews.html?utm_source=chatgpt.com "Reviews: Dirichlet-based Gaussian Processes for Large-scale Calibrated Classification"