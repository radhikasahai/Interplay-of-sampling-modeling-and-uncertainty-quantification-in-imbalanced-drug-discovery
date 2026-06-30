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


# more dirichlet explanation
"explain more about dirichlet why are they called concentration parameters. so alpha values are the epsilons??"


This is exactly the point where most ML papers hand-wave, but understanding it makes Dirichlet GPs much more intuitive.

## First: why are they called "concentration" parameters?

Imagine binary classification.

The Dirichlet distribution is a distribution over possible probabilities:

[
p=(p_{inactive},p_{active})
]

where

[
p_{inactive}+p_{active}=1
]

The parameters

[
\alpha=(\alpha_1,\alpha_2)
]

control **how concentrated the distribution is around its mean**. That's where the name comes from.

---

### Example 1

[
\alpha=(1,1)
]

Mean:

[
(0.5,0.5)
]

The distribution is very spread out.

Possible probabilities like:

* (0.1,0.9)
* (0.5,0.5)
* (0.9,0.1)

all have substantial probability.

This corresponds to **little evidence**.

---

### Example 2

[
\alpha=(100,100)
]

Mean is still:

[
(0.5,0.5)
]

but now the distribution is extremely concentrated near 0.5.

Probabilities like:

* (0.49,0.51)
* (0.50,0.50)
* (0.51,0.49)

dominate.

This corresponds to **a lot of evidence**.

---

Notice:

[
(1,1)
]

and

[
(100,100)
]

have the **same mean prediction** but radically different uncertainty.

That's the key idea.

---

## The role of the total concentration

Define:

[
\alpha_0 = \sum_k \alpha_k
]

For binary:

[
\alpha_0=\alpha_1+\alpha_2
]

This quantity is often called:

* concentration
* evidence
* strength

in Dirichlet literature.

Large (\alpha_0):

* low uncertainty
* lots of evidence

Small (\alpha_0):

* high uncertainty
* little evidence

---

## Are the α values the epsilons?

Not exactly.

This is where there are two different uses of alpha.

### Classical Bayesian Dirichlet

Suppose you observe counts:

| class    | count |
| -------- | ----- |
| Active   | 50    |
| Inactive | 10    |

You might use:

[
Dir(50+1,;10+1)
]

or

[
Dir(50+\alpha_{prior},;10+\alpha_{prior})
]

The counts themselves become the concentration parameters.

Here:

[
\alpha=(51,11)
]

---

### Dirichlet GP paper

Milios et al. start with one-hot labels.

Active compound:

[
y=(1,0)
]

Inactive compound:

[
y=(0,1)
]

They cannot use zero concentrations because:

[
\alpha_i > 0
]

must hold.

So they define something like:

Active:

[
\alpha=(1+\epsilon,\epsilon)
]

Inactive:

[
\alpha=(\epsilon,1+\epsilon)
]

where (\epsilon) is tiny.

---

Here the **epsilon is not the concentration parameter itself**.

The actual concentration parameters are:

[
(1+\epsilon,\epsilon)
]

For example:

[
\epsilon=0.01
]

gives

[
\alpha=(1.01,0.01)
]

---

## Why do this?

Think about an active training point.

You want the expected probability to be close to:

[
(1,0)
]

The Dirichlet mean is:

[
E[p_k]
======

\frac{\alpha_k}{\alpha_0}
]

So:

[
E[p_{active}]
=============

# \frac{1.01}{1.02}

0.99
]

which is nearly a one-hot label.

---

## What does the GP learn?

This is the part that clicked for me when I first read the paper.

The GP is **not learning probabilities**.

The GP is learning functions that predict the concentration parameters.

For a new molecule it might predict:

[
\alpha=(80,20)
]

Then:

Mean probability:

[
p(active)=\frac{20}{100}=0.20
]

Evidence:

[
\alpha_0=100
]

High evidence.

---

Another molecule:

[
\alpha=(0.8,0.2)
]

Mean probability:

[
p(active)=0.20
]

same prediction!

But

[
\alpha_0=1
]

Very little evidence.

---

This is the crucial thing for your paper:

| α         | Mean probability | Evidence |
| --------- | ---------------- | -------- |
| (80,20)   | 0.20             | High     |
| (0.8,0.2) | 0.20             | Low      |

A standard classifier only sees the 0.20.

A Dirichlet model distinguishes between:

> "I'm pretty sure it's inactive"

and

> "I guess it's inactive, but I don't have much evidence."

That extra evidence dimension is fundamentally what the Dirichlet GP is buying you, and it may be closely related to why its uncertainty behavior looked unexpectedly good in your kinase experiments.

---
# more dirichlet explanation continued
"so the alphas describe the variance around the mean whether it's tightly packed or spread out. but you'r starting with if alpha is this, then the distribution is this, but in the gp model you're calculating alpha based on the data you already have? so its going in the opposite direction im confused"


Yes! I think you've identified exactly the conceptual jump that's causing confusion.

You're thinking about Dirichlet distributions the way a Bayesian statistician would:

> "I choose some (\alpha)'s, therefore I get a Dirichlet distribution."

But the Dirichlet GP is doing almost the reverse:

> "I have data, therefore I want to infer what (\alpha)'s would explain that data."

Let's walk through it.

---

## Classical Dirichlet

Suppose I tell you:

[
\alpha=(100,20)
]

Immediately you know:

Mean probability:

[
\frac{100}{120}=0.833
]

and uncertainty is fairly small because total concentration

[
\alpha_0=120
]

is large.

In classical Bayesian statistics, the (\alpha)'s are the starting point.

---

## Dirichlet GP training

Now imagine a single training point:

Active compound.

Label:

[
y=(1,0)
]

The GP cannot directly regress on class labels very well.

Milios et al. construct artificial Dirichlet targets:

[
\alpha=(1+\epsilon,\epsilon)
]

This is just a mathematical trick to convert classification into a regression problem. The training label itself does **not** contain uncertainty information. Every active compound gets essentially the same target.

---

## What the GP actually learns

The GP sees many compounds:

| Features | Label    |
| -------- | -------- |
| x₁       | Active   |
| x₂       | Active   |
| x₃       | Inactive |
| x₄       | Active   |

and learns a smooth function

[
x \rightarrow \log(\alpha_k)
]

for each class.

So after training, when you give it a new molecule, the GP predicts:

[
\alpha_{active}
]

and

[
\alpha_{inactive}
]

---

This is the key point:

**The GP is not computing (\alpha) from counts.**

The GP is predicting (\alpha) from molecular descriptors.

---

Think of it like this:

Training phase:

```text
Molecule --> target alpha
```

Prediction phase:

```text
New molecule --> GP --> predicted alpha
```

---

## Where does the uncertainty come from?

This is even subtler.

Suppose the GP predicts:

[
\log(\alpha_{active}) = 4.0
]

with posterior variance

[
0.01
]

Very certain GP prediction.

After exponentiation:

[
\alpha_{active}\approx 55
]

and that prediction is stable.

---

Now consider a molecule far from the training set.

The GP might predict:

[
\log(\alpha_{active})=4.0
]

with variance

[
2.0
]

Now when you sample from the GP posterior, you might get:

[
\alpha_{active}
===============

20,50,100,10,70
]

etc.

The uncertainty is coming from the GP posterior over the latent function, not directly from the Dirichlet itself.

---

## This is the part I think is most relevant to your implementation

When you do Monte Carlo sampling:

```python
for i in range(1000):
    sample latent GP
    compute alpha
    compute p(active)
```

the spread in (p(active)) is mostly reflecting:

> How uncertain is the GP about the latent function at this molecule?

not

> What is the variance formula of the Dirichlet distribution?

These are related but not identical.

---

There are actually **two layers of uncertainty**:

### Layer 1: GP uncertainty

The GP doesn't know exactly what (\alpha) should be.

You sample:

[
\alpha=(80,20)
]

or

[
\alpha=(50,50)
]

or

[
\alpha=(120,30)
]

This is what your Monte Carlo procedure captures.

---

### Layer 2: Dirichlet uncertainty

Even if I fixed:

[
\alpha=(80,20)
]

there is still a Dirichlet distribution over probabilities.

The mean is

[
0.8
]

but there is a small variance around 0.8 because (\alpha_0=100).

This uncertainty exists even if the GP were perfectly certain.

---

Most Dirichlet GP papers—and I suspect your code as well—focus primarily on **Layer 1**, the GP posterior uncertainty, because that's the epistemic uncertainty people care about for UQ.

---

So when you report:

[
SD(p)
]

from Monte Carlo samples, you're not really measuring

> "How wide is the Dirichlet distribution?"

You're measuring

> "How much do the predicted class probabilities change as I sample plausible GP functions from the posterior?"

That's actually a very Bayesian GP-style uncertainty measure and is likely the main reason it compares naturally to RF tree disagreement. The RF trees give multiple plausible predictors; the GP posterior samples give multiple plausible latent functions. Both produce a distribution of class probabilities whose standard deviation becomes your UQ metric.

---
# third explanation part
"ok so for each compound in the training set there's a "true" alpha (1+eps, eps) if active and (eps, 1+eps) if inactive
then the GP looks at the vector of descriptors and does [[math]] to try to convert those vectors all at once into something close to the true values, but the alphas that come out of the function are not exactly (1,0) but maybe (1.5,0.2) and (4,1) and then new ones are predicted and get values of alpha according to the smooth function

but if there are more points close to each other in molecular descriptor space that are all (1,0) then the function predictions for that set of descriptors are more similar to each other / "converge" so the prediction is more certain because it has seen more data points there?

what does that have to do with alpha? or concentration? or uncertainty?

here's my actual predict function:

def predict(self, input, n_samples=256, compute_uq=True)..."

Yes. You're actually very close, and looking at your code helped a lot because now I can see exactly what uncertainty you're computing.

Let's separate **training**, **prediction**, and **uncertainty**.

---

# Step 1: What the GP is trained on

You basically said:

> for each compound in the training set there's a "true" alpha

That's essentially correct.

Active:

[
\alpha=(1+\epsilon,\epsilon)
]

Inactive:

[
\alpha=(\epsilon,1+\epsilon)
]

Those are the targets.

The GP is trying to learn

[
x \rightarrow \log(\alpha)
]

where (x) is your molecular descriptor vector.

---

# Step 2: What happens after training

Suppose you have many nearby compounds:

```text
descriptor space

A(active)
B(active)
C(active)
D(active)
```

all clustered together.

The GP learns:

> "In this region, alpha_active tends to be large and alpha_inactive tends to be small."

Now a new compound lands nearby.

The GP prediction is constrained by all those neighboring observations.

So yes:

> the prediction becomes more certain because it has seen more similar data nearby

That's standard GP behavior.

Not specifically Dirichlet behavior.

---

# This is the crucial distinction

There are actually two different objects:

### GP uncertainty

How uncertain am I about the latent function?

### Dirichlet uncertainty

Given a particular alpha, how spread out is the resulting probability distribution?

These are not the same thing.

---

# Looking at your code

The key line is:

```python
samples = dist.sample(torch.Size((n_samples,))).exp()
```

Here:

```python
dist
```

is the GP posterior.

So you're sampling:

[
f^{(1)},f^{(2)},\ldots,f^{(256)}
]

from the GP.

Then:

```python
.exp()
```

converts those latent values into positive quantities.

Essentially:

[
\alpha^{(i)}
============

\exp(f^{(i)})
]

for each Monte Carlo draw.

---

Then:

```python
normalized = samples / samples.sum(-2, keepdim=True)
```

This computes:

[
p_k^{(i)}
=========

\frac{\alpha_k^{(i)}}{\sum_j \alpha_j^{(i)}}
]

which is the expected class probability implied by that alpha.

---

Then:

```python
probabilities = normalized.mean(0)
```

gives

[
E[p]
]

and

```python
prob_stds = normalized.std(0)
```

gives

[
SD(p)
]

---

# Here's the surprising thing

I don't think your uncertainty is really coming from the Dirichlet concentration.

It's mostly coming from the GP posterior.

Why?

Because you're sampling:

```python
dist.sample(...)
```

not

```python
Dirichlet(alpha).sample(...)
```

---

Suppose the GP were perfectly certain.

Then every sample would produce roughly:

```python
alpha = (50,5)
```

and therefore:

```python
p = (0.91,0.09)
```

every time.

Your standard deviation would be near zero.

---

Suppose the GP is uncertain.

Then you might get:

```python
alpha=(50,5)
alpha=(20,15)
alpha=(80,3)
alpha=(10,30)
```

Different probabilities emerge.

Now:

```python
prob_stds
```

becomes large.

---

So your UQ metric is basically:

> How much does the class probability change across plausible GP functions?

This is classic GP epistemic uncertainty.

---

# Then what is alpha doing?

Alpha is acting as an intermediate representation.

The GP predicts alpha.

Alpha determines the probability.

But your uncertainty isn't directly measuring alpha concentration.

---

Think of your pipeline as:

```text
Descriptors
    ↓
GP posterior
    ↓
Samples of latent functions
    ↓
Samples of alpha
    ↓
Samples of probabilities
    ↓
SD(probabilities)
```

The variance you're reporting comes primarily from the top of the pipeline (GP uncertainty), not the bottom (Dirichlet concentration).

---

# What would "Dirichlet uncertainty" look like?

Suppose I fix:

[
\alpha=(100,10)
]

exactly.

No GP uncertainty.

The Dirichlet itself still has variance:

[
Var(p_k)
========

\frac{\alpha_k(\alpha_0-\alpha_k)}
{\alpha_0^2(\alpha_0+1)}
]

When (\alpha_0) is large, that variance is small.

When (\alpha_0) is small, that variance is large.

That's the uncertainty that comes directly from the concentration parameters.

---

# For your paper

I think the most accurate description of your current metric is:

> Uncertainty was estimated as the standard deviation of class probabilities obtained from Monte Carlo samples of the Dirichlet GP posterior.

I would **not** describe it as:

> uncertainty derived from Dirichlet concentration parameters

because your code is not actually computing Dirichlet variance formulas.

It's propagating **GP posterior uncertainty** through the Dirichlet transformation.

And honestly, that's probably better for your application because it's much closer to the RF uncertainty you're comparing against. Both are measuring disagreement among plausible models:

* RF: disagreement among trees
* DGP: disagreement among posterior GP samples

which makes the comparison conceptually very clean.
