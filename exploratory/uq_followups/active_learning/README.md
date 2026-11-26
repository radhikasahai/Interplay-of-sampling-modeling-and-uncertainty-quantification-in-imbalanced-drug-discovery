# Simulated active learning on the NanoBRET external set

Exploratory follow-up for the NEK UQ paper. Not part of the manuscript as of
this writing; nothing here changes any paper figure, table or results file.

**Question.** If we could buy or synthesise a handful more compounds, would
picking them by model uncertainty, or by applicability-domain distance, improve
the model more than picking at random?

**Answer.** No. Neither uncertainty-guided nor ADI-guided acquisition beats
random on test ROC-AUC or PR-AUC. The only strategy that beats random is
`exploit` (pick the highest predicted probability of being active), and mostly
on PR-AUC. For the undersampled models, uncertainty-guided picks are *worse*
than random.

## Design

The 387 shared external NanoBRET compounds are the acquisition universe. For
each dataset they are split 50/50 into a **pool** (acquirable) and a **test
set**, stratified on that NEK's NanoBRET active label, with 5 split seeds.
NEK2 and NEK9 binding and inhibition share external labels, so they share
splits.

Each run starts from the dataset's original 80% training set (biochemical
labels), then does 5 rounds of 10 compounds. After each round the picks are
added with their NanoBRET labels, the model is refit, and it is scored on that
split's held-out test half.

| | |
|---|---|
| Datasets | NEK2/3/5/9 binding, NEK2/9 inhibition (6) |
| Features | MFP only (2048-bit Morgan, radius 2) |
| Models | ORIG RF, UNDER RF, UNDER GP-M (3) |
| Strategies | random, uncertainty, ADI, exploit (4) |
| Seeds | 0–4 (5) |
| Rounds | 5 × 10 compounds = 50 acquired |
| Grid | 360 runs, 2160 rows |

Models reuse the production configurations rather than reimplementing them.
RF is `RandomForestClassifier(bootstrap=True, n_estimators=100,
random_state=42)` through `RF_functions.rf_models`; GP-M is
`GP_functions.gp_models` with the Matern kernel, 300 iterations, 4096 MC draws,
`random_state=42` and GPyTorch's default lengthscale start, as in
`main/run_prod_GP.py`. Undersampling is redone on the augmented training set
every round with `RandomUnderSampler(random_state=42)`, matching
`create_datasets.under_sampling`.

Acquisition scores:

- **random** — seeded uniform draw.
- **uncertainty** — `pred_prob_std_class1`, highest first. The RF's dispersion
  across trees, the GP's across MC draws.
- **ADI** — `calc_AD_kmean_dist_new(X_train, X_pool, k=7)`, highest first,
  recomputed each round against the full labelled training set *before*
  undersampling, so ADI picks the same compounds for every model.
- **exploit** — `pred_prob_class1`, highest first. The exploitation baseline.

Ties are broken by a seeded random key rather than row order. The random stream
is keyed on the seed alone, so for a given dataset, model and seed every
strategy starts from the same round-0 model and the same split: the comparison
against random is **paired**.

**Metrics are threshold-free only**: test ROC-AUC, test PR-AUC (average
precision) and the cumulative count of actives acquired. No recall, precision,
accuracy or anything at a 0.5 cutoff. ROC-AUC/PR-AUC on the original
biochemical holdout are recorded as a side check.

## Results

Round 0 → round 5 change on the test half, mean ± SD over 30 dataset-seeds.
"Actives" is how many of the 50 acquired compounds were active. For random this is just the external prevalence: the pool is split stratified on the external label, so a random pick is active at the real external rate (random acquired 5.4 of 50 = 10.7% on average, against 10.6% active in the test half; per dataset it tracks the prevalence within seed noise, e.g. NEK5 binding 13.2 of 50 vs 23% prevalence is the high end and NEK3 binding 2.6 vs 7% the low end). "Beats random"
counts paired runs out of 30.

| Model | Strategy | ΔROC-AUC | ΔPR-AUC | Actives | ΔROC vs random | ΔPR vs random | Beats random (ROC / PR) |
|---|---|---|---|---|---|---|---|
| ORIG RF | random | +0.106 ± 0.072 | +0.238 ± 0.169 | 5.4 | – | – | – |
| ORIG RF | uncertainty | +0.115 ± 0.089 | +0.313 ± 0.212 | 14.4 | +0.009 ± 0.045 | +0.075 ± 0.155 | 17 / 19 |
| ORIG RF | ADI | +0.092 ± 0.076 | +0.171 ± 0.164 | 4.9 | −0.014 ± 0.039 | −0.067 ± 0.102 | 14 / 9 |
| ORIG RF | exploit | +0.116 ± 0.090 | +0.335 ± 0.197 | 15.0 | +0.010 ± 0.046 | +0.097 ± 0.148 | 20 / 21 |
| UNDER RF | random | +0.141 ± 0.125 | +0.199 ± 0.190 | 5.4 | – | – | – |
| UNDER RF | uncertainty | +0.106 ± 0.119 | +0.113 ± 0.160 | 2.5 | −0.035 ± 0.056 | −0.086 ± 0.155 | 8 / 7 |
| UNDER RF | ADI | +0.132 ± 0.137 | +0.173 ± 0.206 | 4.9 | −0.009 ± 0.066 | −0.026 ± 0.172 | 16 / 14 |
| UNDER RF | exploit | +0.148 ± 0.113 | +0.266 ± 0.193 | 13.7 | +0.007 ± 0.075 | +0.067 ± 0.169 | 17 / 22 |
| UNDER GP-M | random | +0.096 ± 0.073 | +0.185 ± 0.147 | 5.4 | – | – | – |
| UNDER GP-M | uncertainty | +0.049 ± 0.074 | +0.089 ± 0.129 | 2.3 | −0.048 ± 0.065 | −0.096 ± 0.147 | 3 / 5 |
| UNDER GP-M | ADI | +0.084 ± 0.083 | +0.156 ± 0.151 | 4.9 | −0.012 ± 0.055 | −0.029 ± 0.150 | 15 / 16 |
| UNDER GP-M | exploit | +0.107 ± 0.079 | +0.267 ± 0.176 | 13.9 | +0.011 ± 0.040 | +0.083 ± 0.109 | 18 / 25 |

### Reading

1. **Every strategy helps, random included.** 50 NanoBRET compounds raise test
   ROC-AUC by 0.10–0.14 and PR-AUC by about 0.2. Much of that is the model
   adapting to a different assay, which is why the paired comparison against
   random is the number that matters, not the raw gain.

2. **Uncertainty helps only for ORIG RF, and only because it behaves like
   exploit there.** With ORIG RF it picks 14.4 actives against exploit's 15.0,
   and gains +0.075 ± 0.155 PR-AUC over random (19/30). For both undersampled
   models it is the *worst* strategy: UNDER GP-M uncertainty loses to random in
   27 of 30 runs (−0.048 ± 0.065 ROC-AUC) and acquires only 2.3 actives.

   The mechanism is visible in the probabilities. In the imbalanced ORIG RF,
   nearly everything scores near 0, so the highest-dispersion compounds are the
   ones with a non-trivial chance of being active, and ranking by SD is close to
   ranking by probability. The undersampled models place many compounds near
   0.5; their highest-SD compounds are genuinely ambiguous ones, and those turn
   out to be mostly inactive. This supports the paper's UQ framing: for the
   undersampled models the SD measures ambiguity, not where the actives are.

3. **ADI never beats random.** Paired differences are about −0.01 ROC-AUC and
   −0.03 to −0.07 PR-AUC, winning 9–16 of 30 — a coin flip. It also acquires
   slightly fewer actives than random (4.9 vs 5.4). Picking the compounds
   furthest from the training set buys diversity that does not pay off on this
   test set.

4. **Exploit is the only consistent winner, and the effect is small next to the
   spread.** It beats random on PR-AUC in 21–25 of 30 runs by +0.07 to +0.10,
   and acquires ~14 actives per 50 against ~5 for random. On ROC-AUC the
   difference is ~+0.01, inside the noise.

5. **Seed-to-seed noise exceeds every mean difference.** Paired SDs are
   0.04–0.07 (ROC-AUC) and 0.10–0.17 (PR-AUC). Test sets hold only 13–45
   actives and the per-round curves are jumpy. Any claim stronger than
   "uncertainty and ADI do not beat random here" is not supported by 5 seeds.

### Per dataset

Full table in `al_summary.csv`. Highlights:

- Clearest wins: exploit and ORIG RF uncertainty on NEK2 binding, +0.35 PR-AUC
  over random, better in 5/5 seeds.
- Clearest loss: UNDER GP-M uncertainty on NEK9 binding, −0.14 ± 0.07 ROC-AUC
  vs random, better in 0/5 seeds.
- NEK5 barely moves under any strategy (ΔROC-AUC ≈ 0). It starts highest
  (~0.84) and has the most external actives (89 of 387).
- NEK3 gains ~0.06–0.08 with no separation between strategies.

### Holdout side check

ROC-AUC on the original biochemical holdout changes by only +0.002 to +0.008
from round 0 to round 5 in every model × strategy cell. Adding NanoBRET
compounds to training does not degrade the biochemical models.

Round-0 test ROC-AUC by dataset × model (mean over seeds):

| dataset | ORIG RF | UNDER GP-M | UNDER RF |
|---|---|---|---|
| NEK2_binding | 0.685 | 0.687 | 0.563 |
| NEK2_inhibition | 0.764 | 0.811 | 0.662 |
| NEK3_binding | 0.768 | 0.748 | 0.738 |
| NEK5_binding | 0.841 | 0.836 | 0.797 |
| NEK9_binding | 0.776 | 0.743 | 0.756 |
| NEK9_inhibition | 0.839 | 0.881 | 0.865 |

## Caveats

- **Assay mismatch.** Pool labels come from the cellular NanoBRET assay while
  the training labels are biochemical. Every gain therefore mixes new chemistry
  with adaptation to a different assay, and the two cannot be separated here.
- **Not 30 independent runs.** NEK2 and NEK9 share splits and pool labels
  across binding and inhibition, so the pooled row covers effectively 4 NEKs.
- **Pool is small and already enriched.** 193–194 compounds per pool, from a
  set designed around these targets, so "random" is a stronger baseline than it
  would be against a vendor catalogue.
- **ADI is model-independent by construction** (measured on the pre-undersampling
  training set), so its three model rows differ only in the model being refit.
- 100-tree RFs give coarse probabilities and many ties, which blunts both the
  uncertainty ranking and the metrics.

## Files

| File | Contents |
|---|---|
| `run_active_learning.py` | the experiment |
| `summarize_al.py` | aggregation and the tables above |
| `al_rounds.csv` | one row per dataset × model × strategy × seed × round, with the IDs picked |
| `al_per_seed.csv` | round 0 vs round 5 per run, with paired differences vs random |
| `al_summary.csv` | per dataset × model × strategy |
| `al_summary_pooled.csv` | per model × strategy, pooled over datasets |
| `al_holdout_check.csv` | biochemical holdout, round 0 vs round 5 |
| `run.log` | run output (not committed; `*.log` is gitignored) |

## Reproducing

The per-dataset CSVs under `datasets/ORIG/` and `datasets/0_external/` are
gitignored build products, so a fresh checkout does not have them. Point
`--data-root` at a checkout that does (or regenerate them with
`main/create_datasets.py`):

```sh
cd exploratory/uq_followups/active_learning
python run_active_learning.py --data-root /path/to/ATOM_2026v1/datasets
python summarize_al.py
```

Both runs of this grid (2026-10-28 and 2026-11-18, the latter on this branch)
produced identical numbers. The ADI self-exclusion change in commit 4f544be
landed between them but does not affect pool *rankings*: it rescales the
z-score through the training reference distribution while leaving each pool
compound's mean distance to its k nearest training compounds unchanged.

Runtime: ~8 minutes with `--n-jobs 10` on an M-series Mac; ~15 minutes
competing with other work.

## Generated files
`al_summary.csv`, `al_summary_pooled.csv`, `al_holdout_check.csv` and `al_per_seed.csv` are written by `python summarize_al.py` from `al_rounds.csv` and are not committed. `al_rounds.csv` is the raw simulation output of `run_active_learning.py` (slow to regenerate), so it stays committed.

## Outputs

Scripts write to `outputs/` in this folder (gitignored).
