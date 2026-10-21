"""Score the prod holdout / external predictions at CV thresholds chosen by another criterion.

The runners emit the 0.5 row and the balanced-accuracy CV row. The k-fold threshold tables
(results/{RF,GP}_kfold_thresholds.csv) already hold a threshold for every criterion
(mcc, balanced_accuracy, target_recall, target_ppr, cost_ratio), so any of them can be applied
to the saved per-compound probabilities without re-training. Scoring goes through
threshold_utils (lookup_threshold -> metrics_at), the same path the runners use.

Writes results/all_prod_results_cv_<criterion>.csv with the schema of all_*_prod_*_results.csv.

Run from the repo root:  .venv/bin/python plots/prod_results_at_criterion.py [--criterion mcc]
"""
import argparse
import sys

import pandas as pd

sys.path.insert(0, "main")
import threshold_utils as tu  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--criterion", default="mcc", choices=list(tu.CRITERIA_INPUTS))
args = parser.parse_args()
crit = tu.normalize_criterion(args.criterion)

out_rows, missing = [], []
for kind in ("RF", "GP"):
    thr = pd.read_csv(f"results/{kind}_kfold_thresholds.csv")
    for split in ("holdout", "external"):
        preds = pd.read_csv(f"results/all_{kind}_prod_{split}_preds.csv",
                            usecols=tu.KEY_COLS + ["model", "set", tu.LABEL_COL, tu.SCORE_COL])
        res = pd.read_csv(f"results/all_{kind}_prod_{split}_results.csv")
        base = res[res.threshold_source == "fixed_0.5"].set_index(tu.KEY_COLS)
        for keys, g in preds.groupby(tu.KEY_COLS, sort=False):
            lookup = dict(zip(tu.KEY_COLS, keys))
            t = tu.lookup_cv_threshold(thr, crit, missing, **lookup)
            if t is None:
                continue
            tmpl = base.loc[keys]
            meta = {**lookup, **{c: tmpl[c] for c in ("model", "strategy", "feat_type", "model_spec", "modeling_type",
                                                      "set", "n_estimators", "n_mc_samples") if c in tmpl.index}}
            row = tu.cv_threshold_row(g[tu.LABEL_COL], g[tu.SCORE_COL], t, crit,
                                      float(tmpl["train_prevalence"]), meta)
            out_rows.append(row)

tu.report_missing_thresholds(missing)
out = pd.concat(out_rows, ignore_index=True)
path = f"results/all_prod_results_cv_{crit}.csv"
out.to_csv(path, index=False)
print(f"wrote {path}: {len(out)} rows")
