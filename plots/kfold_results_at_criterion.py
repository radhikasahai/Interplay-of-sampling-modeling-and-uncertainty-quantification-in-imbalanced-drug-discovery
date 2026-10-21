"""Fold-level k-fold results at the CV threshold of another criterion.

The runners write the 0.5 and balanced-accuracy rows (all_*_kfold_val_results_thresholded.csv). The
threshold tables (results/{RF,GP}_kfold_thresholds.csv) already hold a threshold for every criterion, so the
same out-of-fold predictions can be re-scored at, e.g., the MCC-optimal threshold through
threshold_utils.build_thresholded_rows, with no re-training.

Writes results/all_kfold_val_results_cv_<criterion>.csv: fold and pooled rows at 0.5 and at the
chosen criterion's threshold (the median across iterations, as in the runners).

The threshold was selected on these same out-of-fold predictions, so the numbers are mildly optimistic
operating-point estimates; the honest out-of-sample numbers are the holdout and external runs.

Run from the repo root:  .venv/bin/python plots/kfold_results_at_criterion.py [--criterion mcc]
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

cols = tu.KEY_COLS + ["iteration", "fold", "train_prevalence", tu.LABEL_COL, tu.SCORE_COL]
parts = []
for kind in ("GP", "RF"):
    preds = pd.read_csv(f"results/all_{kind}_kfold_val_preds.csv", usecols=cols)
    thr = pd.read_csv(f"results/{kind}_kfold_thresholds.csv")
    rows = tu.build_thresholded_rows(preds, thr, emit_criteria=[crit], key_cols=tu.KEY_COLS, modeling_type=kind)
    print(kind, len(rows), "rows;", rows.threshold_source.value_counts().to_dict())
    parts.append(rows)
out = pd.concat(parts, ignore_index=True)
path = f"results/all_kfold_val_results_cv_{crit}.csv"
out.to_csv(path, index=False)
print(f"wrote {path}: {len(out)} rows")
