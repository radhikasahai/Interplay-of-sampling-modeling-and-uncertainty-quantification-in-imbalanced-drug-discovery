# tests

`test_adi.py` checks the applicability-domain index (`calc_AD_kmean_dist_new` in `plots/distance_distributions.py`)
against a plain-loop reference, including the self-excluded scoring of training compounds. From the repo root:

```bash
python -m pytest tests/test_adi.py
```
