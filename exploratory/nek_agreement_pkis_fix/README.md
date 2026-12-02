# NEK dataset agreement and PKIS inhibition fix: summary

Written 2026-11-18 from the thread "Measure binding dataset active-call agreement". Everything here is
provenance for the UQ paper. The scripts are one-off analyses written against a specific checkout and a ChEMBL
export, so paths may need editing before re-running. Numbers marked **(paper)** appear in the manuscript text.

## What was asked and found

1. **How much do the four NEK binding datasets agree on which compounds are active?**
   Same compound panel, different kinases, so low overlap reflects selectivity, not assay disagreement.
   - 1,233 compounds are in all four binding datasets (active = % binding >= 50).
   - Pairwise Jaccard of the active sets is 0.06-0.27, mean 0.16 **(paper)**. Fleiss' kappa is 0.23
     (bootstrap 95% CI 0.16-0.29), pairwise Cohen's kappa 0.07-0.39. Kappa is for the SI only; Jaccard is the
     headline because it is familiar.
   - 199 compounds are active on at least one NEK: 142 on one only, 34 on two, 18 on three, 5 on all four **(paper)**.
   - Do not compute kappa on the "active in at least one" subset. Removing the joint negatives forces kappa
     negative by construction (-0.12 here).
2. **Inhibition agreement (NEK2 vs NEK9).** 386 shared compounds, of which 357 match GSK_PKIS Nanosyn assays in
   ChEMBL (NEK2 CHEMBL1962088/89, NEK9 CHEMBL1962094/95, 0.1 and 1 uM). The other 29 are one tetracyclic patent
   series (kdb_3747-3775) that is not in ChEMBL and has binned values. After the fix below, 28 of the 42 shared
   actives are active in both (Jaccard 0.67 **(paper)**), and 25 of those 28 are
   from that series. On PKIS compounds alone the Jaccard is 0.21 (3 of 14), so the headline number is driven by one
   series.
3. **Why the dataset % inhibition values did not match ChEMBL.** Not shuffled. For PKIS compounds the value is
   `mean(p_1uM, conv(p_0.1uM))` with the Hill=1 conversion `conv(p) = 100p/(0.9p + 10)`. Without clipping, this reproduces 360 of
   364 matched compounds in the pre-fix values; with p clipped (item 5), it reproduces 361 of 364 in the post-fix
   values. For p < 0 the unclipped conversion is undefined and blows up near p = -11.1.
4. **The bug.** Negative 0.1 uM readings blew up and made three false actives: NEK9 kdb_3207 (10,530%, train) and
   kdb_3153 (203%, test), and NEK2 kdb_3264 (159%, test). Train/test here refers to the split before the fix; in the
   current split (item 5) all three are in train.
5. **The fix.** Clip p to [0, 100] before converting (`inhibition_fix/fix_pkis_conversion.py`, first applied in commit `203e9d4`; main now holds only the
   corrected data). 76
   values were corrected (`inhibition_fix/pkis_conversion_corrections.csv`, the script's input; no script rebuilds it). The fix script patches labels in
   place and keeps each compound's train/test subset; the first re-run used that split (holdout actives: NEK9 7, NEK2
   27; train actives: NEK9 33, NEK2 112). On 2026-11-18 the inhibition data were re-split with
   `main/create_datasets.py`, which stratifies on the corrected labels, and the NEK2 and NEK9 inhibition models were
   retrained on that split (commit `3eff138`, PR #38). `paper_results/` on main holds this run; the binding datasets
   did not change. The paper does not mention the fix: the Methods present the PKIS conversion as correct from the
   start, so the corrected values are simply the dataset.

   Effect of the clip (counts from the corrections file, no compound lists):

   | Dataset | PKIS values corrected | Actives that became inactive | Inactives that became active |
   |---|---|---|---|
   | NEK2 inhibition | 41 | 1 | 0 |
   | NEK9 inhibition | 35 | 2 | 0 |

   | Inhibition split (actives / compounds) | Before the fix | Current (re-split) |
   |---|---|---|
   | NEK9 all | 42 / 393 (10.7%) | 40 / 393 (10.2%) **(paper)** |
   | NEK9 train | 34 / 314 (10.8%) | 32 / 314 (10.2%) |
   | NEK9 holdout | 8 / 79 (10.1%) | 8 / 79 (10.1%) |
   | NEK2 all | 140 / 2,024 (6.9%) | 139 / 2,024 (6.9%) |
   | NEK2 train | 112 / 1,619 (6.9%) | 111 / 1,619 (6.9%) |
   | NEK2 holdout | 28 / 405 (6.9%) | 28 / 405 (6.9%) |

   - NEK9 inhibition holdout ROC-AUC is 0.99 (0.985-0.991) for all nine final MFP models; average precision is
     0.77-0.91. This is not a real generalisation result: 6 of the 8 holdout actives are near-duplicates of training
     compounds (ECFP4, 2048 bits, Tanimoto distance <= 0.2; 5 of the 6 near a training active, none at distance 0),
     5 of the 8 are in the 29-compound series, and 26 of all 40 actives are in that series. NEK2 inhibition has 14 of
     28 holdout actives within 0.2.
6. **NEK2 inhibition check against a full ChEMBL export.** 1,339 of 1,426 traceable values are reproduced by the
   rule "inhibition-type data only, Ki x 1.0417, single-point Hill=1, mean" (1,374 against the pre-fix values; the
   script does not clip p). kdb_3264 is the only label the fix flipped.
   598 compounds are not from ChEMBL and are unverifiable (values in a sane range). Source-selection oddities,
   not bugs and undecided: kdb_2211 is inactive despite IC50 21 nM (CHEMBL960866), and kdb_1048 is active on a
   single Ki.
7. **Same trick in the binding data?** No blow-ups (Kd -> % is bounded). But censored Kinobeads "Kd > 30 uM"
   values are averaged as 30 uM (3.2%) in % space with real Davis Kd values, which pushes about 8-9 compounds with
   Kd <= 1 uM below the 50% cut and labels them inactive (lists in `binding_masked_actives_NEK*.csv`). Decision
   (Amanda): leave the binding data as is and add a note to the Methods. AMPL's censored-MLE
   `aggregate_assay_data()` was not used; applying it flips no labels, and the alternative "ignore censored values
   when a real value exists" flips 7. The censored-MLE check file was dropped.
8. **Is the 29-compound series reproduced by Butina at 0.6?** No (`series_butina_check.py`; Morgan r2/2048,
   Tanimoto distance = 1 - similarity, label-free, pooled NEK2+NEK9 inhibition compounds).
   - At 0.6 the series splits in two clusters (25 + 4 compounds). The larger cluster has 21 of the 28
     both-active compounds and 2 unrelated compounds (kdb_968, kdb_1048).
   - 0.65 and 0.7 shrink the top cluster to 14 of 28; 0.75 grows to 97 compounds, 77 of them outside the series;
     0.4 fragments the series into 4 clusters; single linkage at 0.6 chains into one 1,132-compound component.
   - The maximum common substructure of the 29 compounds (21 atoms, tetracyclic core) matches exactly those 29 and
     nothing else among the 2,031 unique pooled compounds, and 25 of the 28 both-active compounds. A substructure
     definition is the way to state the "25 of 28" claim reproducibly.

## Scripts

| Script | What it does | Status |
|---|---|---|
| `inhibition_fix/fix_pkis_conversion.py` | Clips and re-converts PKIS values, patches labels, regenerates SMOTE/UNDER; reads `inhibition_fix/pkis_conversion_corrections.csv` | One-off, already applied; moved here from `main/` |
| `plots/dataset_agreement.py` (repo) | Pairwise Jaccard, kappa, MCC, Spearman, Fleiss' kappa + bootstrap CI | In main, `dfce1c3`; output in `plots/dataset_agreement_output.txt` |
| `binding_agreement/agree.py` | First version of the binding agreement analysis and its output | Exploratory |
| `binding_agreement/inhibition_chembl_match.py` | Matches the 386 shared inhibition compounds to ChEMBL/PKIS assays | Exploratory |
| `binding_agreement/nek9_inhibition_vs_pkis.py` | Compares NEK9 inhibition values with PKIS 0.1/1 uM values | Exploratory; led to the bug |
| `inhibition_fix/nek2_chembl_source_match.py`, `nek2_reconstruct_values.py` | Verifies NEK2 inhibition values against a full ChEMBL export | Exploratory |
| `inhibition_fix/binding_kd_check.py` | Finds binding actives masked by averaging censored Kd; writes `binding_masked_actives_NEK*.csv` (gitignored, regenerate) | Exploratory |
| `inhibition_fix/series_butina_check.py` | Butina / single-linkage / MCS check of the 29-compound series | Exploratory |

## Not yet meeting the paper conventions (open)

- The agreement numbers in section 3.2 come from a script, not from a labeled notebook, and are not linked to an SI
  table. Proposed: one notebook under `plots/paper_plots/` covering all six datasets (every pairwise Jaccard,
  number of datasets each active is active in, the series statistic by substructure), producing one SI table.
- Methods do not yet mention the averaging of censored Kd values in the binding data (Amanda chose to add a note).

## Running

Scripts read `<repo>/datasets/` (gitignored) and write to `outputs/` in this folder. Some also need ChEMBL data in
`inputs/` (gitignored). The original exports were saved in a cloud session and are not in the repo; rebuild them with
`fetch_chembl_inputs.py` (needs `chembl_webresource_client`, `requests`, `pandas`):

```bash
python fetch_chembl_inputs.py
```

It writes to `inputs/`:

| File | Read by |
|---|---|
| `NEK2_inhibition_chembl.json`, `NEK9_inhibition_chembl.json` | `inhibition_chembl_match.py`; `nek9_inhibition_vs_pkis.py` (NEK9) |
| `NEK2_Kd_chembl.json`, `NEK3_Kd_chembl.json`, `NEK5_Kd_chembl.json`, `NEK9_Kd_chembl.json` | `binding_kd_check.py` |
| `nek2_chembl_export.csv` | `nek2_chembl_source_match.py` (`nek2_reconstruct_values.py` then uses its outputs) |
| `pull_log.json` | none; records the ChEMBL release, target IDs, filters and row counts |

Caveats:

- The original filters were not recorded. `standard_type` = `Inhibition` for the inhibition pulls and `Kd` for the
  binding pulls is a reconstruction; the NEK2 export takes all activity types.
- The web client serves the current ChEMBL release. The datasets were built on ChEMBL33, and the original MCP pulls
  were ChEMBL34 with a 1,000-row cap, so small count differences are expected.
- Results of rerunning the scripts against the rebuilt files are below.

## Verification (rerun 2026-11-25)

All seven scripts in this folder ran to completion on the current `datasets/1_deduplicated/` (after the PKIS fix) and
inputs fetched from ChEMBL_37. `fetch_chembl_inputs.py` pulls by target ID and `standard_type`, not by assay ID; the
inhibition scripts then keep the `GSK_PKIS` assays (CHEMBL1962088/89 for NEK2, CHEMBL1962094/95 for NEK9; 366
compounds each in this pull).

Several inhibition numbers above were computed before the fix. To check those, the inhibition scripts were also run on
a temporary copy of the datasets with the `old_pct_inhibition` / `old_active` values from
`inhibition_fix/pkis_conversion_corrections.csv` restored ("pre-fix" below).

| Claim as first written (2026-11-18) | Rerun | Result |
|---|---|---|
| 1,233 compounds in all four binding sets | 1,233 | matches |
| Binding pairwise Jaccard 0.06-0.27, mean 0.16 | 0.062-0.272, mean 0.159 | matches |
| Fleiss' kappa 0.23 (CI 0.16-0.29); Cohen's 0.07-0.39 | 0.233 (0.164-0.293); 0.073-0.385 | matches |
| 199 active on any NEK: 142 / 34 / 18 / 5 | 199: 142 / 34 / 18 / 5 | matches |
| Kappa on the any-active subset is -0.12 | -0.124 | matches |
| 386 shared inhibition compounds; 357 in GSK_PKIS; 29 not | 386; 357; 29 | matches |
| 28 of 42 shared actives active in both (Jaccard 0.67) | 28 of 42; pre-fix 28 of 45 | matches |
| 25 of the 28 are from the series | 25 of 28 | matches |
| Jaccard on PKIS compounds alone about 0.18 | 3 of 14 = 0.21; pre-fix 3 of 17 = 0.18 | 0.18 was the pre-fix value; text above corrected |
| `mean(p_1uM, conv(p_0.1uM))` reproduces 360 of 364 | pre-fix 360 of 364; with clipping, post-fix 361 of 364 | matches |
| 76 corrected values; kdb_3207 10,530%, kdb_3153 203%, kdb_3264 159% | same, from the corrections CSV; 3 label changes | matches |
| NEK2: 1,374 of 1,426 values reproduced | pre-fix 1,374 of 1,426; post-fix 1,339 | matches pre-fix (the script does not clip); text above now leads with 1,339 |
| 598 NEK2 compounds not traceable to ChEMBL | 2,024 - 1,426 = 598 | matches |
| kdb_3264 is the only flipped label; kdb_2211 and kdb_1048 are oddities | label differences pre-fix: 2211, 1048; post-fix: also 3264 | consistent |
| About 8-9 binding actives masked by censored Kd | 9 compounds (10 rows: NEK2 4, NEK3 4, NEK5 0, NEK9 2) | matches; 1 NEK2 row has no censored Kd record |
| Butina 0.6: series splits 25 + 4; 21 of 28 in the top cluster, with kdb_968 and kdb_1048 | same | matches |
| Butina 0.65 and 0.7: 14 of 28 | 14 of 28 | matches |
| Butina 0.75: 97 compounds, 77 outside the series | 97, 77 | matches |
| 0.4 splits the series into 4 clusters; single linkage at 0.6 gives 1,132 | 4; 1,132 | matches |
| 21-atom substructure matches exactly the 29, and 25 of 28 both-active | 21 atoms; 29; 25 | matches |
| ... "among the 2,417 pooled compounds" | 2,031 unique compounds (2,417 is NEK2 + NEK9 rows) | 2,417 was the row count; text above corrected |

Not verified:

- That the 29 series compounds are absent from ChEMBL altogether, or that they form a patent series. They do not match
  the GSK_PKIS assays, none matches a NEK2 record in this pull (stereochemistry ignored), and they take only 5
  distinct values in NEK9.
- The model re-runs and the censored-value alternatives in item 7 (no script here computes them). The split counts,
  NEK9 holdout metrics and near-duplicate counts in item 5 were recomputed from `paper_results/` on main on
  2026-11-30, not by a script in this folder.
- That the rebuilt inputs equal the original exports. The agreement with the pre-fix numbers (360 of 364, 1,374 of
  1,426) shows the ChEMBL release and the reconstructed filters did not change those two results.
