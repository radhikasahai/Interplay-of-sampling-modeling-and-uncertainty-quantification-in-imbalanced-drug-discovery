# External set change: 498 to 387 compounds (paper number updates)

**Question.** What changed in the paper's numbers and figures when the external NanoBRET set was restricted to compounds not in any training dataset and measured on all four of NEK2, NEK3, NEK5 and NEK9?

**Findings.**
- External set went from 498 to 387 compounds (actives NEK2 31, NEK3 27, NEK5 89, NEK9 32). Models and holdout numbers are unchanged.
- `doc_number_changes.md` lists each affected sentence in the manuscript with the old and new value. Old values were first recomputed from the pre-change results and reproduced, apart from the ranges noted there. Most shifts are small (for example the Fig 3 external value 0.56 to 0.53).
- `changed_figures.txt` lists the PNGs that differ between the old and new paper_results.

**Contents.** `doc_number_changes.md`, `paper_tables_old.md`, `paper_tables_new.md`, `sheet_values_new.txt` (tab-separated values for the Google Sheet), `changed_figures.txt`.

**Caveats.** Numbers are tied to the paper_results from the commits named in each file; rerun the table notebooks if results are regenerated.

**Open.** NEK2 and NEK9 inhibition values will change again after the corrected-split retrain.
