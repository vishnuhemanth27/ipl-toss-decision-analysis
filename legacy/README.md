# Legacy: original coursework version (superseded)

Kept for reference (only the data path was changed). The main project (repository root) replaces it.

- `code/`: logistic regression vs SVM predicting the **toss decision** (bat/field) from venue and toss winner.
  The scripts read `data/raw/kaggle_matches_2008_2017.csv` (run them from `legacy/code/`) and ask for keyboard input.
  The entry point is `ComparsionSVMandLR.py` (the old ReadMe named a file that does not exist).
- `outputs/`, `outputs_intermediate_logistic/`, `graphs_intermediate_logistic/`: figures produced by those scripts.

Why it was replaced (see `src/ipl_toss/audit.py` and notebook 03, section 3.4):
1. It predicted what captains *chose*, not what *wins*.
2. The random 80/20 split mixed seasons. On 2016–17 it scored 55.5% vs 81.5% for always predicting "field".
