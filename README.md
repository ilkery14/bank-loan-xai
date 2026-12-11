# Bank personal loan acceptance: machine learning and XAI

Code for the article *Analysis of Bank Customers' Credit Acceptance Behavior Using
Machine Learning and Explainable Artificial Intelligence*.

It produces the tables and figures of the experimental part: dataset checks,
Pearson correlations (Fig. 2), VIF (Table 5), model results with GridSearchCV and
Optuna (Table 6), the tuning-objective sensitivity analysis (Table 7), the
hyperparameter searches (Tables 8 and 9), SHAP (Figs. 3–9), LIME (Fig. 10), and the
SHAP–LIME agreement analysis (Table 10).

## Data

Download the public *Bank Personal Loan Modelling* dataset (Kaggle, Kranti Walke)
from <https://www.kaggle.com/datasets/krantiswalke/bank-personal-loan-modelling>
and save it as `data/Bank_Personal_Loan_Modelling.csv`.

## Running

```bash
pip install -r requirements.txt
python run_all.py
```

All results are written to `outputs/`. Each step can also be run on its own from
`src/` (`python s02_gridsearch.py`, …).

| Script | What it does | Main outputs |
|---|---|---|
| `s05_environment.py` | OS, CPU, RAM, GPU, Python and library versions (Table 4) | `tables/environment.json` |
| `s01_data_corr_vif.py` | dataset checks, descriptive statistics, correlations, VIF (Tables 2 and 5; Fig. 2) | `table2_*`, `correlation_*`, `vif_with_constant_reference.csv`, `fig2_*` |
| `s02_gridsearch.py` | GridSearchCV, stratified 5-fold CV, accuracy (Table 8) | `table6_gridsearch_*.csv`, `table9_*.json` |
| `s03_optuna.py` | Optuna, 15 trials per model, TPE sampler with seed 42 (Table 9) | `table7_*.csv`, `table10_*.json`, `optuna_trials_*.csv` |
| `s04_shap_lime.py` | confusion matrices, SHAP and LIME for the selected XGBoost model (Figs. 3–10) | `fig3`–`fig10`, `shap_*`, `local_*`, `explained_model.json` |
| `s09_imbalance_metrics.py` | all metrics incl. balanced accuracy and PR-AUC (Table 6); GridSearchCV repeated with balanced accuracy and PR-AUC as objective (Table 7) | `table6_combined_grid_optuna.csv`, `tuning_objective_sensitivity.csv` |
| `s10_shap_lime_agreement.py` | SHAP and LIME for all 1,500 test observations: rank agreement, top-1/top-3 agreement, sign agreement, global ranking, LIME seed stability, XAI configuration (Table 10) | `shap_lime_agreement_*.csv`, `shap_lime_global_ranking.csv`, `lime_stability.csv`, `xai_configuration.json` |
| `s08_paper_figures.py` | figures in the layout of the article (Figs. 1, 3, 9, 10) | `paper_fig*.png` |

The results reported in the article use the search spaces named `manuscript` in
`src/models.py` (the ranges in Tables 8 and 9). The scripts also run a second
search space (`notebook`) as an additional check.

## Design

* ID, ZIP_Code and Experience are removed; 10 predictors remain.
* Stratified 70/30 train–test split, `random_state = 42`. The test set is used only
  for the final evaluation.
* `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` within the training
  set for all tuning and model selection.
* Logistic Regression and SVM use `StandardScaler` as the first step of a pipeline,
  so the scaler is fitted on training folds only; tree models are not scaled.
* Accuracy is the tuning metric; the default 0.5 threshold is used; no resampling.
* The final model is selected by cross-validation accuracy.

## Reproducibility

With `subsample < 1` or `colsample_bytree < 1`, xgboost samples rows and columns
per thread, so `random_state = 42` alone does not fix the model: the number of
CPU threads also matters. All models are therefore run with `n_jobs = 1`
(Random Forest too: with several threads the order in which tree probabilities
are summed changes ROC-AUC in the sixth decimal). With this setting two
consecutive full runs give identical tables. Library versions are listed in
`requirements.txt` and recorded in `outputs/tables/environment.json`.

## License

Code: MIT. Data: see the Kaggle page.
