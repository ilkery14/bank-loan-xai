"""Model definitions and search spaces.

Two versions of each search space are kept:
* "notebook": the spaces in the original Colab notebooks that produced the
  numbers reported in the manuscript;
* "manuscript": the spaces as written in Tables 9 and 10 of the manuscript.
They differ (see README / comparison report), so both are run.
"""
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from common import RANDOM_STATE


def make_model(name: str, **params):
    """Return an unfitted model. LR and SVM are standardised in a pipeline;
    tree-based models are not scaled (Section 3.5)."""
    if name == "Logistic Regression":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=5000, random_state=RANDOM_STATE, **params)),
        ])
    if name == "SVM":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(probability=True, random_state=RANDOM_STATE, **params)),
        ])
    if name == "Decision Tree":
        return Pipeline([("model", DecisionTreeClassifier(random_state=RANDOM_STATE, **params))])
    if name == "Random Forest":
        # n_jobs=1: with several threads the tree probabilities are summed in a
        # varying order, which can change ROC-AUC in the 6th decimal.
        return Pipeline([("model", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1, **params))])
    if name == "XGBoost":
        # One thread by default: with row/column subsampling, xgboost 3.x draws
        # its random samples per thread, so a fixed thread count is needed for
        # identical results on every machine.
        params.setdefault("n_jobs", 1)
        return Pipeline([("model", XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss", **params))])
    raise ValueError(name)


# ---------------------------------------------------------------------------
# GridSearchCV spaces
# ---------------------------------------------------------------------------
GRID_NOTEBOOK = {
    "Logistic Regression": {"C": [0.01, 0.1, 1, 10], "class_weight": [None, "balanced"], "solver": ["liblinear"]},
    "SVM": {"C": [0.1, 1, 10], "kernel": ["linear", "rbf"], "class_weight": [None, "balanced"]},
    "Decision Tree": {"max_depth": [None, 3, 5, 10], "min_samples_split": [2, 5, 10], "class_weight": [None, "balanced"]},
    "Random Forest": {"n_estimators": [100, 200, 300], "max_depth": [None, 5, 10, 15],
                      "min_samples_split": [2, 5], "class_weight": [None, "balanced"]},
    "XGBoost": {"n_estimators": [100, 200], "max_depth": [3, 5], "learning_rate": [0.01, 0.1],
                "subsample": [0.8, 1.0], "colsample_bytree": [0.8, 1.0]},
}

GRID_MANUSCRIPT = {  # Table 9
    "Logistic Regression": {"C": [0.01, 0.1, 1, 10], "solver": ["liblinear"]},
    "SVM": {"C": [0.1, 1, 10], "kernel": ["linear", "rbf"]},
    "Decision Tree": {"max_depth": [3, 5, 10, None], "min_samples_split": [2, 5, 10]},
    "Random Forest": {"n_estimators": [100, 200], "max_depth": [5, 10, None], "min_samples_split": [2, 5]},
    "XGBoost": {"n_estimators": [100, 200], "max_depth": [3, 5, 7], "learning_rate": [0.01, 0.1],
                "subsample": [0.8, 1.0], "colsample_bytree": [0.8, 1.0]},
}

GRIDS = {"notebook": GRID_NOTEBOOK, "manuscript": GRID_MANUSCRIPT}


# ---------------------------------------------------------------------------
# Optuna spaces
# ---------------------------------------------------------------------------
def optuna_params(name: str, trial, space: str) -> dict:
    nb = space == "notebook"
    if name == "Logistic Regression":
        return {"C": trial.suggest_float("C", 0.001, 10, log=True), "solver": "liblinear"}
    if name == "SVM":
        return {"C": trial.suggest_float("C", 0.01, 10, log=True),
                "kernel": trial.suggest_categorical("kernel", ["linear", "rbf"])}
    if name == "Decision Tree":
        return {"max_depth": trial.suggest_int("max_depth", 2 if nb else 3, 20),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 15 if nb else 10)}
    if name == "Random Forest":
        return {"n_estimators": trial.suggest_int("n_estimators", 100 if nb else 50, 500 if nb else 300),
                "max_depth": trial.suggest_int("max_depth", 3, 20),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 10)}
    if name == "XGBoost":
        lo = 0.7 if nb else 0.5
        return {"n_estimators": trial.suggest_int("n_estimators", 100 if nb else 50, 400 if nb else 300),
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3),
                "subsample": trial.suggest_float("subsample", lo, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", lo, 1.0)}
    raise ValueError(name)


# Best parameters reported in Table 10 (full precision from the notebook log).
PAPER_OPTUNA_BEST = {
    "Logistic Regression": {"C": 2.720760715741553, "solver": "liblinear"},
    "SVM": {"C": 6.489352808412707, "kernel": "rbf"},
    "Decision Tree": {"max_depth": 7, "min_samples_split": 5},
    "Random Forest": {"n_estimators": 132, "max_depth": 16, "min_samples_split": 2},
    "XGBoost": {"n_estimators": 104, "max_depth": 4, "learning_rate": 0.22128164010216214,
                "subsample": 0.7072418222144461, "colsample_bytree": 0.9258047496408693},
}
