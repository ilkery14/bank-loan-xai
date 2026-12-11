"""Step 9: class-imbalance view of the results (reviewer comment R1-3).

1. Recomputes the test-set metrics of the tuned models (GridSearchCV and seeded
   Optuna, manuscript search spaces) with two imbalance-aware metrics added:
   balanced accuracy and PR-AUC (average precision). Output:
   tables/table6_combined_grid_optuna.csv (Table 6 of the revised manuscript).
2. Sensitivity of the tuning objective: GridSearchCV is repeated with
   balanced accuracy and with average precision (PR-AUC) as the scoring
   function instead of accuracy. Output: tables/tuning_objective_sensitivity.csv.
"""
import json
import time

import pandas as pd
from sklearn.metrics import average_precision_score, balanced_accuracy_score
from sklearn.model_selection import GridSearchCV

from common import MODEL_ORDER, TABLES, evaluate, get_cv, get_split
from models import GRIDS, make_model


def metrics(model, X_test, y_test) -> dict:
    res = evaluate(model, X_test, y_test)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    res["Balanced Accuracy"] = balanced_accuracy_score(y_test, y_pred)
    res["PR-AUC"] = average_precision_score(y_test, y_prob)
    return res


COLS = ["Model", "Method", "CV Accuracy", "Accuracy", "Balanced Accuracy", "Precision", "Recall", "F1",
        "ROC-AUC", "PR-AUC", "TN", "FP", "FN", "TP"]


def combined_table(X_train, X_test, y_train, y_test):
    with open(TABLES / "table9_gridsearch_best_params_manuscript.json") as f:
        grid = json.load(f)
    with open(TABLES / "table10_optuna_best_params_seeded_manuscript.json") as f:
        opt = json.load(f)
    cv = {"GridSearchCV": pd.read_csv(TABLES / "table6_gridsearch_manuscript.csv").set_index("Model")["CV Accuracy"],
          "Optuna": pd.read_csv(TABLES / "table7_optuna_seeded_manuscript.csv").set_index("Model")["CV Accuracy"]}
    rows = []
    for name in MODEL_ORDER:
        for method, params in (("GridSearchCV", grid), ("Optuna", opt)):
            m = make_model(name, **params[name]).fit(X_train, y_train)
            rows.append({"Model": name, "Method": method, "CV Accuracy": cv[method][name],
                         **metrics(m, X_test, y_test)})
    df = pd.DataFrame(rows)[COLS]
    df.to_csv(TABLES / "table6_combined_grid_optuna.csv", index=False, float_format="%.6f")
    print(df.round(4).to_string(index=False))


def objective_sensitivity(X_train, X_test, y_train, y_test):
    rows = []
    for scoring in ("accuracy", "balanced_accuracy", "average_precision"):
        for name in MODEL_ORDER:
            grid = {f"model__{k}": v for k, v in GRIDS["manuscript"][name].items()}
            t0 = time.perf_counter()
            gs = GridSearchCV(make_model(name), grid, scoring=scoring, cv=get_cv(), n_jobs=-1)
            gs.fit(X_train, y_train)
            best = {k.replace("model__", ""): v for k, v in gs.best_params_.items()}
            res = {"Objective": scoring, "Model": name, "CV score": gs.best_score_,
                   **metrics(gs.best_estimator_, X_test, y_test), "best_params": json.dumps(best, default=str),
                   "seconds": round(time.perf_counter() - t0, 1)}
            rows.append(res)
            print(f"[{scoring}] {name}: CV={gs.best_score_:.4f} BalAcc={res['Balanced Accuracy']:.4f} "
                  f"PR-AUC={res['PR-AUC']:.4f} F1={res['F1']:.4f} {best}")
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "tuning_objective_sensitivity.csv", index=False, float_format="%.6f")


def main():
    X_train, X_test, y_train, y_test = get_split()
    combined_table(X_train, X_test, y_train, y_test)
    objective_sensitivity(X_train, X_test, y_train, y_test)


if __name__ == "__main__":
    main()
