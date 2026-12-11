"""Step 2: GridSearchCV for the five models (Tables 6, 8 and 9).

Runs two grids: the one in the original notebook ("notebook") and the one
written in Table 9 of the manuscript ("manuscript").
"""
import json
import time

import pandas as pd
from sklearn.model_selection import GridSearchCV

from common import MODEL_ORDER, TABLES, evaluate, get_cv, get_split, order_models
from models import GRIDS, make_model


def run(space: str):
    X_train, X_test, y_train, y_test = get_split()
    rows, best = [], {}
    for name in MODEL_ORDER[::-1]:  # LR, SVM, DT, RF, XGB (notebook order)
        grid = {f"model__{k}": v for k, v in GRIDS[space][name].items()}
        t0 = time.perf_counter()
        gs = GridSearchCV(make_model(name), grid, scoring="accuracy", cv=get_cv(), n_jobs=-1)
        gs.fit(X_train, y_train)
        secs = time.perf_counter() - t0
        res = {"Model": name, "CV Accuracy": gs.best_score_, **evaluate(gs.best_estimator_, X_test, y_test),
               "n_configs": len(gs.cv_results_["params"]), "seconds": round(secs, 1)}
        rows.append(res)
        best[name] = {k.replace("model__", ""): v for k, v in gs.best_params_.items()}
        print(f"[grid:{space}] {name}: CV={gs.best_score_:.6f} Acc={res['Accuracy']:.6f} best={best[name]}")
    df = order_models(pd.DataFrame(rows))
    df.to_csv(TABLES / f"table6_gridsearch_{space}.csv", index=False, float_format="%.6f")
    with open(TABLES / f"table9_gridsearch_best_params_{space}.json", "w") as f:
        json.dump(best, f, indent=2, default=str)
    return df


if __name__ == "__main__":
    for space in ("notebook", "manuscript"):
        print(run(space).to_string(index=False))
