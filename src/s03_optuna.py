"""Step 3: Optuna optimisation (Tables 7, 8 and 10).

Three parts:
(a) "paper_params": refit every model with the best parameters reported in
    Table 10 and evaluate it. This reproduces Table 7 exactly when the
    library versions behave the same, because it does not depend on the
    (unseeded) search that produced the parameters.
(b) "notebook" / "manuscript": a fresh 15-trial Optuna search per model with
    a seeded TPE sampler (seed 42), on the notebook's and on the manuscript's
    search spaces. The original notebook did not seed the sampler, so its
    search cannot be replayed; these runs show what a reproducible search
    gives.
"""
import json
import time

import optuna
import pandas as pd
from sklearn.model_selection import cross_val_score

from common import MODEL_ORDER, N_TRIALS, RANDOM_STATE, TABLES, evaluate, get_cv, get_split, order_models
from models import PAPER_OPTUNA_BEST, make_model, optuna_params

optuna.logging.set_verbosity(optuna.logging.WARNING)


def cv_acc(model, X, y):
    return cross_val_score(model, X, y, cv=get_cv(), scoring="accuracy", n_jobs=-1).mean()


def paper_params():
    X_train, X_test, y_train, y_test = get_split()
    rows = []
    for name in MODEL_ORDER:
        p = PAPER_OPTUNA_BEST[name]
        cv = cv_acc(make_model(name, **p), X_train, y_train)
        m = make_model(name, **p).fit(X_train, y_train)
        rows.append({"Model": name, "CV Accuracy": cv, **evaluate(m, X_test, y_test)})
        print(f"[optuna:paper_params] {name}: CV={cv:.6f} Acc={rows[-1]['Accuracy']:.6f}")
    df = order_models(pd.DataFrame(rows))
    df.to_csv(TABLES / "table7_optuna_paper_params.csv", index=False, float_format="%.6f")
    return df


def search(space: str):
    X_train, X_test, y_train, y_test = get_split()
    rows, best, trials = [], {}, []
    for name in MODEL_ORDER[::-1]:
        def objective(trial):
            return cv_acc(make_model(name, **optuna_params(name, trial, space)), X_train, y_train)

        t0 = time.perf_counter()
        study = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
        study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)
        secs = time.perf_counter() - t0
        p = dict(study.best_params)
        if name == "Logistic Regression":
            p["solver"] = "liblinear"
        m = make_model(name, **p).fit(X_train, y_train)
        rows.append({"Model": name, "CV Accuracy": study.best_value, **evaluate(m, X_test, y_test),
                     "seconds": round(secs, 1)})
        best[name] = p
        for t in study.trials:
            trials.append({"Model": name, "trial": t.number, "cv_accuracy": t.value, **t.params})
        print(f"[optuna:{space}] {name}: CV={study.best_value:.6f} Acc={rows[-1]['Accuracy']:.6f} best={p}")
    df = order_models(pd.DataFrame(rows))
    df.to_csv(TABLES / f"table7_optuna_seeded_{space}.csv", index=False, float_format="%.6f")
    pd.DataFrame(trials).to_csv(TABLES / f"optuna_trials_seeded_{space}.csv", index=False)
    with open(TABLES / f"table10_optuna_best_params_seeded_{space}.json", "w") as f:
        json.dump(best, f, indent=2)
    return df


if __name__ == "__main__":
    print(paper_params().to_string(index=False))
    for space in ("notebook", "manuscript"):
        print(search(space).to_string(index=False))
