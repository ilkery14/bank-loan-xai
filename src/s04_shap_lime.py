"""Step 4: confusion matrices, SHAP (Figs. 3-9) and LIME (Fig. 10) for the
Optuna-optimised XGBoost model.

The model uses the best parameters of the seeded Optuna search on the search
space of Table 10 (written by s03_optuna.py). Run with --paper-params to use
the parameters reported in the first submission instead.
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import lime.lime_tabular
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from common import FIGURES, MODEL_ORDER, RANDOM_STATE, TABLES, get_split
from models import PAPER_OPTUNA_BEST, make_model


def save(fig_name):
    plt.gcf().savefig(FIGURES / fig_name, dpi=300, bbox_inches="tight")
    plt.close("all")


def best_params() -> dict:
    """Parameters of the model explained with SHAP/LIME.

    Default: the XGBoost configuration (GridSearchCV or seeded Optuna, on the
    manuscript's search spaces) with the higher cross-validation accuracy,
    so that the test set plays no part in the choice.
    --paper-params: the Optuna parameters reported in the first submission.
    """
    if "--paper-params" in sys.argv:
        return PAPER_OPTUNA_BEST
    with open(TABLES / "table10_optuna_best_params_seeded_manuscript.json") as f:
        opt = json.load(f)
    with open(TABLES / "table9_gridsearch_best_params_manuscript.json") as f:
        grid = json.load(f)
    cv_opt = pd.read_csv(TABLES / "table7_optuna_seeded_manuscript.csv").set_index("Model").loc["XGBoost", "CV Accuracy"]
    cv_grid = pd.read_csv(TABLES / "table6_gridsearch_manuscript.csv").set_index("Model").loc["XGBoost", "CV Accuracy"]
    chosen, src = (grid, "GridSearchCV") if cv_grid > cv_opt else (opt, "Optuna")
    with open(TABLES / "explained_model.json", "w") as f:
        json.dump({"source": src, "cv_accuracy_grid": cv_grid, "cv_accuracy_optuna": cv_opt,
                   "params": chosen["XGBoost"]}, f, indent=2)
    print(f"Explained model: XGBoost from {src} (CV grid {cv_grid:.6f}, optuna {cv_opt:.6f})")
    return chosen


def main():
    X_train, X_test, y_train, y_test = get_split()
    params = best_params()

    # ---- Confusion matrices of the Optuna models -------------------------
    fig, axes = plt.subplots(1, 5, figsize=(26, 5))
    for ax, name in zip(axes, MODEL_ORDER):
        m = make_model(name, **params[name]).fit(X_train, y_train)
        cm = confusion_matrix(y_test, m.predict(X_test))
        ConfusionMatrixDisplay(cm, display_labels=["No Loan", "Loan"]).plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(name, fontweight="bold")
    fig.tight_layout()
    save("confusion_matrices.png")

    # ---- Best model --------------------------------------------------------
    xgb = make_model("XGBoost", **params["XGBoost"]).fit(X_train, y_train).named_steps["model"]
    Xt = X_test.reset_index(drop=True)
    yt = y_test.reset_index(drop=True)
    y_pred = pd.Series(xgb.predict(Xt))
    y_prob = xgb.predict_proba(Xt)[:, 1]

    explainer = shap.TreeExplainer(xgb)
    sv = explainer.shap_values(Xt)
    base = float(np.ravel(explainer.expected_value)[0])
    pd.DataFrame({"base_value": [base]}).to_csv(TABLES / "shap_base_value.csv", index=False)

    imp = pd.DataFrame({"Feature": Xt.columns, "Mean_Abs_SHAP": np.abs(sv).mean(axis=0)}) \
        .sort_values("Mean_Abs_SHAP", ascending=False)
    imp.round(6).to_csv(TABLES / "shap_mean_abs_importance.csv", index=False)
    print("Mean |SHAP|:\n", imp.round(4).to_string(index=False))

    # Fig. 3 (a) beeswarm, (b) bar
    shap.summary_plot(sv, Xt, show=False)
    save("fig3a_shap_summary.png")
    shap.summary_plot(sv, Xt, plot_type="bar", show=False)
    save("fig3b_shap_bar.png")

    # Figs. 4-8 dependence plots (interaction feature chosen automatically)
    for fig_no, feat in zip(range(4, 9), ["Income", "CCAvg", "Education", "Family", "Age"]):
        shap.dependence_plot(feat, sv, Xt, show=False)
        save(f"fig{fig_no}_shap_dependence_{feat}.png")

    # ---- Local cases: first TP, first FP and first TN in the test set --------
    tp_idx = yt[(yt == 1) & (y_pred == 1)].index[0]
    wrong_idx = yt[(yt == 0) & (y_pred == 1)].index[0]
    tn_idx = yt[(yt == 0) & (y_pred == 0)].index[0]
    cases = {"a_true_positive": tp_idx, "b_false_positive": wrong_idx, "c_true_negative": tn_idx}

    lime_exp = lime.lime_tabular.LimeTabularExplainer(
        training_data=np.array(X_train), feature_names=X_train.columns.tolist(),
        class_names=["No Loan", "Loan"], mode="classification",
        discretize_continuous=True, random_state=RANDOM_STATE,
    )

    case_rows, lime_rows, shap_rows = [], [], []
    for label, idx in cases.items():
        case_rows.append({"case": label, "test_index": int(idx), "original_row_ID": int(X_test.index[idx]) + 1,
                          "actual": int(yt[idx]), "predicted": int(y_pred[idx]),
                          "loan_probability": float(y_prob[idx]), **Xt.iloc[idx].to_dict()})
        # Fig. 9 SHAP waterfall (log-odds)
        shap.plots.waterfall(shap.Explanation(values=sv[idx], base_values=base,
                                              data=Xt.iloc[idx].values, feature_names=list(Xt.columns)),
                             max_display=10, show=False)
        save(f"fig9{label[0]}_shap_waterfall_{label[2:]}.png")
        for f, v in zip(Xt.columns, sv[idx]):
            shap_rows.append({"case": label, "feature": f, "shap_log_odds": float(v)})
        # Fig. 10 LIME
        e = lime_exp.explain_instance(Xt.iloc[idx].values, xgb.predict_proba, num_features=10)
        for rule, w in e.as_list():
            lime_rows.append({"case": label, "rule": rule, "weight": w})
        e.as_pyplot_figure()
        plt.title(f"LIME - {label[2:].replace('_', ' ')} (test index {idx})")
        save(f"fig10{label[0]}_lime_{label[2:]}.png")

    pd.DataFrame(case_rows).to_csv(TABLES / "local_cases.csv", index=False)
    pd.DataFrame(shap_rows).to_csv(TABLES / "local_shap_values.csv", index=False, float_format="%.6f")
    pd.DataFrame(lime_rows).to_csv(TABLES / "local_lime_weights.csv", index=False, float_format="%.4f")
    print(pd.DataFrame(case_rows).to_string(index=False))
    print(pd.DataFrame(lime_rows).to_string(index=False))


if __name__ == "__main__":
    main()
