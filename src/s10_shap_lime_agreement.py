"""Step 10: quantitative SHAP-LIME agreement and LIME stability (reviewer comment R1-7).

* SHAP (TreeExplainer, exact) and LIME are computed for every test observation
  (n = 1,500) of the explained XGBoost model (tables/explained_model.json).
* Per observation the ten features are ranked by |attribution| and compared:
  Spearman rank correlation, agreement of the top-ranked feature, overlap of
  the top-3 features and sign agreement of the top-3 SHAP features.
* Global agreement: ranking by mean |SHAP| vs. mean |LIME weight|.
* LIME stability: for 100 randomly chosen test observations LIME is repeated
  with five different random seeds; SHAP is deterministic and is recomputed
  once to confirm identical values.

Outputs: tables/shap_lime_agreement_per_observation.csv,
tables/shap_lime_agreement_summary.csv, tables/shap_lime_global_ranking.csv,
tables/lime_stability.csv, tables/xai_configuration.json
"""
import itertools
import json

import lime
import lime.lime_tabular
import numpy as np
import pandas as pd
import shap
from scipy.stats import kendalltau, spearmanr

from common import RANDOM_STATE, TABLES, get_split
from models import make_model

NUM_SAMPLES = 5000  # LIME default, stated explicitly


def lime_vector(explainer, x, predict, n_feat):
    e = explainer.explain_instance(x, predict, num_features=n_feat, num_samples=NUM_SAMPLES)
    w = np.zeros(n_feat)
    for j, v in e.as_map()[1]:
        w[j] = v
    return w


def ranks_agree(a, b, k=3):
    ra, rb = np.argsort(-np.abs(a)), np.argsort(-np.abs(b))
    return {
        "spearman": spearmanr(np.abs(a), np.abs(b)).statistic,
        "top1_match": int(ra[0] == rb[0]),
        "top3_overlap": len(set(ra[:k]) & set(rb[:k])) / k,
    }


def main():
    X_train, X_test, y_train, y_test = get_split()
    with open(TABLES / "explained_model.json") as f:
        info = json.load(f)
    xgb = make_model("XGBoost", **info["params"]).fit(X_train, y_train).named_steps["model"]
    Xt = X_test.reset_index(drop=True)
    yt = y_test.reset_index(drop=True).to_numpy()
    feats = list(Xt.columns)
    n_feat = len(feats)
    pred = xgb.predict(Xt)

    explainer = shap.TreeExplainer(xgb)
    sv = explainer.shap_values(Xt)
    sv2 = shap.TreeExplainer(xgb).shap_values(Xt)
    shap_deterministic = bool(np.array_equal(sv, sv2))

    lexp = lime.lime_tabular.LimeTabularExplainer(
        training_data=np.array(X_train), feature_names=feats, class_names=["No Loan", "Loan"],
        mode="classification", discretize_continuous=True, random_state=RANDOM_STATE)

    rows, lw = [], np.zeros_like(sv)
    for i in range(len(Xt)):
        lw[i] = lime_vector(lexp, Xt.iloc[i].values, xgb.predict_proba, n_feat)
        r = ranks_agree(sv[i], lw[i])
        top3 = np.argsort(-np.abs(sv[i]))[:3]
        r["sign_agree_top3_shap"] = float(np.mean(np.sign(sv[i][top3]) == np.sign(lw[i][top3])))
        r["shap_top1"], r["lime_top1"] = feats[np.argmax(np.abs(sv[i]))], feats[np.argmax(np.abs(lw[i]))]
        r["group"] = {(1, 1): "TP", (0, 0): "TN", (0, 1): "FP", (1, 0): "FN"}[(int(yt[i]), int(pred[i]))]
        rows.append({"test_index": i, **r})
        if i % 250 == 0:
            print("LIME", i)
    per = pd.DataFrame(rows)
    per.to_csv(TABLES / "shap_lime_agreement_per_observation.csv", index=False, float_format="%.6f")

    def summ(d, label):
        return {"Group": label, "n": len(d),
                "Spearman mean": d.spearman.mean(), "Spearman median": d.spearman.median(),
                "Spearman Q1": d.spearman.quantile(0.25), "Spearman Q3": d.spearman.quantile(0.75),
                "Top-1 agreement": d.top1_match.mean(), "Top-3 overlap": d.top3_overlap.mean(),
                "Sign agreement (top-3 SHAP)": d.sign_agree_top3_shap.mean()}
    summary = pd.DataFrame([summ(per, "All")] + [summ(per[per.group == g], g) for g in ("TP", "TN", "FP", "FN")])
    summary.to_csv(TABLES / "shap_lime_agreement_summary.csv", index=False, float_format="%.4f")
    print(summary.round(3).to_string(index=False))
    print("Top-1 pairs:\n", per.groupby(["shap_top1", "lime_top1"]).size().sort_values(ascending=False).head(8))

    g = pd.DataFrame({"Feature": feats, "Mean |SHAP|": np.abs(sv).mean(0), "Mean |LIME|": np.abs(lw).mean(0)})
    g["SHAP rank"] = g["Mean |SHAP|"].rank(ascending=False).astype(int)
    g["LIME rank"] = g["Mean |LIME|"].rank(ascending=False).astype(int)
    g = g.sort_values("SHAP rank")
    g.to_csv(TABLES / "shap_lime_global_ranking.csv", index=False, float_format="%.6f")
    rho_g = spearmanr(g["Mean |SHAP|"], g["Mean |LIME|"]).statistic
    tau_g = kendalltau(g["Mean |SHAP|"], g["Mean |LIME|"]).statistic
    print(g.round(4).to_string(index=False), f"\nGlobal Spearman {rho_g:.4f}, Kendall {tau_g:.4f}")

    # LIME stability over five seeds
    rng = np.random.default_rng(RANDOM_STATE)
    sample = np.sort(rng.choice(len(Xt), size=100, replace=False))
    seeds = [0, 1, 2, 3, 4]
    reps = {s: lime.lime_tabular.LimeTabularExplainer(
        training_data=np.array(X_train), feature_names=feats, class_names=["No Loan", "Loan"],
        mode="classification", discretize_continuous=True, random_state=s) for s in seeds}
    stab = []
    for i in sample:
        W = {s: lime_vector(reps[s], Xt.iloc[i].values, xgb.predict_proba, n_feat) for s in seeds}
        for s1, s2 in itertools.combinations(seeds, 2):
            stab.append({"test_index": int(i), "seed_a": s1, "seed_b": s2, **ranks_agree(W[s1], W[s2])})
    stab = pd.DataFrame(stab)
    stab.to_csv(TABLES / "lime_stability.csv", index=False, float_format="%.6f")
    st = stab[["spearman", "top1_match", "top3_overlap"]].mean()
    print("LIME stability (100 obs x 10 seed pairs):\n", st.round(4))

    cfg = {
        "shap": {"version": shap.__version__, "explainer": "TreeExplainer",
                 "feature_perturbation": explainer.feature_perturbation,
                 "model_output": str(explainer.model.model_output),
                 "background_data": "none (tree_path_dependent: training-data cover stored in the trees)",
                 "expected_value_log_odds": float(np.ravel(explainer.expected_value)[0]),
                 "explained_set": "all 1,500 test observations", "deterministic": shap_deterministic},
        "lime": {"version": "0.2.0.1", "explainer": "LimeTabularExplainer", "mode": "classification",
                 "training_data": "training set (3,500 x 10, unscaled)", "discretize_continuous": True,
                 "discretizer": "quartile", "kernel_width": float(np.sqrt(n_feat) * 0.75),
                 "kernel": "exponential", "num_samples": NUM_SAMPLES, "num_features": n_feat,
                 "surrogate": "Ridge(alpha=1)", "explained_class": "Loan (1)", "output": "probability",
                 "random_state": RANDOM_STATE},
        "agreement": {"global_spearman": rho_g, "global_kendall": tau_g,
                      "lime_stability_spearman_mean": st["spearman"], "lime_stability_top1": st["top1_match"],
                      "lime_stability_top3": st["top3_overlap"]},
    }
    with open(TABLES / "xai_configuration.json", "w") as f:
        json.dump(cfg, f, indent=2, default=str)
    print(json.dumps(cfg, indent=2, default=str))


if __name__ == "__main__":
    main()
