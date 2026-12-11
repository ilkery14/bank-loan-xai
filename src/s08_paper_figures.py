"""Step 8: assemble the multi-panel figures used in the manuscript
(Fig. 3: SHAP summary + bar; Fig. 9: three SHAP waterfalls; Fig. 10: three
LIME explanations) from the outputs of s04_shap_lime.py."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from common import FIGURES, TABLES

CASES = [("a_true_positive", "(a) True positive"),
         ("b_false_positive", "(b) False positive"),
         ("c_true_negative", "(c) True negative")]
RED, BLUE, GREEN = "#ff0051", "#008bfb", "#367c2b"
LIME_RED = "#e83324"


def fig3():
    a = Image.open(FIGURES / "fig3a_shap_summary.png").convert("RGB")
    b = Image.open(FIGURES / "fig3b_shap_bar.png").convert("RGB")
    w = max(a.width, b.width)
    pad = 120
    out = Image.new("RGB", (w, a.height + b.height + 2 * pad), "white")
    out.paste(a, (0, pad))
    out.paste(b, (0, a.height + 2 * pad))
    d = ImageDraw.Draw(out)
    try:
        font = ImageFont.truetype("arialbd.ttf", 80)
    except OSError:
        font = ImageFont.load_default()
    d.text((20, 10), "(a)", fill="black", font=font)
    d.text((20, a.height + pad + 10), "(b)", fill="black", font=font)
    out.save(FIGURES / "paper_fig3_shap_summary_bar.png", dpi=(300, 300))


def fig9():
    shap_v = pd.read_csv(TABLES / "local_shap_values.csv")
    cases = pd.read_csv(TABLES / "local_cases.csv").set_index("case")
    base = float(pd.read_csv(TABLES / "shap_base_value.csv")["base_value"].iloc[0])
    fig, axes = plt.subplots(3, 1, figsize=(6.4, 11.5))
    for ax, (case, title) in zip(axes, CASES):
        g = shap_v[shap_v.case == case].copy()
        g["abs"] = g.shap_log_odds.abs()
        g = g.sort_values("abs", ascending=True)  # bottom -> top
        cum = base
        for i, (_, r) in enumerate(g.iterrows()):
            v = r.shap_log_odds
            col = RED if v >= 0 else BLUE
            ax.barh(i, v, left=cum, color=col, height=0.62)
            end = cum + v
            ax.text(max(cum, end) + 0.05 if v >= 0 else min(cum, end) - 0.05, i,
                    f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", color=col, fontsize=9)
            cum = end
        fx = cum
        val = lambda f: cases.loc[case, f]
        labels = []
        for f in g.feature:
            x = val(f)
            labels.append(f"{f} = {x:g}")
        ax.set_yticks(range(len(g)), labels)
        ax.axvline(base, ls=":", color="gray")
        ax.axvline(fx, ls=":", color="gray")
        ax.set_title(f"{title}:  f(x) = {fx:.3f},  E[f(X)] = {base:.3f}", loc="left", fontsize=11)
        ax.set_xlabel("Model output (log-odds)")
        ax.spines[["top", "right"]].set_visible(False)
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo - 0.15 * (hi - lo), hi + 0.10 * (hi - lo))
    fig.tight_layout()
    fig.savefig(FIGURES / "paper_fig9_shap_waterfalls.png", dpi=300)
    plt.close(fig)


def fig10():
    lime = pd.read_csv(TABLES / "local_lime_weights.csv")
    fig, axes = plt.subplots(3, 1, figsize=(6.4, 14.8))
    for ax, (case, title) in zip(axes, CASES):
        g = lime[lime.case == case].iloc[::-1]
        ax.barh(range(len(g)), g.weight, color=[GREEN if w > 0 else LIME_RED for w in g.weight])
        ax.set_yticks(range(len(g)), g.rule)
        ax.text(-0.75, 1.04, title.split()[0], transform=ax.transAxes,
                fontsize=14, fontweight="bold", ha="left")
    fig.tight_layout(h_pad=3)
    fig.savefig(FIGURES / "paper_fig10_lime.png", dpi=300)
    plt.close(fig)
    # the same panels as separate images (placed one by one in the article)
    for case, title in CASES:
        g = lime[lime.case == case].iloc[::-1]
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        ax.barh(range(len(g)), g.weight, color=[GREEN if w > 0 else LIME_RED for w in g.weight])
        ax.set_yticks(range(len(g)), g.rule)
        ax.text(-0.75, 1.04, title.split()[0], transform=ax.transAxes,
                fontsize=14, fontweight="bold", ha="left")
        fig.tight_layout()
        fig.savefig(FIGURES / f"paper_fig10{title[1]}_lime.png", dpi=300)
        plt.close(fig)


def fig1():
    """Workflow diagram (Fig. 1)."""
    import json
    from matplotlib.patches import FancyBboxPatch

    src = json.load(open(TABLES / "explained_model.json"))["source"]
    boxes = [
        ("Data acquisition", ["Bank Personal Loan Modelling (Kaggle)", "5,000 customers × 14 variables"], False),
        ("Data preprocessing", ["Check missing values and duplicates", "Remove ID, ZIP_Code, Experience → 10 features"], False),
        ("Exploratory analysis", ["Pearson correlation and VIF"], False),
        ("Data splitting", ["Stratified 70% training / 30% test (random_state = 42)",
                            "Test set held out until the final evaluation"], False),
        ("Model pipelines", ["LR, SVM: StandardScaler (fitted on training folds) + model",
                             "DT, RF, XGBoost: no scaling"], False),
        ("Hyperparameter optimization", ["GridSearchCV and Optuna (15 trials, TPE seed 42)",
                                         "Stratified 5-fold CV on the training set, accuracy"], False),
        ("Model selection and test-set evaluation", ["Selection by CV accuracy; refit on the full training set",
                                                     "Accuracy, balanced acc., F1, ROC-AUC, PR-AUC"], False),
        ("Explainable AI", [f"SHAP (TreeExplainer) and LIME for {src}-XGBoost",
                            "Agreement and stability on all 1,500 test cases"], True),
        ("Interpretation", ["Decision support for credit marketing"], False),
    ]
    h, gap = 1.0, 0.32
    total = len(boxes) * h + (len(boxes) - 1) * gap
    fig, ax = plt.subplots(figsize=(5.1, 9.9))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, total)
    ax.axis("off")
    edge = "#1f4e79"
    for k, (title, lines, accent) in enumerate(boxes):
        y = total - (k + 1) * h - k * gap
        ax.add_patch(FancyBboxPatch((0.1, y), 9.8, h, boxstyle="round,pad=0,rounding_size=0.1",
                                    fc="#fde2d4" if accent else "#dce8f5", ec=edge, lw=1.6))
        ax.text(5, y + h - 0.2, title, ha="center", va="center", fontsize=10.5, fontweight="bold")
        if len(lines) == 1:
            ax.text(5, y + 0.38, lines[0], ha="center", va="center", fontsize=8.5)
        else:
            ax.text(5, y + 0.53, lines[0], ha="center", va="center", fontsize=8.5)
            ax.text(5, y + 0.25, lines[1], ha="center", va="center", fontsize=8.5)
        if k < len(boxes) - 1:
            ax.annotate("", xy=(5, y - gap + 0.04), xytext=(5, y - 0.04),
                        arrowprops=dict(arrowstyle="-|>", color=edge, lw=1.6))
    fig.savefig(FIGURES / "paper_fig1_workflow.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig1()
    fig3()
    fig9()
    fig10()
    print("paper figures written")
