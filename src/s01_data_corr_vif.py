"""Step 1: dataset description, Pearson correlations (Fig. 2) and VIF (Table 5)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant

from common import FIGURES, TABLES, TARGET, get_split, load_model_frame, load_raw


def main():
    raw = load_raw()
    model_df = load_model_frame()

    # ---- Dataset checks (Section 3.1, Tables 1-2) ---------------------------
    info = {
        "n_rows": len(raw),
        "n_columns": raw.shape[1],
        "missing_values": int(raw.isna().sum().sum()),
        "duplicate_rows": int(raw.duplicated().sum()),
        "duplicate_rows_without_ID": int(raw.drop(columns=["ID"]).duplicated().sum()),
        "class_0": int((raw[TARGET] == 0).sum()),
        "class_1": int((raw[TARGET] == 1).sum()),
        "negative_Experience": int((raw["Experience"] < 0).sum()),
    }
    X_train, X_test, y_train, y_test = get_split()
    info.update(
        train_size=len(X_train), test_size=len(X_test),
        train_class_1=int(y_train.sum()), test_class_1=int(y_test.sum()),
    )
    pd.Series(info).to_csv(TABLES / "dataset_checks.csv", header=["value"])

    desc = raw.describe().T[["min", "max", "mean", "std"]]
    desc["share_of_1s"] = [
        raw[c].mean() if set(raw[c].unique()) <= {0, 1} else np.nan for c in desc.index
    ]
    desc.round(4).to_csv(TABLES / "table2_variable_statistics.csv")
    raw["Education"].value_counts(normalize=True).sort_index().round(4).to_csv(
        TABLES / "table2_education_shares.csv"
    )

    # ---- Pearson correlation (Section 4.2, Fig. 2) -------------------------
    corr = model_df.corr(method="pearson")
    corr.round(6).to_csv(TABLES / "correlation_matrix.csv")
    corr[TARGET].drop(TARGET).sort_values(ascending=False).round(6).to_csv(
        TABLES / "correlation_with_target.csv", header=["r"]
    )

    fig, ax = plt.subplots(figsize=(12, 9))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    fig.colorbar(im, ax=ax, label="Pearson correlation")
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90)
    ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title("Pearson correlation matrix", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig2_correlation_heatmap.png", dpi=300)
    plt.close(fig)

    # ---- VIF (Section 4.3, Table 5) ----------------------------------------
    # The original notebook computed VIF on the raw feature matrix WITHOUT an
    # intercept column (statsmodels < 0.15 did not standardise). That is what
    # Table 5 reports. statsmodels >= 0.15 standardises by default, so the
    # paper's numbers need standardize=False. The usual VIF (auxiliary
    # regressions with an intercept) is saved alongside for reference.
    X = model_df.drop(columns=[TARGET])

    def vif(mat, i):
        try:
            return variance_inflation_factor(mat, i, standardize=False)
        except TypeError:  # statsmodels < 0.15 has no 'standardize' argument
            return variance_inflation_factor(mat, i)

    vif_raw = pd.DataFrame({
        "Variable": X.columns,
        "VIF": [vif(X.values.astype(float), i) for i in range(X.shape[1])],
    }).sort_values("VIF", ascending=False)
    vif_raw.round(6).to_csv(TABLES / "table5_vif_as_in_paper_no_constant.csv", index=False)

    Xc = add_constant(X).values.astype(float)
    vif_c = pd.DataFrame({
        "Variable": X.columns,
        "VIF": [vif(Xc, i + 1) for i in range(X.shape[1])],
    }).sort_values("VIF", ascending=False)
    vif_c.round(6).to_csv(TABLES / "vif_with_constant_reference.csv", index=False)

    print("Dataset checks:", info)
    print("\nCorrelation with target:\n", corr[TARGET].drop(TARGET).sort_values(ascending=False).round(4))
    print("\nVIF (as in paper, no constant):\n", vif_raw.round(4).to_string(index=False))
    print("\nVIF (with constant, reference):\n", vif_c.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
