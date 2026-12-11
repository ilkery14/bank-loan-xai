"""Shared settings and helpers for the Bank Personal Loan analysis.

Every script imports this module so that all steps use the same data
preparation, train-test split and cross-validation folds.
"""
import os
import warnings
from pathlib import Path

# SVC(probability=True) is deprecated in scikit-learn 1.9 but still gives the
# same Platt-scaled probabilities as in the original analysis; hide the notice
# here and in the joblib worker processes.
warnings.filterwarnings("ignore", category=FutureWarning)
os.environ.setdefault("PYTHONWARNINGS", "ignore::FutureWarning")

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "Bank_Personal_Loan_Modelling.csv"
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.30
CV_FOLDS = 5
N_TRIALS = 15
TARGET = "Personal_Loan"
DROP_COLS = ["ID", "ZIP_Code", "Experience"]
MODEL_ORDER = ["XGBoost", "Random Forest", "Decision Tree", "SVM", "Logistic Regression"]


def load_raw() -> pd.DataFrame:
    """Read the CSV and normalise column names (spaces -> underscores)."""
    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip().str.replace(" ", "_")
    return df


def load_model_frame() -> pd.DataFrame:
    """Data used for modelling: ID, ZIP_Code and Experience removed."""
    return load_raw().drop(columns=DROP_COLS)


def get_split():
    """Stratified 70/30 split with random_state=42 (Section 3.4)."""
    df = load_model_frame()
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )


def get_cv() -> StratifiedKFold:
    """Stratified 5-fold CV with shuffling (Section 3.7)."""
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)


def evaluate(model, X_test, y_test) -> dict:
    """Test-set metrics in the column order of Tables 6-8."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    return {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, y_prob),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def order_models(df: pd.DataFrame) -> pd.DataFrame:
    """Sort rows in the order used by the manuscript tables."""
    return (
        df.set_index("Model").loc[[m for m in MODEL_ORDER if m in set(df["Model"])]]
        .reset_index()
    )


def fmt(x):
    return np.round(x, 6) if isinstance(x, float) else x
