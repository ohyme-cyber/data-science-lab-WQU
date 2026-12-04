"""Run Nepal earthquake damage classification experiments, leakage audit, and depth tuning.

Usage:
    python run_experiment.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.audit import (
    POST_EQ_LEAKY_COLS,
    PRE_EQ_CAT_COLS,
    PRE_EQ_NUM_COLS,
    TARGET_COL,
    assert_no_post_eq_columns,
)
from src.db_extract import extract_and_benchmark

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)


def make_linear_prep(num_cols, cat_cols):
    return ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])


def make_tree_prep(num_cols, cat_cols):
    return ColumnTransformer([
        ("num", "passthrough", num_cols),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_cols),
    ])


def main() -> None:
    df, db_bench = extract_and_benchmark(DATA)
    assert_no_post_eq_columns(PRE_EQ_NUM_COLS + PRE_EQ_CAT_COLS)

    # Create 3-tier severity target from Grade 1..5 for clear operational risk triage:
    # Low (Grade 1-2), Moderate (Grade 3), Severe (Grade 4-5)
    tier_map = {
        "Grade 1": "Low (G1-G2)",
        "Grade 2": "Low (G1-G2)",
        "Grade 3": "Moderate (G3)",
        "Grade 4": "Severe (G4-G5)",
        "Grade 5": "Severe (G4-G5)",
    }
    df["severity"] = df[TARGET_COL].map(tier_map)
    df = df.dropna(subset=["severity"]).copy()
    for c in PRE_EQ_CAT_COLS + ["condition_post_eq"]:
        df[c] = df[c].astype(str)

    # Stratified 60k modeling subset for fast reproducible CPU benchmarking (full rows reported in SQL audit)
    if len(df) > 60_000:
        df_m, _ = train_test_split(df, train_size=60_000, stratify=df["severity"], random_state=0)
    else:
        df_m = df

    X_pre = df_m[PRE_EQ_NUM_COLS + PRE_EQ_CAT_COLS]
    y = df_m["severity"].to_numpy()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

    candidates = {
        "Majority baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": Pipeline([
            ("prep", make_linear_prep(PRE_EQ_NUM_COLS, PRE_EQ_CAT_COLS)),
            ("clf", LogisticRegression(max_iter=400, class_weight="balanced")),
        ]),
        "Decision Tree (depth=8)": Pipeline([
            ("prep", make_tree_prep(PRE_EQ_NUM_COLS, PRE_EQ_CAT_COLS)),
            ("clf", DecisionTreeClassifier(max_depth=8, random_state=0)),
        ]),
        "HistGradientBoosting": Pipeline([
            ("prep", make_tree_prep(PRE_EQ_NUM_COLS, PRE_EQ_CAT_COLS)),
            ("clf", HistGradientBoostingClassifier(max_depth=8, max_iter=100, random_state=0)),
        ]),
    }

    cv_scores = {}
    oof_hgb = np.empty(len(y), dtype=object)
    for name, pipe in candidates.items():
        accs, f1s = [], []
        for tr, te in skf.split(X_pre, y):
            pipe.fit(X_pre.iloc[tr], y[tr])
            pred = pipe.predict(X_pre.iloc[te])
            accs.append(accuracy_score(y[te], pred))
            f1s.append(f1_score(y[te], pred, average="macro"))
            if name == "HistGradientBoosting":
                oof_hgb[te] = pred
        cv_scores[name] = {
            "accuracy_mean": round(float(np.mean(accs)), 4),
            "macro_f1_mean": round(float(np.mean(f1s)), 4),
        }

    # Leakage Audit: single stratified split comparing Pre-EQ vs Leaky Post-EQ features
    X_tr, X_te, y_tr, y_te = train_test_split(df_m, y, test_size=0.2, stratify=y, random_state=0)
    leaky_num = PRE_EQ_NUM_COLS + ["count_floors_post_eq", "height_ft_post_eq"]
    leaky_cat = PRE_EQ_CAT_COLS + ["condition_post_eq"]
    leaky_pipe = Pipeline([
        ("prep", make_tree_prep(leaky_num, leaky_cat)),
        ("clf", HistGradientBoostingClassifier(max_depth=8, max_iter=80, random_state=0)),
    ]).fit(X_tr[leaky_num + leaky_cat], y_tr)
    leaky_acc = float(accuracy_score(y_te, leaky_pipe.predict(X_te[leaky_num + leaky_cat])))

    # Decision tree depth sweep (bias-variance curve)
    depths = [2, 4, 6, 8, 10, 14, 20]
    tr_accs, va_accs = [], []
    prep_tree = make_tree_prep(PRE_EQ_NUM_COLS, PRE_EQ_CAT_COLS)
    Xtr_t = prep_tree.fit_transform(X_tr[PRE_EQ_NUM_COLS + PRE_EQ_CAT_COLS])
    Xte_t = prep_tree.transform(X_te[PRE_EQ_NUM_COLS + PRE_EQ_CAT_COLS])
    for d in depths:
        dt = DecisionTreeClassifier(max_depth=d, random_state=0).fit(Xtr_t, y_tr)
        tr_accs.append(float(accuracy_score(y_tr, dt.predict(Xtr_t))))
        va_accs.append(float(accuracy_score(y_te, dt.predict(Xte_t))))

    # Permutation importance for pre-earthquake HGB model
    hgb_holdout = Pipeline([
        ("prep", make_tree_prep(PRE_EQ_NUM_COLS, PRE_EQ_CAT_COLS)),
        ("clf", HistGradientBoostingClassifier(max_depth=8, max_iter=100, random_state=0)),
    ]).fit(X_tr[PRE_EQ_NUM_COLS + PRE_EQ_CAT_COLS], y_tr)
    perm = permutation_importance(
        hgb_holdout, X_te[PRE_EQ_NUM_COLS + PRE_EQ_CAT_COLS], y_te, n_repeats=3, random_state=0, n_jobs=1
    )
    imp = pd.Series(perm.importances_mean, index=PRE_EQ_NUM_COLS + PRE_EQ_CAT_COLS).sort_values(ascending=False).head(10)

    metrics = {
        "sql_benchmark": db_bench,
        "modeling_sample_rows": int(len(df_m)),
        "class_distribution": pd.Series(y).value_counts().to_dict(),
        "cv_5fold_pre_eq": cv_scores,
        "leakage_audit": {
            "pre_eq_only_accuracy": cv_scores["HistGradientBoosting"]["accuracy_mean"],
            "with_post_eq_leakage_accuracy": round(leaky_acc, 4),
            "inflated_gap_pts": round((leaky_acc - cv_scores["HistGradientBoosting"]["accuracy_mean"]) * 100, 1),
        },
        "top_permutation_features": {k: round(float(v), 4) for k, v in imp.items()},
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Figure 1: Decision tree depth bias-variance tradeoff
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(depths, tr_accs, marker="o", label="Train accuracy")
    ax.plot(depths, va_accs, marker="s", label="Validation accuracy")
    ax.set_xlabel("Decision Tree max_depth")
    ax.set_ylabel("Accuracy")
    ax.set_title("Bias-Variance Tradeoff: Decision Tree Depth Sweep")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "depth_bias_variance.png", dpi=150)

    # Figure 2: Permutation importance + Confusion Matrix
    labels = ["Low (G1-G2)", "Moderate (G3)", "Severe (G4-G5)"]
    cm = confusion_matrix(y, oof_hgb, labels=labels, normalize="true")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    imp.sort_values().plot(kind="barh", ax=axes[0], color="#2b5c8f")
    axes[0].set_xlabel("Permutation Importance (Accuracy Drop)")
    axes[0].set_title("Top Pre-Earthquake Structural Predictors")

    im = axes[1].imshow(cm, cmap="Blues", vmin=0, vmax=1)
    axes[1].set_xticks(range(3), labels, rotation=20)
    axes[1].set_yticks(range(3), labels)
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")
    axes[1].set_title("OOF Normalized Confusion Matrix (HGB)")
    for i in range(3):
        for j in range(3):
            axes[1].text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", color="white" if cm[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=axes[1], fraction=0.046)
    fig.tight_layout()
    fig.savefig(OUT / "leakage_audit_and_importance.png", dpi=150)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
