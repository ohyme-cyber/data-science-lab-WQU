"""Evaluate Buenos Aires apartment price models under KFold and GroupKFold (unseen neighborhoods).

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
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import GroupKFold, KFold, cross_validate

from src.data import load_clean_ba
from src.models import CAT_COLS, NUM_COLS, get_candidate_models

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)


def evaluate_cv(models, X, y, cv, groups=None):
    summary = {}
    scoring = {"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error", "r2": "r2"}
    for name, pipe in models.items():
        res = cross_validate(pipe, X, y, cv=cv, groups=groups, scoring=scoring, n_jobs=1)
        summary[name] = {
            "mae_mean": round(float(-res["test_mae"].mean()), 1),
            "mae_std": round(float(res["test_mae"].std()), 1),
            "rmse_mean": round(float(-res["test_rmse"].mean()), 1),
            "r2_mean": round(float(res["test_r2"].mean()), 3),
        }
    return summary


def main() -> None:
    df, audit = load_clean_ba(DATA)
    X = df[NUM_COLS + CAT_COLS]
    y = df["price_usd"].to_numpy()
    groups = df["neighborhood"].to_numpy()

    models = get_candidate_models()
    kfold_res = evaluate_cv(models, X, y, KFold(n_splits=5, shuffle=True, random_state=0))
    group_res = evaluate_cv(models, X, y, GroupKFold(n_splits=5), groups=groups)

    # Fit Ridge on full clean set solely to inspect top learned neighborhood premiums
    ridge = get_candidate_models()["Ridge (alpha=10)"].fit(X, y)
    feat_names = ridge.named_steps["prep"].get_feature_names_out()
    coefs = ridge.named_steps["reg"].coef_
    nb_coefs = pd.Series(coefs, index=feat_names)
    nb_only = nb_coefs[nb_coefs.index.str.startswith("cat__")].copy()
    nb_only.index = nb_only.index.str.replace(r"^cat__(?:0_|neighborhood_)", "", regex=True)
    top_pos = nb_only.sort_values(ascending=False).head(8)
    top_neg = nb_only.sort_values(ascending=True).head(8)

    metrics = {
        "audit": audit,
        "kfold_5": kfold_res,
        "group_kfold_5_unseen_neighborhoods": group_res,
        "top_premium_neighborhoods_usd": {k: round(float(v), 0) for k, v in top_pos.items()},
        "top_discount_neighborhoods_usd": {k: round(float(v), 0) for k, v in top_neg.items()},
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Figure 1: KFold vs GroupKFold MAE
    names = list(models.keys())
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    y_pos = np.arange(len(names))
    h = 0.35
    ax.barh(y_pos - h / 2, [kfold_res[n]["mae_mean"] for n in names], h, label="5-fold KFold (seen neighborhoods)")
    ax.barh(y_pos + h / 2, [group_res[n]["mae_mean"] for n in names], h, label="5-fold GroupKFold (unseen neighborhoods)")
    ax.set_yticks(y_pos, names)
    ax.invert_yaxis()
    ax.set_xlabel("Mean Absolute Error (USD)")
    ax.set_title("Generalization Gap: Random Split vs Spatial Holdout")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "model_comparison.png", dpi=150)

    # Figure 2: Top neighborhood weights
    top_both = pd.concat([top_pos, top_neg]).sort_values()
    fig, ax = plt.subplots(figsize=(8.5, 5))
    colors = ["#c0392b" if v < 0 else "#2e7d5b" for v in top_both.values]
    top_both.plot(kind="barh", ax=ax, color=colors)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Ridge Coefficient Contribution (USD, controlling for area & coordinates)")
    ax.set_title("Top Neighborhood Price Premiums & Discounts")
    fig.tight_layout()
    fig.savefig(OUT / "top_neighborhood_weights.png", dpi=150)

    print("5-fold KFold:", kfold_res)
    print("GroupKFold (unseen neighborhoods):", group_res)


if __name__ == "__main__":
    main()
