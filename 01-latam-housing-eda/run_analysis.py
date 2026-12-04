"""Run EDA, location-vs-area variance decomposition, and save figures.

Usage:
    python run_analysis.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.clean import load_and_clean, variance_decomposition

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)


def main() -> None:
    csvs = list(DATA.glob("*.csv"))
    if not csvs:
        raise FileNotFoundError("No CSV files in data/. Run `python data/download_data.py --from-dir ...` first.")

    df, audit = load_and_clean(csvs, prefix_filter="mexico")
    decomp = variance_decomposition(df)

    top_states = (
        df.groupby("state")["price_per_m2"]
        .agg(["count", "median"])
        .query("count >= 15")
        .sort_values("median", ascending=False)
        .head(12)
    )

    metrics = {
        "audit": audit,
        "variance_decomposition_log_price": decomp,
        "top_states_median_usd_per_m2": {k: round(float(v), 2) for k, v in top_states["median"].items()},
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Figure 1: Top states by median price per m2
    fig, ax = plt.subplots(figsize=(8, 4.5))
    top_states["median"].plot(kind="barh", ax=ax, color="#2b5c8f")
    ax.invert_yaxis()
    ax.set_xlabel("Median Price per m² (USD)")
    ax.set_title("Location Premium: Median Price per m² (States with n >= 15)")
    fig.tight_layout()
    fig.savefig(OUT / "price_per_m2_by_state.png", dpi=150)

    # Figure 2: Variance explained (Area vs State vs Combined)
    fig, ax = plt.subplots(figsize=(6.2, 4))
    labels = ["log(Area) only", "State only", "Area + State + Type"]
    vals = [decomp["r2_area_only"], decomp["r2_state_only"], decomp["r2_area_state_type"]]
    ax.bar(labels, vals, color=["#6c8ebf", "#d79b00", "#2e7d5b"])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("R² on log(Price USD)")
    ax.set_title("Drivers of Housing Price Variance: Size vs Location")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center")
    fig.tight_layout()
    fig.savefig(OUT / "variance_decomposition.png", dpi=150)

    print("Audit:", audit)
    print("Variance decomposition:", decomp)


if __name__ == "__main__":
    main()
