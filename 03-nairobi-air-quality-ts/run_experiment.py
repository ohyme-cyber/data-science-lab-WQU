"""Run walk-forward time-series experiments on Nairobi PM2.5 data.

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
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

from src.models import score_forecast, walk_forward_ridge_lags, walk_forward_stat_model
from src.ts_data import build_causal_lags, load_hourly_pm25

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)


def main() -> None:
    pq = DATA / "nairobi_pm25.parquet"
    if not pq.exists():
        raise FileNotFoundError("Missing nairobi_pm25.parquet. Run `python data/download_data.py` first.")

    hourly = load_hourly_pm25(pq)
    test_size = min(480, len(hourly) // 5)  # last ~20 days

    results = {"series_hours": int(len(hourly)), "test_hours": int(test_size), "horizons": {}}
    plot_series = {}

    for h in (1, 6, 24):
        # 1. Persistence baseline: forecast y(t+h-1) using last observed y(t-1)
        y_true_base = hourly.iloc[-test_size:]
        y_pred_base = hourly.shift(h).iloc[-test_size:]
        valid = y_pred_base.notna()
        h_res = {"Persistence": score_forecast(y_true_base[valid], y_pred_base[valid])}

        # 2. Causal Lag Ridge
        X_lag, y_lag = build_causal_lags(hourly, n_lags=24, horizon=h)
        yt_r, yp_r = walk_forward_ridge_lags(X_lag, y_lag, test_size=test_size, step=24)
        h_res["Ridge(24 lags)"] = score_forecast(yt_r, yp_r)

        # 3. AutoReg(24)
        yt_ar, yp_ar = walk_forward_stat_model(hourly, "ar", test_size=test_size, step=48, horizon=h)
        h_res["AR(24)"] = score_forecast(yt_ar, yp_ar)

        # 4. ARMA(2,1)
        yt_arma, yp_arma = walk_forward_stat_model(hourly, "arma", test_size=test_size, step=48, horizon=h)
        h_res["ARMA(2,1)"] = score_forecast(yt_arma, yp_arma)

        results["horizons"][f"{h}h"] = h_res
        if h == 1:
            plot_series = {"actual": yt_ar, "ar": yp_ar, "persistence": y_pred_base.reindex(yt_ar.index)}

    (OUT / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Figure 1: Walk-forward 1h forecast slice (last 168 hours = 7 days)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    sl = slice(-168, None)
    plot_series["actual"].iloc[sl].plot(ax=ax, label="Actual PM2.5", lw=1.6, color="black")
    plot_series["ar"].iloc[sl].plot(ax=ax, label="Walk-forward AR(24)", lw=1.4, color="#2b5c8f")
    plot_series["persistence"].iloc[sl].plot(ax=ax, label="Persistence", lw=1.0, ls="--", color="#999999")
    ax.set_ylabel("PM2.5 (µg/m³)")
    ax.set_title("1-Hour-Ahead Walk-Forward Forecast (7-Day Holdout Window)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "walk_forward_forecast.png", dpi=150)

    # Figure 2: ACF & PACF diagnostics on training portion only
    train_only = hourly.iloc[:-test_size]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4))
    plot_acf(train_only, lags=48, ax=axes[0], title="ACF (Training Set, 48h lags)")
    plot_pacf(train_only, lags=48, ax=axes[1], method="ywm", title="PACF (Training Set, 48h lags)")
    fig.tight_layout()
    fig.savefig(OUT / "acf_pacf.png", dpi=150)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
