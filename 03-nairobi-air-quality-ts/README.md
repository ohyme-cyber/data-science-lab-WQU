**English** | [简体中文](README.zh-CN.md)

# Nairobi PM2.5 Time-Series Forecasting (Walk-Forward Validation)

Multi-horizon hourly PM2.5 forecasting on **10,000 sensor hours** from Nairobi using **strictly causal lag pipelines** and **480-hour (20-day) walk-forward validation**. Capturing the 24-hour diurnal cycle with **Ridge(24 lags) / AR(24)** reduces forecast MAE by **30.7% at 1h** (`9.94 → 6.89 µg/m³`) and **40.4% at 6h** (`11.52 → 6.87 µg/m³`) over a persistence baseline.

| Horizon | Persistence MAE (RMSE) | Ridge(24 lags) MAE (RMSE) | AR(24) MAE (RMSE) | ARMA(2,1) MAE (RMSE) |
|---|---|---|---|---|
| **1h ahead** | 9.938 (12.439) | **6.892** (**8.840**) | 6.893 (**8.840**) | 7.480 (9.429) |
| **6h ahead** | 11.516 (14.393) | **6.866** (**8.819**) | 6.897 (8.869) | 7.700 (9.749) |
| **24h ahead** | 9.056 (11.472) | 6.983 (8.862) | **6.969** (**8.829**) | 7.645 (9.618) |

![Walk-Forward 1h Forecast](results/walk_forward_forecast.png)

**Skills:** Python · statsmodels (AutoReg, ARIMA) · scikit-learn · Time-Series Resampling · ACF/PACF Diagnostics · Walk-Forward Validation · Causality Testing

---

## Key findings

1. **Diurnal periodicity explains why 24 lags beat low-order ARMA(2,1).** Notice that Persistence MAE is worse at 6h (`11.516`) than at 24h (`9.056`), because 24 hours earlier aligns with the same time of day. `AR(24)` and `Ridge(24 lags)` explicitly model this 24-hour cycle, outperforming `ARMA(2,1)` across every horizon.
2. **Walk-forward stability across 20 holdout days.** Even at 24h ahead, `AR(24)` holds MAE at `6.969 µg/m³` (`RMSE = 8.829`), cutting persistence error by `23.0%`.
3. **Training-only ACF/PACF diagnostics.** Autocorrelation plots are computed strictly on the training split (`9,520` hours) before evaluating the `480`-hour test window.

![Training ACF and PACF](results/acf_pacf.png)

## Approach

- **Strict Causality (`src/ts_data.py`, `tests/test_time_series.py`)**: `build_causal_lags` shifts all predictors backward (`t-1..t-24`), and unit tests mutate future targets (`t >= 40`) to assert zero change in earlier lag rows.
- **MongoDB Aggregation Reference (`reference_mongo_aggregation`)**: Includes a MongoDB `$dateTrunc` + `$group` hourly aggregation pipeline alongside Parquet ingestion for local reproducibility.

## Reproduce

```bash
pip install -r ../requirements.txt
python data/download_data.py     # fetches public Sensors.AFRICA Nairobi readings (or --from-parquet)
python run_experiment.py
python tests/test_time_series.py
```

## Data and acknowledgements

- **Data**: Public Nairobi air quality sensor readings (Sensors.AFRICA / openAFRICA). Raw Parquet files are gitignored.
- *Independent portfolio implementation inspired by topics studied in data science coursework. Contains no proprietary course materials or assignment files.*
