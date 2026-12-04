"""Time-series resampling, strict causal lag engineering, and MongoDB pipeline reference."""
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd


def load_hourly_pm25(parquet_path: Path, max_pm25: float = 500.0) -> pd.Series:
    """Load raw sensor readings, filter glitches, and resample to an hourly series."""
    df = pd.read_parquet(parquet_path)
    if "value_type" in df.columns:
        df = df[df["value_type"] == "P2"].copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=False)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df[df["value"].between(0.0, max_pm25)].dropna(subset=["timestamp", "value"])

    hourly = (
        df.set_index("timestamp")["value"]
        .resample("1h")
        .mean()
        .ffill(limit=6)
        .dropna()
    )
    hourly.name = "pm25"
    return hourly


def build_causal_lags(series: pd.Series, n_lags: int = 24, horizon: int = 1) -> Tuple[pd.DataFrame, pd.Series]:
    """Create strictly causal lag matrix X(t-1..t-n_lags) predicting y(t+horizon-1).

    At index t, target is series[t + horizon - 1] and features use only indices <= t - 1.
    """
    data = {f"lag_{k}": series.shift(k) for k in range(1, n_lags + 1)}
    X = pd.DataFrame(data, index=series.index)
    y = series.shift(-(horizon - 1))
    valid = X.notna().all(axis=1) & y.notna()
    return X.loc[valid], y.loc[valid]


def reference_mongo_aggregation() -> list:
    """Equivalent MongoDB aggregation pipeline for hourly PM2.5 extraction."""
    return [
        {"$match": {"value_type": "P2", "value": {"$gte": 0, "$lte": 500}}},
        {"$project": {"hour": {"$dateTrunc": {"date": "$timestamp", "unit": "hour"}}, "value": 1}},
        {"$group": {"_id": "$hour", "mean_pm25": {"$avg": "$value"}}},
        {"$sort": {"_id": 1}},
    ]
