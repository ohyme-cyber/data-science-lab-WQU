"""Multi-source real estate cleaning and exploratory variance decomposition."""
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def parse_usd(series: pd.Series) -> pd.Series:
    """Convert formatted currency strings (e.g. '$67,965.56') to float64."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    cleaned = series.astype(str).str.replace(r"[$,\s]", "", regex=True)
    return pd.to_numeric(cleaned, errors="coerce")


def _normalize_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "place_with_parent_names" in out.columns and "state" not in out.columns:
        parts = out["place_with_parent_names"].astype(str).str.split("|", expand=True)
        out["state"] = parts[2].replace("", np.nan) if parts.shape[1] > 2 else np.nan
    if "lat-lon" in out.columns and "lat" not in out.columns:
        coords = out["lat-lon"].astype(str).str.split(",", expand=True)
        if coords.shape[1] >= 2:
            out["lat"] = pd.to_numeric(coords[0], errors="coerce")
            out["lon"] = pd.to_numeric(coords[1], errors="coerce")
    if "price_brl" in out.columns and "price_usd" not in out.columns:
        out["price_usd"] = parse_usd(out["price_brl"]) / 5.0  # approximate BRL->USD normalization if needed
    elif "price_usd" in out.columns:
        out["price_usd"] = parse_usd(out["price_usd"])
    if "area_m2" in out.columns:
        out["area_m2"] = pd.to_numeric(out["area_m2"], errors="coerce")
    if "lat" in out.columns:
        out["lat"] = pd.to_numeric(out["lat"], errors="coerce")
    if "lon" in out.columns:
        out["lon"] = pd.to_numeric(out["lon"], errors="coerce")
    return out


def load_and_clean(csv_paths: List[Path], prefix_filter: str = "mexico") -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Combine regional CSVs, clean currency/coordinates, and derive price_per_m2."""
    selected = [p for p in sorted(csv_paths) if prefix_filter in p.name.lower()]
    if not selected:
        selected = sorted(csv_paths)
    frames = [_normalize_frame(pd.read_csv(p)) for p in selected]
    raw = pd.concat(frames, ignore_index=True)
    audit = {"raw_rows": int(len(raw))}

    cols = [c for c in ["property_type", "state", "lat", "lon", "area_m2", "price_usd"] if c in raw.columns]
    df = raw[cols].dropna().copy()
    df = df[(df["area_m2"] > 10) & (df["area_m2"] < 2000) & (df["price_usd"] > 5000)].copy()

    # Trim extreme 1%-99% price outliers for robust distribution & ANOVA diagnostics
    lo, hi = df["price_usd"].quantile([0.01, 0.99])
    df = df[(df["price_usd"] >= lo) & (df["price_usd"] <= hi)].copy()
    df["price_per_m2"] = df["price_usd"] / df["area_m2"]
    df["state"] = df["state"].astype(str).str.strip()
    df["property_type"] = df["property_type"].astype(str).str.strip().str.lower()
    audit["clean_rows"] = int(len(df))
    return df, audit


def variance_decomposition(df: pd.DataFrame) -> Dict[str, float]:
    """Quantify R^2 of log(price_usd) explained by area alone, state alone, and combined."""
    y = np.log(df["price_usd"].to_numpy())
    ss_tot = float(np.sum((y - y.mean()) ** 2))

    def _ols_r2(X: np.ndarray) -> float:
        A = np.column_stack([np.ones(len(X)), X])
        beta, *_ = np.linalg.lstsq(A, y, rcond=None)
        resid = y - A @ beta
        return float(1.0 - np.sum(resid ** 2) / ss_tot)

    X_area = np.log(df["area_m2"].to_numpy()).reshape(-1, 1)
    X_state = pd.get_dummies(df["state"], drop_first=True, dtype=float).to_numpy()
    X_type = pd.get_dummies(df["property_type"], drop_first=True, dtype=float).to_numpy()
    X_both = np.column_stack([X_area, X_state, X_type])

    return {
        "r2_area_only": round(_ols_r2(X_area), 4),
        "r2_state_only": round(_ols_r2(X_state), 4),
        "r2_area_state_type": round(_ols_r2(X_both), 4),
        "pearson_area_vs_price": round(float(df["area_m2"].corr(df["price_usd"])), 4),
    }
