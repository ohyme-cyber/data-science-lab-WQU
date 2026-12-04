"""Data loading, schema normalization, and outlier bounds for Buenos Aires apartments."""
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd


def _parse_gcba_or_properati(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize either GCBA open data or Properati-style columns into a unified table."""
    out = pd.DataFrame(index=df.index)
    if "operation" in df.columns:
        df = df[df["operation"].astype(str).str.lower() == "sell"].copy()
    if "property_type" in df.columns:
        df = df[df["property_type"].astype(str).str.lower().isin(["apartment", "departamento"])].copy()

    out = pd.DataFrame(index=df.index)
    if "price_aprox_usd" in df.columns:
        out["price_usd"] = pd.to_numeric(df["price_aprox_usd"], errors="coerce")
    elif "dolares" in df.columns:
        out["price_usd"] = pd.to_numeric(df["dolares"], errors="coerce")
    else:
        out["price_usd"] = pd.to_numeric(df.get("price"), errors="coerce")

    if "surface_covered_in_m2" in df.columns:
        out["area_m2"] = pd.to_numeric(df["surface_covered_in_m2"], errors="coerce")
    elif "m2" in df.columns:
        out["area_m2"] = pd.to_numeric(df["m2"], errors="coerce")
    else:
        out["area_m2"] = pd.to_numeric(df.get("surface_total_in_m2"), errors="coerce")

    if "place_with_parent_names" in df.columns:
        parts = df["place_with_parent_names"].astype(str).str.split("|", expand=True)
        out["city"] = parts[2] if parts.shape[1] > 2 else ""
        out["neighborhood"] = parts[3] if parts.shape[1] > 3 else ""
        df_city_mask = out["city"].astype(str).str.contains("Capital Federal", case=False, na=False)
        out = out.loc[df_city_mask].copy()
        df = df.loc[df_city_mask]
    elif "barrio" in df.columns:
        out["neighborhood"] = df["barrio"].astype(str)
    else:
        out["neighborhood"] = "Unknown"

    if "lat-lon" in df.columns:
        coords = df["lat-lon"].astype(str).str.split(",", expand=True)
        out["lat"] = pd.to_numeric(coords[0], errors="coerce")
        out["lon"] = pd.to_numeric(coords[1], errors="coerce")
    else:
        out["lat"] = pd.to_numeric(df.get("lat", np.nan), errors="coerce")
        out["lon"] = pd.to_numeric(df.get("lon", np.nan), errors="coerce")

    out["rooms"] = pd.to_numeric(df.get("rooms", df.get("ambientes", np.nan)), errors="coerce")
    return out


def load_clean_ba(data_dir: Path) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Load all CSVs in data_dir, apply domain sanity bounds, and return clean modeling DataFrame."""
    csvs = sorted(data_dir.glob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No CSVs in {data_dir}. Run `python data/download_data.py` first.")

    raw = pd.concat([_parse_gcba_or_properati(pd.read_csv(p)) for p in csvs], ignore_index=True)
    audit = {"raw_capital_federal_apts": int(len(raw))}

    # Domain validity bounds (no target-quantile leakage across folds)
    mask = (
        raw["price_usd"].between(20_000, 1_500_000)
        & raw["area_m2"].between(15, 400)
        & raw["neighborhood"].notna()
        & (raw["neighborhood"].astype(str).str.strip() != "")
    )
    df = raw.loc[mask].copy()
    df["neighborhood"] = df["neighborhood"].astype(str).str.strip()
    df = df.drop_duplicates(subset=["price_usd", "area_m2", "neighborhood", "lat", "lon"]).reset_index(drop=True)
    audit["clean_rows"] = int(len(df))
    audit["n_neighborhoods"] = int(df["neighborhood"].nunique())
    return df, audit
