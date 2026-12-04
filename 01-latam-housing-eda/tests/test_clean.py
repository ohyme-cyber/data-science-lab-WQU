"""Unit tests for currency parsing, spatial cleaning, and variance decomposition."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.clean import parse_usd, variance_decomposition


def test_parse_usd():
    s = pd.Series(["$67,965.56", " 120000 ", "invalid"])
    out = parse_usd(s)
    assert abs(out.iloc[0] - 67965.56) < 1e-6
    assert out.iloc[1] == 120000.0
    assert pd.isna(out.iloc[2])


def test_variance_decomposition_bounds():
    df = pd.DataFrame({
        "state": ["A", "A", "B", "B", "C", "C"],
        "property_type": ["house", "apartment"] * 3,
        "area_m2": [100, 150, 100, 150, 100, 150],
        "price_usd": [100_000, 140_000, 200_000, 280_000, 300_000, 420_000],
    })
    d = variance_decomposition(df)
    assert 0.0 <= d["r2_area_only"] <= d["r2_area_state_type"] <= 1.0
    assert d["r2_state_only"] > d["r2_area_only"]


if __name__ == "__main__":
    test_parse_usd()
    test_variance_decomposition_bounds()
    print("All 01-latam-housing-eda unit tests passed.")
