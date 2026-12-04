"""Causality tests ensuring lag features never leak future values."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ts_data import build_causal_lags


def test_causal_lags_do_not_leak_future():
    idx = pd.date_range("2025-01-01", periods=60, freq="1h")
    s1 = pd.Series(np.arange(60, dtype=float), index=idx)
    s2 = s1.copy()
    s2.iloc[40:] = 9999.0  # mutate future values from t=40 onward

    X1, _ = build_causal_lags(s1, n_lags=12, horizon=1)
    X2, _ = build_causal_lags(s2, n_lags=12, horizon=1)

    # All lag rows at timestamps <= idx[40] must be identical
    cutoff = idx[40]
    assert X1.loc[:cutoff].equals(X2.loc[:cutoff])


if __name__ == "__main__":
    test_causal_lags_do_not_leak_future()
    print("All 03-nairobi-air-quality-ts causality tests passed.")
