"""Leakage and spatial split tests for Buenos Aires housing ML pipeline."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models import CAT_COLS, NUM_COLS, get_candidate_models


def test_unknown_neighborhood_handled_without_leakage():
    X_train = pd.DataFrame({
        "area_m2": [50, 80, 100, 120],
        "lat": [-34.6, -34.61, -34.59, -34.58],
        "lon": [-58.4, -58.41, -58.42, -58.43],
        "rooms": [2, 3, 3, np.nan],
        "neighborhood": ["Palermo", "Belgrano", "Palermo", "Caballito"],
    })
    y_train = np.array([150_000, 220_000, 280_000, 240_000], dtype=float)
    X_test = pd.DataFrame({
        "area_m2": [70],
        "lat": [-34.62],
        "lon": [-58.45],
        "rooms": [np.nan],
        "neighborhood": ["UnseenBarrio"],
    })
    pipe = get_candidate_models()["Ridge (alpha=10)"].fit(X_train[NUM_COLS + CAT_COLS], y_train)
    pred = pipe.predict(X_test[NUM_COLS + CAT_COLS])
    assert pred.shape == (1,) and np.isfinite(pred[0])


def test_group_kfold_disjoint_neighborhoods():
    groups = np.array(["A", "A", "B", "B", "C", "C", "D", "D", "E", "E"])
    X = np.zeros((10, 2))
    gkf = GroupKFold(n_splits=5)
    for tr, te in gkf.split(X, groups=groups):
        assert set(groups[tr]).isdisjoint(set(groups[te]))


if __name__ == "__main__":
    test_unknown_neighborhood_handled_without_leakage()
    test_group_kfold_disjoint_neighborhoods()
    print("All 02-ba-housing-price-ml tests passed.")
