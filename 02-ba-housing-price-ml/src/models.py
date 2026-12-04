"""Leakage-free scikit-learn pipelines for Buenos Aires apartment valuation."""
from category_encoders import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

NUM_COLS = ["area_m2", "lat", "lon", "rooms"]
CAT_COLS = ["neighborhood"]


def build_preprocessor(use_location: bool = True) -> ColumnTransformer:
    """Create a fold-isolated ColumnTransformer for numeric and categorical features."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    if not use_location:
        return ColumnTransformer([("num", num_pipe, ["area_m2"])])

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("ohe", OneHotEncoder(use_cat_names=True, handle_unknown="value")),
    ])
    return ColumnTransformer([
        ("num", num_pipe, NUM_COLS),
        ("cat", cat_pipe, CAT_COLS),
    ])


def get_candidate_models():
    """Return dictionary of candidate pipelines from simplest baseline to regularized & tree models."""
    return {
        "Mean baseline": DummyRegressor(strategy="mean"),
        "OLS (area only)": Pipeline([("prep", build_preprocessor(use_location=False)), ("reg", LinearRegression())]),
        "OLS (area + geo + neighborhood)": Pipeline([("prep", build_preprocessor(True)), ("reg", LinearRegression())]),
        "Ridge (alpha=10)": Pipeline([("prep", build_preprocessor(True)), ("reg", Ridge(alpha=10.0))]),
        "Lasso (alpha=100)": Pipeline([("prep", build_preprocessor(True)), ("reg", Lasso(alpha=100.0, max_iter=5000))]),
        "HistGradientBoosting": Pipeline([
            ("prep", build_preprocessor(True)),
            ("reg", HistGradientBoostingRegressor(max_depth=6, learning_rate=0.06, random_state=0)),
        ]),
    }
