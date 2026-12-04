"""Time-series forecasting models and walk-forward validation."""
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.arima.model import ARIMA


def walk_forward_ridge_lags(X: pd.DataFrame, y: pd.Series, test_size: int = 480, step: int = 24, alpha: float = 10.0):
    """Expanding-window walk-forward evaluation for lag-based Ridge regression."""
    split = len(y) - test_size
    preds, actuals, idx = [], [], []
    for start in range(split, len(y), step):
        end = min(start + step, len(y))
        model = Ridge(alpha=alpha).fit(X.iloc[:start], y.iloc[:start])
        p = model.predict(X.iloc[start:end])
        preds.append(p)
        actuals.append(y.iloc[start:end].to_numpy())
        idx.extend(y.index[start:end])
    y_true = np.concatenate(actuals)
    y_pred = np.concatenate(preds)
    return pd.Series(y_true, index=idx), pd.Series(y_pred, index=idx)


def walk_forward_stat_model(
    series: pd.Series,
    model_type: str = "ar",
    test_size: int = 480,
    step: int = 48,
    horizon: int = 1,
) -> Tuple[pd.Series, pd.Series]:
    """Walk-forward evaluation for AutoReg(24) or ARMA(2, 1) with multi-step horizon."""
    split = len(series) - test_size
    preds, actuals, idx = [], [], []

    if model_type == "arma":
        # Rolling 720h window refit every `step` hours + multi-step forecast inside each block
        window = 720
        for origin in range(split, len(series) - horizon + 1, step):
            tr_start = max(0, origin - window)
            fit = ARIMA(series.iloc[tr_start:origin].to_numpy(), order=(2, 0, 1)).fit()
            cur_fit = fit
            block_end = min(origin + step, len(series) - horizon + 1)
            for t in range(origin, block_end):
                fc = cur_fit.forecast(steps=horizon)[-1]
                preds.append(float(fc))
                actuals.append(float(series.iloc[t + horizon - 1]))
                idx.append(series.index[t + horizon - 1])
                if t + 1 < block_end:
                    cur_fit = cur_fit.append([float(series.iloc[t])], refit=False)
        return pd.Series(actuals, index=idx), pd.Series(preds, index=idx)

    # AutoReg(24): closed-form OLS refit every `step` hours, linear dot-product inside block
    for origin in range(split, len(series) - horizon + 1, step):
        train = series.iloc[:origin].to_numpy()
        fit = AutoReg(train, lags=24).fit()
        params = fit.params  # [const, phi_1, ..., phi_24]
        block_end = min(origin + step, len(series) - horizon + 1)
        for t in range(origin, block_end):
            hist = list(series.iloc[t - 24 : t].to_numpy())
            for _ in range(horizon):
                nxt = float(params[0] + np.dot(params[1:], hist[-24:][::-1]))
                hist.append(nxt)
            preds.append(hist[-1])
            actuals.append(float(series.iloc[t + horizon - 1]))
            idx.append(series.index[t + horizon - 1])

    return pd.Series(actuals, index=idx), pd.Series(preds, index=idx)


def score_forecast(y_true: pd.Series, y_pred: pd.Series) -> Dict[str, float]:
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 3),
    }
