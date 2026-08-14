"""Walk-forward, combined equity-and-crypto portfolio backtests.

Portfolio returns are evaluated on the equity trading calendar.  Crypto returns
are calculated on crypto's own daily calendar before they are aligned by the
caller, so weekend prices are never accidentally differenced against Friday.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize


VALID_METHODS = {"equal_weight", "min_variance"}


def _minimum_variance_weights(history: pd.DataFrame) -> pd.Series:
    """Return long-only minimum-variance weights estimated from ``history``.

    A very small diagonal ridge makes the covariance matrix numerically stable.
    The fallback is equal weight if an optimiser failure occurs, which keeps a
    reproducible backtest available rather than silently using invalid weights.
    """
    n_assets = history.shape[1]
    equal = np.repeat(1.0 / n_assets, n_assets)
    covariance = history.cov().to_numpy(dtype=float)
    ridge = max(float(np.trace(covariance)) / n_assets, 1e-12) * 1e-8
    covariance = covariance + np.eye(n_assets) * ridge

    result = minimize(
        fun=lambda w: float(w @ covariance @ w),
        x0=equal,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_assets,
        constraints={"type": "eq", "fun": lambda w: float(w.sum() - 1.0)},
        options={"ftol": 1e-12, "maxiter": 500},
    )
    weights = result.x if result.success and np.isfinite(result.x).all() else equal
    weights = np.clip(weights, 0.0, None)
    weights = weights / weights.sum()
    return pd.Series(weights, index=history.columns, name="weight")


def _weights(history: pd.DataFrame, method: str) -> pd.Series:
    if method == "equal_weight":
        return pd.Series(1.0 / history.shape[1], index=history.columns, name="weight")
    if method == "min_variance":
        return _minimum_variance_weights(history)
    raise ValueError(f"Unknown method '{method}'. Choose from {sorted(VALID_METHODS)}.")


def performance_metrics(daily_returns: pd.Series, periods_per_year: int = 252) -> dict:
    """Calculate CAGR, annualised volatility, zero-rate Sharpe and max drawdown."""
    series = pd.Series(daily_returns, dtype=float).dropna()
    if series.empty:
        raise ValueError("daily_returns must contain at least one observation")
    growth = (1.0 + series).cumprod()
    years = len(series) / periods_per_year
    annual_return = growth.iloc[-1] ** (1.0 / years) - 1.0 if years else np.nan
    annual_volatility = series.std(ddof=1) * np.sqrt(periods_per_year)
    sharpe = annual_return / annual_volatility if annual_volatility > 0 else np.nan
    drawdown = growth / growth.cummax() - 1.0
    return {
        "annualized_return": annual_return,
        "annualized_volatility": annual_volatility,
        "sharpe_ratio": sharpe,
        "max_drawdown": drawdown.min(),
        "growth_of_1": growth.iloc[-1],
        "observations": len(series),
    }


def oos_backtest(
    returns: pd.DataFrame,
    method: str = "min_variance",
    estimation_window: int = 252,
    rebalance: str = "MS",
    periods_per_year: int = 252,
) -> dict:
    """Run a monthly-rebalanced, no-look-ahead walk-forward backtest.

    ``returns`` must be a date-indexed, complete return panel on the intended
    trading calendar. At each first trading day of a calendar month, weights use
    only the preceding ``estimation_window`` rows; the resulting weights apply to
    that day and are held until the next monthly rebalance.
    """
    if method not in VALID_METHODS:
        raise ValueError(f"Unknown method '{method}'. Choose from {sorted(VALID_METHODS)}.")
    if estimation_window < 2:
        raise ValueError("estimation_window must be at least 2")

    panel = returns.copy()
    panel.index = pd.to_datetime(panel.index)
    panel = panel.sort_index()
    if panel.index.has_duplicates:
        raise ValueError("returns index must have unique dates")
    panel = panel.dropna(how="any")
    if len(panel) <= estimation_window:
        raise ValueError("not enough complete returns for the estimation window")

    # The first observed trading date in each calendar month. These are calendar
    # labels, not a fixed 21-day interval, so holidays are handled correctly.
    monthly_first = pd.Series(panel.index, index=panel.index).groupby(panel.index.to_period("M")).min()
    rebalance_dates = set(monthly_first.tolist())

    portfolio_returns: dict[pd.Timestamp, float] = {}
    weight_rows: list[pd.Series] = []
    current_weights: pd.Series | None = None
    for position, date in enumerate(panel.index):
        if position < estimation_window:
            continue
        if current_weights is None or date in rebalance_dates:
            # iloc excludes position, so the current day's return is never used.
            current_weights = _weights(panel.iloc[position - estimation_window:position], method)
            snapshot = current_weights.rename(date)
            weight_rows.append(snapshot)
        portfolio_returns[date] = float(panel.loc[date].dot(current_weights))

    daily = pd.Series(portfolio_returns, name="daily_return", dtype=float)
    daily.index.name = "date"
    weights = pd.DataFrame(weight_rows)
    weights.index.name = "rebalance_date"
    weights.columns.name = "ticker"
    growth = (1.0 + daily).cumprod().rename("growth_of_1")
    drawdown = (growth / growth.cummax() - 1.0).rename("drawdown")
    metrics = performance_metrics(daily, periods_per_year)
    metrics.update(
        {
            "method": method,
            "estimation_window_days": estimation_window,
            "rebalance_frequency": "monthly_first_trading_day",
            "first_live_date": daily.index.min(),
            "last_live_date": daily.index.max(),
            "periods_per_year": periods_per_year,
            "risk_free_rate": 0.0,
        }
    )
    return {"daily_returns": daily, "weights": weights, "growth": growth, "drawdown": drawdown, "metrics": metrics}
