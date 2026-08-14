"""Look-ahead-safe sentiment tilts for a combined equity/crypto fund."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.portfolios import performance_metrics


def apply_sentiment(
    weights: pd.DataFrame,
    sentiment: pd.DataFrame,
    equity_tickers: set[str] | list[str],
    score_col: str = "finvader_compound",
    tilt_strength: float = 0.5,
) -> pd.DataFrame:
    """Tilt equity holdings using only sentiment known before each rebalance.

    Each equity multiplier is ``1 + tilt_strength * score``. Scores are bounded
    to [-1, 1], and the equity sleeve is renormalised to its original total.
    Crypto weights are unchanged, preserving the base fund's asset-class split.
    """
    if not 0 <= tilt_strength <= 1:
        raise ValueError("tilt_strength must be between zero and one")
    required = {"date", "ticker", score_col}
    missing = required.difference(sentiment.columns)
    if missing:
        raise ValueError(f"sentiment missing columns: {sorted(missing)}")

    base = weights.copy().sort_index()
    base.index = pd.to_datetime(base.index)
    signal = sentiment[["date", "ticker", score_col]].copy()
    signal["date"] = pd.to_datetime(signal["date"])
    signal = signal.pivot(index="date", columns="ticker", values=score_col).sort_index()
    equities = [ticker for ticker in base.columns if ticker in set(equity_tickers)]
    if not equities:
        raise ValueError("no equity tickers overlap the weights")

    tilted_rows = []
    for rebalance_date, row in base.iterrows():
        # Strictly earlier means a headline aligned to day t can first affect t+1.
        available = signal.index[signal.index < rebalance_date]
        day_signal = signal.loc[available[-1]].reindex(equities).fillna(0.0) if len(available) else pd.Series(0.0, index=equities)
        multiplier = 1.0 + tilt_strength * day_signal.clip(-1.0, 1.0)
        equity_total = row[equities].sum()
        adjusted = row.copy()
        equity_weights = row[equities] * multiplier
        if equity_total > 0 and equity_weights.sum() > 0:
            adjusted[equities] = equity_weights / equity_weights.sum() * equity_total
        adjusted.name = rebalance_date
        tilted_rows.append(adjusted)

    tilted = pd.DataFrame(tilted_rows)
    tilted.index.name = "rebalance_date"
    return tilted


def returns_from_rebalance_weights(returns: pd.DataFrame, weights: pd.DataFrame) -> pd.Series:
    """Apply each target portfolio from its rebalance date until the next one."""
    panel = returns.copy().sort_index()
    targets = weights.copy().sort_index()
    panel.index = pd.to_datetime(panel.index)
    targets.index = pd.to_datetime(targets.index)
    live_dates = panel.index[panel.index >= targets.index.min()]
    daily_weights = targets.reindex(live_dates, method="ffill")
    daily = (panel.reindex(live_dates)[daily_weights.columns] * daily_weights).sum(axis=1)
    daily.name = "daily_return"
    daily.index.name = "date"
    return daily


def fusion_backtest(
    returns: pd.DataFrame,
    base_weights: pd.DataFrame,
    sentiment: pd.DataFrame,
    equity_tickers: set[str] | list[str],
    tilt_strength: float = 0.5,
    periods_per_year: int = 252,
) -> dict:
    """Create tilted weights and evaluate the sentiment-augmented portfolio."""
    weights = apply_sentiment(base_weights, sentiment, equity_tickers, tilt_strength=tilt_strength)
    daily = returns_from_rebalance_weights(returns, weights)
    growth = (1.0 + daily).cumprod().rename("growth_of_1")
    drawdown = (growth / growth.cummax() - 1.0).rename("drawdown")
    metrics = performance_metrics(daily, periods_per_year)
    metrics.update(
        {
            "method": "min_variance_finvader_tilt",
            "estimation_window_days": 252,
            "rebalance_frequency": "monthly_first_trading_day",
            "first_live_date": daily.index.min(),
            "last_live_date": daily.index.max(),
            "periods_per_year": periods_per_year,
            "risk_free_rate": 0.0,
            "tilt_strength": tilt_strength,
        }
    )
    return {"daily_returns": daily, "weights": weights, "growth": growth, "drawdown": drawdown, "metrics": metrics}
