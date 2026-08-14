"""Reproduce the completed combined-fund backtest milestone.

Run from the project root: ``python scripts/run_part_b.py``.
"""
from __future__ import annotations

import pathlib
import sys

import matplotlib

# This script is run non-interactively (including on a clean CI machine), so it
# must use a file-rendering backend rather than a desktop GUI backend.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nltk
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import data_access  # noqa: E402
from src.fusion import fusion_backtest  # noqa: E402
from src.portfolios import oos_backtest  # noqa: E402
from src.sentiment import (  # noqa: E402
    align_to_trading_days,
    score_headlines,
    sector_sentiment_index,
    ticker_day_sentiment,
)


METHOD_LABELS = {"equal_weight": "Combined Equal Weight", "min_variance": "Combined Minimum Variance"}
FUSION_LABEL = "Combined Minimum Variance + finVADER"


def _native_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Calculate adjusted-close returns within each asset's native calendar."""
    prices = prices.loc[prices["date"] <= pd.Timestamp("2023-12-31")].copy()
    wide_prices = prices.pivot(index="date", columns="ticker", values="adjClose").sort_index()
    return wide_prices.pct_change(fill_method=None)


def combined_returns_panel() -> pd.DataFrame:
    """Create the fund universe on the equity trading calendar only."""
    equity_returns = _native_returns(data_access.load_equity_prices())
    crypto_returns = _native_returns(data_access.load_crypto_prices())
    # Reindexing crypto *returns* (not prices) intentionally drops weekend-only
    # performance because the combined fund is tradable on equity trading days.
    combined = equity_returns.join(crypto_returns.reindex(equity_returns.index), how="left")
    return combined.dropna(how="any")


def _save_figures(results: dict[str, dict], figures_dir: pathlib.Path) -> None:
    labels = list(results)
    plt.style.use("seaborn-v0_8-whitegrid")

    fig, ax = plt.subplots(figsize=(10, 5))
    for label, result in results.items():
        ax.plot(result["growth"].index, result["growth"], label=label)
    ax.set(title="Combined fund: growth of $1", xlabel="Date", ylabel="Value ($)")
    ax.legend()
    fig.tight_layout(); fig.savefig(figures_dir / "growth_of_1.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    for label, result in results.items():
        ax.plot(result["drawdown"].index, result["drawdown"] * 100, label=label)
    ax.set(title="Combined fund: drawdown", xlabel="Date", ylabel="Drawdown (%)")
    ax.legend()
    fig.tight_layout(); fig.savefig(figures_dir / "drawdown.png", dpi=180); plt.close(fig)

    # The CSV preserves every asset weight; this exhibit shows the ten largest
    # latest minimum-variance holdings so it remains legible in the report.
    minvar = results[METHOD_LABELS["min_variance"]]["weights"]
    displayed = minvar.iloc[-1].nlargest(10).index
    fig, ax = plt.subplots(figsize=(11, 6))
    minvar[displayed].plot.area(ax=ax, linewidth=0)
    ax.set(title="Minimum-variance fund: ten largest holdings over time", xlabel="Rebalance date", ylabel="Target weight")
    ax.legend(title="Ticker", bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.tight_layout(); fig.savefig(figures_dir / "weights_over_time.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    for label in labels:
        metric = results[label]["metrics"]
        ax.scatter(metric["annualized_volatility"] * 100, metric["annualized_return"] * 100, s=80)
        ax.annotate(label.replace("Combined ", ""), (metric["annualized_volatility"] * 100, metric["annualized_return"] * 100), xytext=(6, 6), textcoords="offset points")
    ax.set(title="Out-of-sample return-risk comparison", xlabel="Annualized volatility (%)", ylabel="Annualized return (%)")
    fig.tight_layout(); fig.savefig(figures_dir / "return_risk_comparison.png", dpi=180); plt.close(fig)


def _save_sentiment_figures(index: pd.DataFrame, comparison: pd.DataFrame, figures_dir: pathlib.Path) -> None:
    """Save the required sector time series and baseline/model comparison."""
    sectors = sorted(index["sector"].unique())
    fig, axes = plt.subplots(5, 2, figsize=(13, 15), sharex=True, sharey=True)
    for sector, ax in zip(sectors, axes.flat):
        subset = index.loc[index["sector"].eq(sector)].set_index("date")
        smoothed = subset["finvader_sentiment"].rolling(21, min_periods=5).mean()
        ax.plot(smoothed.index, smoothed, color="#275DAD", linewidth=1.2)
        ax.axhline(0, color="black", linewidth=0.6)
        ax.set_title(sector)
    fig.suptitle("Equity sector sentiment indices — FinVADER, 21-trading-day average", y=1.01)
    fig.supxlabel("Date"); fig.supylabel("Equal-weight ticker sentiment")
    fig.tight_layout(); fig.savefig(figures_dir / "sector_sentiment_index.png", dpi=180, bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    plotted = comparison.set_index("model")[["neutral_headline_rate", "nonneutral_headline_rate"]] * 100
    plotted.plot.bar(ax=ax, color=["#A6A6A6", "#275DAD"])
    ax.set(title="Headline classification coverage: VADER vs FinVADER", xlabel="Model", ylabel="Headlines (%)")
    ax.tick_params(axis="x", rotation=0); ax.legend(["Neutral", "Non-neutral"])
    fig.tight_layout(); fig.savefig(figures_dir / "sentiment_model_comparison.png", dpi=180); plt.close(fig)


def _save_fusion_figure(results: dict[str, dict], figures_dir: pathlib.Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    for label in (METHOD_LABELS["min_variance"], FUSION_LABEL):
        ax.plot(results[label]["growth"].index, results[label]["growth"], label=label)
    ax.set(title="Sentiment fusion: base vs FinVADER-augmented fund", xlabel="Date", ylabel="Growth of $1")
    ax.legend()
    fig.tight_layout(); fig.savefig(figures_dir / "fusion_before_after.png", dpi=180); plt.close(fig)


def main() -> None:
    data_dir, tables_dir, figures_dir = (ROOT / "results" / "data", ROOT / "results" / "tables", ROOT / "results" / "figures")
    for directory in (data_dir, tables_dir, figures_dir):
        directory.mkdir(parents=True, exist_ok=True)

    nltk_dir = ROOT / "work" / "nltk_data"
    nltk_dir.mkdir(parents=True, exist_ok=True)
    nltk.data.path.insert(0, str(nltk_dir))
    nltk.download("vader_lexicon", download_dir=str(nltk_dir), quiet=True)

    returns = combined_returns_panel()
    results: dict[str, dict] = {}
    for method, label in METHOD_LABELS.items():
        results[label] = oos_backtest(returns, method=method, estimation_window=252, periods_per_year=252)

    # Align raw headlines first, then score unchanged text. Sentiment aligned to
    # day t is not available to fusion until a strictly later trading date.
    equity_prices = data_access.load_equity_prices()
    trading_dates = pd.DatetimeIndex(equity_prices.loc[equity_prices["date"] <= "2023-12-31", "date"].unique()).sort_values()
    aligned = align_to_trading_days(data_access.load_news_headlines(), trading_dates)
    headline_scores = score_headlines(aligned)
    ticker_scores = ticker_day_sentiment(headline_scores)
    sector_index = sector_sentiment_index(ticker_scores, trading_dates)
    sector_index.to_csv(data_dir / "sector_sentiment_index.csv", index=False)

    equity_tickers = set(equity_prices["ticker"].unique())
    results[FUSION_LABEL] = fusion_backtest(
        returns,
        results[METHOD_LABELS["min_variance"]]["weights"],
        ticker_scores,
        equity_tickers,
        tilt_strength=0.5,
    )

    returns_out = pd.concat(
        [result["daily_returns"].rename(label) for label, result in results.items()], axis=1
    ).rename_axis("date").reset_index()
    returns_out.to_csv(data_dir / "fund_returns.csv", index=False)

    weight_out = pd.concat(
        [result["weights"].stack().rename("weight") for result in results.values()], axis=1, keys=results.keys()
    ).stack(future_stack=True).rename("weight").reset_index()
    weight_out.columns = ["rebalance_date", "ticker", "fund", "weight"]
    weight_out.to_csv(data_dir / "fund_weights.csv", index=False)

    metrics = pd.DataFrame([result["metrics"] for result in results.values()])
    metrics.insert(0, "fund", list(results))
    metrics.to_csv(tables_dir / "performance_metrics.csv", index=False)

    neutral_cutoff = 0.05
    comparison = pd.DataFrame(
        [
            {
                "model": "VADER",
                "mean_compound": headline_scores["vader_compound"].mean(),
                "neutral_headline_rate": headline_scores["vader_compound"].abs().lt(neutral_cutoff).mean(),
            },
            {
                "model": "FinVADER",
                "mean_compound": headline_scores["finvader_compound"].mean(),
                "neutral_headline_rate": headline_scores["finvader_compound"].abs().lt(neutral_cutoff).mean(),
            },
        ]
    )
    comparison["nonneutral_headline_rate"] = 1.0 - comparison["neutral_headline_rate"]
    comparison["headline_count"] = len(headline_scores)
    comparison.to_csv(tables_dir / "sentiment_model_comparison.csv", index=False)

    fusion_comparison = metrics.loc[
        metrics["fund"].isin([METHOD_LABELS["min_variance"], FUSION_LABEL]),
        ["fund", "annualized_return", "annualized_volatility", "sharpe_ratio", "max_drawdown", "growth_of_1"],
    ]
    fusion_comparison.to_csv(tables_dir / "fusion_performance_comparison.csv", index=False)
    _save_figures(results, figures_dir)
    _save_sentiment_figures(sector_index, comparison, figures_dir)
    _save_fusion_figure(results, figures_dir)

    print(f"Combined return panel: {returns.shape[0]} equity-calendar days x {returns.shape[1]} assets")
    print(metrics[["fund", "first_live_date", "annualized_return", "annualized_volatility", "sharpe_ratio", "max_drawdown"]].to_string(index=False))
    print("Headline model comparison:")
    print(comparison.to_string(index=False))
    print(f"Saved outputs under {ROOT / 'results'}")


if __name__ == "__main__":
    main()
