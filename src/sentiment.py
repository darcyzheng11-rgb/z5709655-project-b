"""VADER and FinVADER headline sentiment with look-ahead-safe date alignment."""
from __future__ import annotations

import importlib.metadata
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
from nltk.sentiment.vader import SentimentIntensityAnalyzer


SCORE_COLUMNS = ["vader_compound", "finvader_compound"]


def align_to_trading_days(headlines: pd.DataFrame, trading_dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Map each headline to the same or next equity trading day."""
    required = {"date", "ticker", "sector", "title"}
    missing = required.difference(headlines.columns)
    if missing:
        raise ValueError(f"headlines missing columns: {sorted(missing)}")

    frame = headlines.copy()
    # News is UTC-aware; the market data is timezone-naive.
    frame["headline_date"] = pd.to_datetime(frame["date"], utc=True).dt.tz_localize(None).dt.normalize()
    calendar = pd.DatetimeIndex(pd.to_datetime(trading_dates)).tz_localize(None).normalize().unique().sort_values()
    positions = calendar.searchsorted(frame["headline_date"].to_numpy(), side="left")
    valid = positions < len(calendar)
    frame = frame.loc[valid].copy()
    frame["date"] = calendar.take(positions[valid])
    return frame.drop_duplicates(["ticker", "headline_date", "title"]).reset_index(drop=True)


def _finvader_analyzer() -> SentimentIntensityAnalyzer:
    """Construct FinVADER once using its SentiBigNomics and Henry lexicons.

    The upstream convenience function constructs a new analyser for every text.
    Loading its two official lexicons once gives identical scoring rules and is
    much faster for roughly 150,000 headlines.
    """
    try:
        package = importlib.metadata.distribution("finvader")
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError(
            "FinVADER is required for the build. Install requirements-dev.txt "
            "with Python 3.8-3.11 (the upstream package's supported versions)."
        ) from exc

    package_root = Path(package.locate_file("finvader"))
    senti = runpy.run_path(str(package_root / "SentiBignomics.py"))["lexicon1"]()
    henry = runpy.run_path(str(package_root / "Henry.py"))["lexicon2"]()
    # This is FinVADER's published calibration: scale SentiBigNomics by 0.1,
    # retain Henry's +/-1.5 scores, and update the standard VADER lexicon.
    senti = {term: value * 0.1 for term, value in senti.items()}
    analyzer = SentimentIntensityAnalyzer()
    analyzer.lexicon.update(senti)
    analyzer.lexicon.update(henry)
    return analyzer


def score_headlines(panel: pd.DataFrame) -> pd.DataFrame:
    """Score complete headline text with baseline VADER and improved FinVADER."""
    required = {"date", "ticker", "sector", "title"}
    missing = required.difference(panel.columns)
    if missing:
        raise ValueError(f"panel missing columns: {sorted(missing)}")

    scores = panel.copy()
    scores = scores.dropna(subset=["title", "ticker", "sector", "date"])
    scores["title"] = scores["title"].astype(str)
    scores = scores.loc[scores["title"].str.strip().ne("")].copy()
    # Preserve casing, punctuation and negation: they are inputs to VADER rules.
    vader = SentimentIntensityAnalyzer()
    finvader = _finvader_analyzer()
    scores["vader_compound"] = [vader.polarity_scores(text)["compound"] for text in scores["title"]]
    scores["finvader_compound"] = [finvader.polarity_scores(text)["compound"] for text in scores["title"]]
    return scores.reset_index(drop=True)


def ticker_day_sentiment(scores: pd.DataFrame) -> pd.DataFrame:
    """Average all headlines for each ticker and aligned trading day."""
    required = {"date", "ticker", "sector", *SCORE_COLUMNS}
    missing = required.difference(scores.columns)
    if missing:
        raise ValueError(f"scores missing columns: {sorted(missing)}")
    return (
        scores.groupby(["date", "ticker", "sector"], as_index=False)
        .agg(
            vader_compound=("vader_compound", "mean"),
            finvader_compound=("finvader_compound", "mean"),
            headline_count=("title", "size"),
        )
        .sort_values(["date", "sector", "ticker"])
        .reset_index(drop=True)
    )


def sector_sentiment_index(scores: pd.DataFrame, trading_dates: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """Build daily sector indices, equal-weighted across tickers.

    Missing ticker-days are explicitly neutral (zero). This avoids overweighting
    high-news-volume firms and produces a continuous app-ready series.
    """
    ticker_day = ticker_day_sentiment(scores) if "headline_count" not in scores.columns else scores.copy()
    universe = ticker_day[["ticker", "sector"]].drop_duplicates()
    if trading_dates is None:
        dates = pd.DatetimeIndex(ticker_day["date"].unique()).sort_values()
    else:
        dates = pd.DatetimeIndex(pd.to_datetime(trading_dates)).tz_localize(None).normalize().unique().sort_values()

    full = pd.MultiIndex.from_product([dates, universe["ticker"]], names=["date", "ticker"]).to_frame(index=False)
    full = full.merge(universe, on="ticker", how="left")
    full = full.merge(ticker_day, on=["date", "ticker", "sector"], how="left")
    full[SCORE_COLUMNS] = full[SCORE_COLUMNS].fillna(0.0)
    full["has_news"] = full["headline_count"].notna()
    full["headline_count"] = full["headline_count"].fillna(0).astype(int)

    return (
        full.groupby(["date", "sector"], as_index=False)
        .agg(
            vader_sentiment=("vader_compound", "mean"),
            finvader_sentiment=("finvader_compound", "mean"),
            ticker_coverage=("has_news", "sum"),
            headline_count=("headline_count", "sum"),
        )
        .sort_values(["date", "sector"])
        .reset_index(drop=True)
    )
