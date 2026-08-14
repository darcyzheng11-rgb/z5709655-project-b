"""Small deterministic checks for sentiment alignment and fusion timing."""
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src.fusion import apply_sentiment
from src.sentiment import align_to_trading_days, sector_sentiment_index


def test_weekend_headline_maps_to_next_trading_day():
    headlines = pd.DataFrame(
        {
            "date": pd.to_datetime(["2023-01-07"], utc=True),
            "ticker": ["AAA"],
            "sector": ["Tech"],
            "title": ["Weekend headline"],
        }
    )
    aligned = align_to_trading_days(headlines, pd.DatetimeIndex(["2023-01-06", "2023-01-09"]))
    assert aligned.loc[0, "date"] == pd.Timestamp("2023-01-09")


def test_sector_index_treats_missing_ticker_day_as_neutral():
    ticker_day = pd.DataFrame(
        {
            "date": [pd.Timestamp("2023-01-09")],
            "ticker": ["AAA"],
            "sector": ["Tech"],
            "vader_compound": [0.4],
            "finvader_compound": [0.6],
            "headline_count": [1],
        }
    )
    # Add BBB to the known universe on a different date; it is neutral on Jan 9.
    ticker_day = pd.concat(
        [
            ticker_day,
            pd.DataFrame(
                {
                    "date": [pd.Timestamp("2023-01-10")], "ticker": ["BBB"], "sector": ["Tech"],
                    "vader_compound": [0.0], "finvader_compound": [0.0], "headline_count": [1],
                }
            ),
        ],
        ignore_index=True,
    )
    index = sector_sentiment_index(ticker_day, pd.DatetimeIndex(["2023-01-09", "2023-01-10"]))
    jan9 = index.loc[index["date"].eq(pd.Timestamp("2023-01-09"))].iloc[0]
    assert jan9["finvader_sentiment"] == 0.3
    assert jan9["ticker_coverage"] == 1


def test_fusion_uses_only_strictly_earlier_signal():
    weights = pd.DataFrame(
        [[0.4, 0.4, 0.2]], index=pd.DatetimeIndex(["2023-01-10"]), columns=["AAA", "BBB", "BTC-USD"]
    )
    same_day = pd.DataFrame(
        {"date": [pd.Timestamp("2023-01-10")], "ticker": ["AAA"], "finvader_compound": [1.0]}
    )
    unchanged = apply_sentiment(weights, same_day, {"AAA", "BBB"})
    pd.testing.assert_series_equal(unchanged.iloc[0], weights.iloc[0], check_names=False)

    prior_day = same_day.assign(date=pd.Timestamp("2023-01-09"))
    tilted = apply_sentiment(weights, prior_day, {"AAA", "BBB"})
    assert tilted.iloc[0]["AAA"] > weights.iloc[0]["AAA"]
    assert tilted.iloc[0]["BTC-USD"] == weights.iloc[0]["BTC-USD"]
    assert abs(tilted.iloc[0].sum() - 1.0) < 1e-12
