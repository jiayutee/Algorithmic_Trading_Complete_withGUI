"""I9: close two test gaps in core/news_pipeline.py.

1. merge_features_into_prices with a tz-NAIVE price index (treated as UTC), pinning the
   current bucketing contract (item inside a bar -> that bar; known at bar close, not at open).
2. interval_to_pandas_freq mapping, including the unknown-interval fallback.
"""
from __future__ import annotations

import pandas as pd
import pytest

from core.news_pipeline import NewsPipeline, interval_to_pandas_freq
from core.sentiment import SentimentAnalyzer


@pytest.mark.parametrize(
    "interval, expected",
    [
        ("1m", "1min"), ("2m", "2min"), ("5m", "5min"), ("15m", "15min"), ("30m", "30min"),
        ("60m", "60min"), ("1h", "1h"), ("1d", "1D"), ("1wk", "1W"), ("1mo", "1MS"),
    ],
)
def test_interval_to_pandas_freq_known(interval, expected):
    assert interval_to_pandas_freq(interval) == expected
    # every mapped value must be a frequency pandas accepts
    pd.tseries.frequencies.to_offset(expected)


@pytest.mark.parametrize("interval", ["", "4h", "1D", "weird"])
def test_interval_to_pandas_freq_unknown_falls_back_to_daily(interval):
    assert interval_to_pandas_freq(interval) == "1D"


def _news(rows):
    df = pd.DataFrame(rows, columns=["datetime", "sentiment_balance"])
    df["headline"] = [f"h{i}" for i in range(len(df))]
    df["source"] = "rss"
    return df


def test_merge_tz_naive_price_index_is_treated_as_utc():
    pipeline = NewsPipeline(sentiment_analyzer=SentimentAnalyzer(force_rule_based=True))
    # tz-naive hourly bars (no tzinfo at all)
    price_index = pd.DatetimeIndex(["2026-05-24 10:00", "2026-05-24 11:00", "2026-05-24 12:00"])
    assert price_index.tz is None
    price_df = pd.DataFrame({"close": [1.0, 2.0, 3.0]}, index=price_index)
    # one item at 10:30 UTC, one at 12:00 UTC (tz-aware strings)
    news_df = _news([("2026-05-24T10:30:00+00:00", 0.6), ("2026-05-24T12:00:00+00:00", -0.4)])

    merged = pipeline.merge_features_into_prices(price_df, news_df, interval="1h")

    assert merged.index.tz is None  # output stays UTC-naive
    assert list(merged.index) == list(price_index)  # naive input read as UTC, not shifted by a local offset
    assert merged["close"].tolist() == [1.0, 2.0, 3.0]
    # Current contract (documented, not endorsed): news is bucketed by the bar's START label, so an item
    # published INSIDE a bar (10:30) is attached to that bar (10:00). That is known by the bar's close,
    # but would leak if a feature were used at the bar's open. Empty buckets read 0, not carried forward.
    assert merged["news_count"].tolist() == [1.0, 0.0, 1.0]
    assert merged["sentiment_balance"].tolist() == pytest.approx([0.6, 0.0, -0.4])
    # Nothing is attached to a bar that ends before the item was published.
    assert merged.loc["2026-05-24 11:00", "news_count"] == 0


def test_merge_tz_naive_matches_explicit_utc():
    pipeline = NewsPipeline(sentiment_analyzer=SentimentAnalyzer(force_rule_based=True))
    naive = pd.DatetimeIndex(["2026-05-24", "2026-05-25", "2026-05-26"])
    news_df = _news([("2026-05-25T08:00:00+00:00", 0.5)])
    a = pipeline.merge_features_into_prices(pd.DataFrame({"close": [1.0, 2.0, 3.0]}, index=naive), news_df, "1d")
    b = pipeline.merge_features_into_prices(
        pd.DataFrame({"close": [1.0, 2.0, 3.0]}, index=naive.tz_localize("UTC")), news_df, "1d"
    )
    pd.testing.assert_frame_equal(a, b)
    assert a["news_count"].tolist() == [0.0, 1.0, 1.0]
