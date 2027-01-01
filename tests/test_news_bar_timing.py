"""I12: news must not reach a bar that closed before the news was published."""
from __future__ import annotations

import pandas as pd
import pytest

from core.data_loader import DataLoader
from core.feature_engineering import build_features
from core.news_pipeline import NewsPipeline, bar_close_times
from core.sentiment import SentimentAnalyzer


@pytest.fixture
def pipeline():
    return NewsPipeline(sentiment_analyzer=SentimentAnalyzer(force_rule_based=True))


def _news(*rows):
    df = pd.DataFrame(rows, columns=["datetime", "sentiment_balance"])
    df["headline"] = [f"h{i}" for i in range(len(df))]
    df["source"] = "rss"
    return df


def _bars(*labels):
    return pd.DataFrame({"close": range(1, len(labels) + 1)}, index=pd.DatetimeIndex(labels), dtype=float)


def _counts(pipeline, bars, news, interval, symbol):
    return pipeline.merge_features_into_prices(bars, news, interval, symbol=symbol)["news_count"].tolist()


def test_us_stock_after_hours_news_goes_to_the_next_session(pipeline):
    bars = _bars("2026-05-28", "2026-05-29", "2026-06-01")                 # Thu, Fri, Mon
    evening = _news(("2026-05-28T20:30:00+00:00", 0.9), ("2026-05-29T12:00:00+00:00", 0.1))   # 16:30 New York Thu; Fri
    # the leak: plain UTC buckets put Thursday-evening news on the Thursday bar, which closed 30 minutes earlier
    assert pipeline.merge_features_into_prices(bars, evening, "1d")["news_count"].tolist()[0] == 1
    assert _counts(pipeline, bars, evening, "1d", "AAPL")[:2] == [0, 2]


def test_cutoff_is_the_new_york_close_in_summer_and_winter(pipeline):
    for day, nxt, close_utc in (("2026-05-28", "2026-05-29", "20:00"), ("2026-01-14", "2026-01-15", "21:00")):
        close = pd.Timestamp(f"{day} {close_utc}", tz="UTC")
        bars = _bars(day, nxt)
        assert _counts(pipeline, bars, _news((close - pd.Timedelta("1s"), 1.0)), "1d", "SPY")[0] == 1
        assert _counts(pipeline, bars, _news((close, 1.0)), "1d", "SPY") == [0, 1]


def test_weekend_news_reaches_monday_and_late_or_old_news_is_dropped(pipeline):
    bars = _bars("2026-05-29", "2026-06-01")                               # Fri, Mon
    news = _news(("2026-05-20T12:00:00+00:00", 1.0), ("2026-05-30T12:00:00+00:00", 0.5), ("2026-06-01T23:00:00+00:00", -1.0))
    merged = pipeline.merge_features_into_prices(bars, news, "1d", symbol="AAPL")
    assert merged["news_count"].tolist() == [0, 1]
    assert merged["sentiment_balance"].tolist() == pytest.approx([0.0, 0.5])
    assert merged["close"].tolist() == [1.0, 2.0]


def test_four_hour_bars_do_not_see_the_rest_of_the_day(pipeline):
    bars = _bars(*pd.date_range("2026-05-28", periods=6, freq="4h"))
    news = _news(("2026-05-28T13:00:00+00:00", 1.0))
    assert pipeline.merge_features_into_prices(bars, news, "4h")["news_count"].tolist()[0] == 1          # the leak
    assert _counts(pipeline, bars, news, "4h", "BTCUSDT")[:4] == [0, 0, 0, 1]


@pytest.mark.parametrize("interval, freq", [("1h", "h"), ("1d", "D")])
def test_crypto_result_is_unchanged_for_news_inside_the_frame(pipeline, interval, freq):
    bars = _bars(*pd.date_range("2026-05-24", periods=4, freq=freq))
    step = bars.index[1] - bars.index[0]
    news = _news(*[((bars.index[0] + step * k).tz_localize("UTC"), 0.2 * k) for k in (0, 0.5, 1, 2.25, 3.9)])
    pd.testing.assert_frame_equal(pipeline.merge_features_into_prices(bars, news, interval),
                                  pipeline.merge_features_into_prices(bars, news, interval, symbol="BTCUSDT"))


def test_news_older_than_the_first_bar_is_dropped(pipeline):
    """A deliberate change, crypto included: plain buckets carry such an item onto every bar of the frame."""
    bars, old = _bars("2026-12-28", "2026-12-29"), _news(("2026-12-27T12:00:00+00:00", 1.0))
    assert pipeline.merge_features_into_prices(bars, old, "1d")["news_count"].tolist() == [1, 1]
    assert _counts(pipeline, bars, old, "1d", "BTCUSDT") == [0, 0]


@pytest.mark.parametrize("interval, labels, news_utc", [
    ("1h", [f"2026-12-28 {h}:30" for h in range(14, 21)], "21:10"),        # last bar 15:30-16:00 New York, news 16:10
    ("4h", ["2026-12-28 14:30", "2026-12-28 18:30"], "22:15"),             # last bar 13:30-16:00 New York, news 17:15
])
def test_intraday_stock_bar_ends_at_the_session_close(pipeline, interval, labels, news_utc):
    bars = _bars(*labels, "2026-12-29 14:30")
    after = _counts(pipeline, bars, _news((f"2026-12-28T{news_utc}:00+00:00", 1.0)), interval, "AAPL")
    assert after == [0] * len(labels) + [1]
    before = _counts(pipeline, bars, _news(("2026-12-28T20:59:00+00:00", 1.0)), interval, "AAPL")
    assert before[len(labels) - 1] == 1 and sum(before[:len(labels) - 1]) == 0


def test_after_hours_stock_bar_keeps_its_own_length():
    idx = pd.DatetimeIndex(["2026-12-28 21:00"])                           # 16:00 New York, post-market bar
    assert bar_close_times(idx, "1h", "AAPL")[0] == pd.Timestamp("2026-12-28 22:00")


def test_unknown_session_is_conservative():
    day = pd.DatetimeIndex(["2026-05-28"])
    for symbol in ("7203.T", "^N225", "EURUSD=X", "GC=F"):
        assert bar_close_times(day, "1d", symbol)[0] == day[0]
        assert bar_close_times(day, "1h", symbol)[0] == day[0]
    assert bar_close_times(day, "1d", "BTC-USD")[0] == pd.Timestamp("2026-05-29")
    assert bar_close_times(day, "1wk", "AAPL") is None


def test_no_item_lands_on_a_bar_closed_before_publication(pipeline):
    """Property check over many publish times, through the loader and the feature matrix."""
    bars = pd.DataFrame({c: 1.0 for c in ("Open", "High", "Low", "Close", "Volume")}, index=pd.bdate_range("2026-02-20", periods=30))
    closes = bar_close_times(bars.index, "1d", "AAPL")
    loader = DataLoader.__new__(DataLoader)
    loader._get_historical_data = lambda *a, **k: bars.copy()
    loader.news_pipeline = pipeline
    for t in pd.date_range("2026-02-21", "2026-04-01", freq="37h", tz="UTC"):
        pipeline.fetch_news_dataframe = lambda *_a, _t=t, **_k: _news((_t, 1.0))
        X = build_features(loader.load_data("AAPL", interval="1d"), include_news=True)
        first = X.index.get_loc(X.index[X["news_count"] > 0][0])
        assert closes[first] > t.tz_localize(None)
        assert first == 0 or closes[first - 1] <= t.tz_localize(None)
