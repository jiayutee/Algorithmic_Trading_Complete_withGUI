"""Plain data records shared by every provider. Prices are floats; times are UTC epoch milliseconds."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import pandas as pd

OHLCV = ["Open", "High", "Low", "Close", "Volume"]


@dataclass
class Bar:
    t_ms: int            # bar OPEN time, UTC epoch ms
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0


@dataclass
class Quote:
    symbol: str
    price: float
    ts_ms: int                     # when the price was true at the source (UTC epoch ms), not when we fetched it
    source: str
    delayed: bool = False          # the source itself says/knows it is delayed (e.g. Yahoo futures)

    def age_s(self, now: Optional[float] = None) -> float:
        now = time.time() if now is None else now
        return max(0.0, now - self.ts_ms / 1000.0)


Attempt = Tuple[str, str]          # (provider name, outcome: ok | empty | stale | skipped (circuit open) | unsupported | error:<Type>)


@dataclass
class BarsResult:
    symbol: str
    interval: str
    df: pd.DataFrame                       # Open/High/Low/Close/Volume, DatetimeIndex; empty if every provider failed
    source: str = ""                       # provider that answered ("" if none)
    native_interval: str = ""              # interval actually fetched (differs when resampled)
    delayed: bool = False
    index_tz: str = "UTC"                  # "UTC" or "exchange-local" (Yahoo frames keep today's app convention)
    attempts: List[Attempt] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.df is not None and not self.df.empty

    @property
    def fallback_used(self) -> bool:
        return self.ok and bool(self.attempts) and self.attempts[0][0] != self.source


@dataclass
class QuoteResult:
    symbol: str
    quote: Optional[Quote] = None
    stale: bool = False                    # True when only stale answers were available (freshest one is returned)
    attempts: List[Attempt] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.quote is not None

    @property
    def source(self) -> str:
        return self.quote.source if self.quote else ""


def empty_frame() -> pd.DataFrame:
    df = pd.DataFrame(columns=OHLCV, dtype=float)
    df.index = pd.DatetimeIndex([], name="Datetime")
    return df
