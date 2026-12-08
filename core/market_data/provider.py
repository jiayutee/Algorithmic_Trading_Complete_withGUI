"""The provider contract. A provider answers for some asset kinds, at some native intervals, and may raise on failure:
the registry turns exceptions, empty answers and stale quotes into fallbacks, so providers stay small."""
from __future__ import annotations

from typing import FrozenSet, Optional

import pandas as pd

from core.market_data.models import Quote


class MarketDataProvider:
    name: str = "base"
    kinds: FrozenSet[str] = frozenset()          # subset of core.instruments kinds: crypto stock etf index future fx
    native_intervals: FrozenSet[str] = frozenset()
    index_tz: str = "UTC"
    delayed_kinds: FrozenSet[str] = frozenset()  # kinds this source serves delayed

    def supports(self, kind: str) -> bool:
        return kind in self.kinds

    def is_delayed(self, kind: str) -> bool:
        return kind in self.delayed_kinds

    def get_bars(self, symbol: str, interval: str, days: float) -> pd.DataFrame:
        """OHLCV for the last ``days`` days at a NATIVE ``interval``, oldest first. May raise; may be empty."""
        raise NotImplementedError

    def get_quote(self, symbol: str) -> Optional[Quote]:
        """Latest price, or None if the provider has none. May raise."""
        raise NotImplementedError
