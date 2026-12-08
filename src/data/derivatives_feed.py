"""Funding rate, open interest, and basis — futures-native signals.

These are first-class inputs to the strategy: crowded funding shrinks/blocks
trades on the crowded side, and OI direction confirms whether price moves are
backed by fresh positioning.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..utils.logger import get_logger
from .binance_client import BinanceClient

log = get_logger("derivatives_feed")


@dataclass
class FundingInfo:
    symbol: str
    rate: float                 # current funding rate (per 8h interval)
    next_funding_time: int      # ms epoch
    mark_price: float
    last_price: float

    @property
    def basis(self) -> float:
        """Mark vs last as a fraction. Positive = mark above last."""
        if self.last_price <= 0:
            return 0.0
        return (self.mark_price - self.last_price) / self.last_price


@dataclass
class OISignal:
    symbol: str
    open_interest: float
    bias: str                   # "long_buildup" | "short_buildup" | "neutral"
    note: str = ""


class DerivativesFeed:
    def __init__(self, client: BinanceClient,
                 funding_expensive_threshold: float = 0.0005):
        self.client = client
        self.funding_expensive_threshold = funding_expensive_threshold
        self._oi_history: dict[str, float] = {}  # last seen OI per symbol

    # ------------------------------------------------------------------ #
    def get_funding(self, symbol: str) -> FundingInfo:
        data = self.client.get_mark_price(symbol)
        if isinstance(data, list):  # defensive: premiumIndex with no symbol returns a list
            data = data[0]
        return FundingInfo(
            symbol=symbol,
            rate=float(data.get("lastFundingRate", 0.0)),
            next_funding_time=int(data.get("nextFundingTime", 0)),
            mark_price=float(data.get("markPrice", 0.0)),
            last_price=float(data.get("indexPrice", data.get("markPrice", 0.0))),
        )

    def funding_history(self, symbol: str, limit: int = 30) -> list[float]:
        rows = self.client.get_funding_rate(symbol, limit=limit)
        return [float(r.get("fundingRate", 0.0)) for r in rows]

    def is_funding_expensive(self, symbol: str,
                             threshold: Optional[float] = None) -> tuple[bool, float]:
        """True when the magnitude of funding exceeds threshold (crowded side).
        Returns (flag, signed_rate). Positive rate = crowded longs paying shorts."""
        threshold = self.funding_expensive_threshold if threshold is None else threshold
        rate = self.get_funding(symbol).rate
        return abs(rate) >= threshold, rate

    # ------------------------------------------------------------------ #
    def get_open_interest(self, symbol: str) -> float:
        data = self.client.get_open_interest(symbol)
        return float(data.get("openInterest", 0.0))

    def oi_signal(self, symbol: str, price_rising: Optional[bool] = None) -> OISignal:
        """Classify open-interest direction. If price direction is supplied, combine:
        rising OI + rising price = longs piling in; rising OI + falling price = shorts.
        Without a stored prior OI sample this returns neutral (needs two reads)."""
        current = self.get_open_interest(symbol)
        prior = self._oi_history.get(symbol)
        self._oi_history[symbol] = current

        if prior is None or prior == 0:
            return OISignal(symbol, current, "neutral", "no prior OI sample")

        oi_rising = current > prior
        if price_rising is None:
            bias = "neutral"
            note = f"OI {'rising' if oi_rising else 'falling'}, price dir unknown"
        elif oi_rising and price_rising:
            bias, note = "long_buildup", "rising OI + rising price"
        elif oi_rising and not price_rising:
            bias, note = "short_buildup", "rising OI + falling price"
        else:
            bias, note = "neutral", "OI falling (positions closing)"
        return OISignal(symbol, current, bias, note)

    # ------------------------------------------------------------------ #
    def projected_funding_cost(self, symbol: str, notional: float,
                               hours_held: float) -> float:
        """Estimate funding paid/received over a holding period, in quote currency.
        Assumes current rate persists across each 8h interval."""
        rate = self.get_funding(symbol).rate
        intervals = hours_held / 8.0
        return abs(rate) * notional * intervals
