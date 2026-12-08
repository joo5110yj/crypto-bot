"""Shared typed dataclasses — the common interface every module is built against.

Defined first (Phase 1) so the parallel Phase-2 agents (indicators, regime,
trend/meanrev modules, signal generator) all speak the same language.

Validation lives in __post_init__ because these objects cross module boundaries.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class Direction(str, Enum):
    """Trade / position side."""
    LONG = "LONG"
    SHORT = "SHORT"

    @property
    def opposite(self) -> "Direction":
        return Direction.SHORT if self is Direction.LONG else Direction.LONG

    @property
    def sign(self) -> int:
        """+1 for LONG, -1 for SHORT — handy for PnL / distance math."""
        return 1 if self is Direction.LONG else -1


class Regime(str, Enum):
    """Detected market regime. Bot only trades TRENDING (trend module) and
    RANGING (mean-reversion module); it sits out CHAOTIC entirely."""
    TRENDING = "TRENDING"
    RANGING = "RANGING"
    CHAOTIC = "CHAOTIC"


class OrderStatus(str, Enum):
    FILLED = "FILLED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    NEW = "NEW"
    REJECTED = "REJECTED"
    CANCELED = "CANCELED"
    EXPIRED = "EXPIRED"


def _now_ms() -> int:
    return int(time.time() * 1000)


@dataclass
class TradeSignal:
    """A proposed trade emitted by the signal generator.

    Trend signals carry tp=None and trailing_flag=True (winners run).
    Mean-reversion signals carry an explicit tp (midline) and trailing_flag=False.
    """
    symbol: str
    direction: Direction
    entry: float
    stop: float
    confidence: float                       # 0–100
    trailing_flag: bool = False
    tp: Optional[float] = None              # None for trend trades (no fixed TP)
    reasons: list[str] = field(default_factory=list)
    regime: Optional[Regime] = None         # regime that produced this signal
    tier: int = 1                           # liquidity tier (affects sizing)
    timestamp: int = field(default_factory=_now_ms)

    def __post_init__(self) -> None:
        if isinstance(self.direction, str):
            self.direction = Direction(self.direction)
        if self.regime is not None and isinstance(self.regime, str):
            self.regime = Regime(self.regime)
        if self.entry <= 0 or self.stop <= 0:
            raise ValueError(f"entry/stop must be positive: entry={self.entry} stop={self.stop}")
        if not (0 <= self.confidence <= 100):
            raise ValueError(f"confidence must be 0–100, got {self.confidence}")
        # Stop must be on the losing side of entry for the given direction.
        if self.direction is Direction.LONG and self.stop >= self.entry:
            raise ValueError(f"LONG stop {self.stop} must be below entry {self.entry}")
        if self.direction is Direction.SHORT and self.stop <= self.entry:
            raise ValueError(f"SHORT stop {self.stop} must be above entry {self.entry}")
        if self.tp is not None and self.tp <= 0:
            raise ValueError(f"tp must be positive when set, got {self.tp}")

    @property
    def risk_per_unit(self) -> float:
        """Absolute price distance from entry to stop (the 1R denominator)."""
        return abs(self.entry - self.stop)


@dataclass
class RegimeState:
    """Output of the regime detector for one symbol/timeframe."""
    regime: Regime
    strength: float                         # 0–100
    since_n_candles: int = 0                # how long we've been in this regime
    timestamp: int = field(default_factory=_now_ms)

    def __post_init__(self) -> None:
        if isinstance(self.regime, str):
            self.regime = Regime(self.regime)
        if not (0 <= self.strength <= 100):
            raise ValueError(f"strength must be 0–100, got {self.strength}")
        if self.since_n_candles < 0:
            raise ValueError("since_n_candles cannot be negative")

    @property
    def is_tradeable(self) -> bool:
        return self.regime in (Regime.TRENDING, Regime.RANGING)


@dataclass
class OrderResult:
    """Result of submitting an order to the exchange."""
    order_id: str
    symbol: str
    status: OrderStatus
    fill_price: float = 0.0
    qty: float = 0.0
    fees: float = 0.0
    error: Optional[str] = None             # populated when status == REJECTED
    timestamp: int = field(default_factory=_now_ms)

    def __post_init__(self) -> None:
        if isinstance(self.status, str):
            self.status = OrderStatus(self.status)

    @property
    def is_filled(self) -> bool:
        return self.status is OrderStatus.FILLED

    @property
    def is_rejected(self) -> bool:
        return self.status is OrderStatus.REJECTED


@dataclass
class PositionState:
    """Live state of an open position. MFE/MAE track best/worst excursion in
    price terms so the exit manager can reason about trailing and partials."""
    symbol: str
    side: Direction
    entry: float
    qty: float
    liquidation_price: float = 0.0
    unrealized_pnl: float = 0.0
    accrued_funding: float = 0.0
    mark_price: float = 0.0
    mfe: float = 0.0                        # max favorable excursion (price)
    mae: float = 0.0                        # max adverse excursion (price)
    stop_price: float = 0.0                 # current protective stop on exchange
    opened_at: int = field(default_factory=_now_ms)

    def __post_init__(self) -> None:
        if isinstance(self.side, str):
            self.side = Direction(self.side)
        if self.entry <= 0:
            raise ValueError(f"entry must be positive, got {self.entry}")

    @property
    def notional(self) -> float:
        return abs(self.qty) * (self.mark_price or self.entry)

    def liquidation_distance_pct(self, price: Optional[float] = None) -> float:
        """Fraction of price between current mark and liquidation. Larger = safer."""
        ref = price or self.mark_price or self.entry
        if ref <= 0 or self.liquidation_price <= 0:
            return 0.0
        return abs(ref - self.liquidation_price) / ref
