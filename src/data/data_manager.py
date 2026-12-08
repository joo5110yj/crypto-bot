"""OHLCV fetch + cache across timeframes.

Keeps a per-(symbol, timeframe) DataFrame in memory, persisted to parquet so
restarts are fast. Updates are incremental: we only fetch candles newer than
what we already hold. Closed candles only — the still-forming last candle from
the API is dropped so indicators never see a half-baked bar.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from ..utils.logger import get_logger
from .binance_client import BinanceClient

log = get_logger("data_manager")

KLINE_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_volume", "trades",
    "taker_buy_base", "taker_buy_quote", "ignore",
]
NUMERIC = ["open", "high", "low", "close", "volume", "quote_volume", "trades"]

# Minutes per interval, for incremental fetch math.
INTERVAL_MINUTES = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "4h": 240, "1d": 1440}


class DataManager:
    def __init__(self, client: BinanceClient, timeframes: list[str],
                 cache_dir: str | Path = "data_cache", max_candles: int = 1000):
        self.client = client
        self.timeframes = timeframes
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_candles = max_candles
        self._frames: dict[tuple[str, str], pd.DataFrame] = {}

    # ------------------------------------------------------------------ #
    def _cache_path(self, symbol: str, tf: str) -> Path:
        return self.cache_dir / f"{symbol}_{tf}.parquet"

    @staticmethod
    def _to_frame(raw: list) -> pd.DataFrame:
        if not raw:
            return pd.DataFrame(columns=KLINE_COLUMNS)
        df = pd.DataFrame(raw, columns=KLINE_COLUMNS)
        for col in NUMERIC:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
        df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
        return df[["open_time", "open", "high", "low", "close", "volume",
                   "close_time", "quote_volume", "trades"]]

    @staticmethod
    def _drop_forming_candle(df: pd.DataFrame) -> pd.DataFrame:
        """Drop the final candle if it hasn't closed yet (close_time in future)."""
        if df.empty:
            return df
        now = pd.Timestamp.now(tz="UTC")
        if df.iloc[-1]["close_time"] > now:
            return df.iloc[:-1]
        return df

    @staticmethod
    def _clean(df: pd.DataFrame) -> pd.DataFrame:
        """Drop duplicate timestamps, sort, reset index. Surfaces gaps via logging."""
        if df.empty:
            return df
        df = df.drop_duplicates(subset="open_time", keep="last")
        df = df.sort_values("open_time").reset_index(drop=True)
        return df

    # ------------------------------------------------------------------ #
    def load_cache(self, symbol: str, tf: str) -> Optional[pd.DataFrame]:
        path = self._cache_path(symbol, tf)
        if path.exists():
            try:
                df = pd.read_parquet(path)
                self._frames[(symbol, tf)] = df
                return df
            except Exception as exc:  # corrupt cache -> refetch
                log.warning("Failed to read cache %s: %s", path, exc)
        return None

    def _persist(self, symbol: str, tf: str, df: pd.DataFrame) -> None:
        try:
            df.to_parquet(self._cache_path(symbol, tf), index=False)
        except Exception as exc:
            log.warning("Failed to persist cache for %s %s: %s", symbol, tf, exc)

    def update(self, symbol: str, tf: str) -> pd.DataFrame:
        """Bring (symbol, tf) up to date, fetching only missing candles."""
        existing = self._frames.get((symbol, tf))
        if existing is None:
            existing = self.load_cache(symbol, tf)

        start_time = None
        if existing is not None and not existing.empty:
            last_open = existing.iloc[-1]["open_time"]
            minutes = INTERVAL_MINUTES.get(tf, 60)
            start_time = int(last_open.value // 1_000_000) + minutes * 60_000

        raw = self.client.get_klines(symbol, tf, limit=self.max_candles, start_time=start_time)
        fresh = self._drop_forming_candle(self._to_frame(raw))

        if existing is not None and not existing.empty:
            combined = pd.concat([existing, fresh], ignore_index=True)
        else:
            combined = fresh

        combined = self._clean(combined)
        if len(combined) > self.max_candles:
            combined = combined.iloc[-self.max_candles:].reset_index(drop=True)

        self._frames[(symbol, tf)] = combined
        self._persist(symbol, tf, combined)
        self._check_gaps(symbol, tf, combined)
        return combined

    def _check_gaps(self, symbol: str, tf: str, df: pd.DataFrame) -> None:
        if len(df) < 2:
            return
        minutes = INTERVAL_MINUTES.get(tf, 60)
        deltas = df["open_time"].diff().dropna()
        expected = pd.Timedelta(minutes=minutes)
        gaps = (deltas > expected * 1.5).sum()
        if gaps:
            log.warning("%s %s: %d gap(s) detected in candle series", symbol, tf, gaps)

    def update_all(self, symbol: str) -> dict[str, pd.DataFrame]:
        return {tf: self.update(symbol, tf) for tf in self.timeframes}

    def get(self, symbol: str, tf: str) -> pd.DataFrame:
        df = self._frames.get((symbol, tf))
        if df is None:
            df = self.update(symbol, tf)
        return df

    def get_latest_snapshot(self, symbol: str) -> dict[str, pd.DataFrame]:
        """All configured timeframes for a symbol at once (analysis entry point)."""
        return {tf: self.get(symbol, tf) for tf in self.timeframes}

    def fetch_history(self, symbol: str, tf: str, start_ms: int,
                      end_ms: Optional[int] = None) -> pd.DataFrame:
        """Fetch a long history by paging forward (klines cap at 1000/request).

        Used by the backtester to pull >= 6 months. Does not touch the live cache.
        """
        all_rows: list = []
        cursor = start_ms
        end_ms = end_ms or int(pd.Timestamp.now(tz="UTC").value // 1_000_000)
        step_ms = INTERVAL_MINUTES.get(tf, 60) * 60_000
        while cursor < end_ms:
            batch = self.client.get_klines(symbol, tf, limit=1000,
                                           start_time=cursor, end_time=end_ms)
            if not batch:
                break
            all_rows.extend(batch)
            last_open = batch[-1][0]
            nxt = last_open + step_ms
            if nxt <= cursor:        # no progress — avoid infinite loop
                break
            cursor = nxt
            if len(batch) < 1000:    # reached the end of available data
                break
        df = self._drop_forming_candle(self._to_frame(all_rows))
        return self._clean(df)
