"""Load settings.yaml + instruments.yaml + .env into one typed accessor.

Single source of truth for tunables and credentials. Credentials come from the
environment (never YAML); the --live flag selects which key pair to use.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

# Project root = two levels up from this file (src/utils/config.py -> repo root).
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SETTINGS = ROOT / "config" / "settings.yaml"
DEFAULT_INSTRUMENTS = ROOT / "config" / "instruments.yaml"

TESTNET_BASE_URL = "https://testnet.binancefuture.com"
LIVE_BASE_URL = "https://fapi.binance.com"


@dataclass
class Instrument:
    symbol: str
    tier: int = 1


@dataclass
class Config:
    settings: dict[str, Any]
    instruments: list[Instrument]
    majors_for_correlation: list[str]
    api_key: str
    api_secret: str
    base_url: str
    proxy: str | None = None
    live: bool = False
    _root: Path = field(default=ROOT, repr=False)

    # ---- convenience accessors -------------------------------------------
    def get(self, key: str, default: Any = None) -> Any:
        return self.settings.get(key, default)

    def __getitem__(self, key: str) -> Any:
        return self.settings[key]

    @property
    def symbols(self) -> list[str]:
        return [i.symbol for i in self.instruments]

    def tier_of(self, symbol: str) -> int:
        for inst in self.instruments:
            if inst.symbol == symbol:
                return inst.tier
        return 1

    def path(self, key: str) -> Path:
        """Resolve a path-valued setting relative to the project root."""
        return self._root / str(self.settings[key])


def _validate(settings: dict[str, Any]) -> None:
    """Fail fast on the handful of tunables that, if wrong, are dangerous."""
    risk = settings.get("risk_percent", 0)
    cap = settings.get("risk_percent_hard_cap", 2.0)
    if not (0 < risk <= cap):
        raise ValueError(f"risk_percent {risk} must be in (0, {cap}]")
    if not (0 < settings.get("liquidation_buffer_pct", 0) < 1):
        raise ValueError("liquidation_buffer_pct must be in (0, 1)")
    if settings.get("max_leverage", 0) <= 0:
        raise ValueError("max_leverage must be positive")
    if not (0 <= settings.get("min_confidence", -1) <= 100):
        raise ValueError("min_confidence must be 0–100")


def load_config(
    live: bool = False,
    settings_path: Path | str = DEFAULT_SETTINGS,
    instruments_path: Path | str = DEFAULT_INSTRUMENTS,
    env_path: Path | str | None = None,
) -> Config:
    """Load all configuration. `live=True` selects live credentials + base URL."""
    load_dotenv(env_path or ROOT / ".env")

    with open(settings_path) as f:
        settings = yaml.safe_load(f) or {}
    _validate(settings)

    with open(instruments_path) as f:
        inst_raw = yaml.safe_load(f) or {}
    instruments = [
        Instrument(symbol=i["symbol"], tier=int(i.get("tier", 1)))
        for i in inst_raw.get("instruments", [])
    ]
    majors = inst_raw.get("majors_for_correlation", [])

    if live:
        api_key = os.getenv("BINANCE_API_KEY", "")
        api_secret = os.getenv("BINANCE_API_SECRET", "")
        base_url = LIVE_BASE_URL
    else:
        api_key = os.getenv("BINANCE_TESTNET_API_KEY", "")
        api_secret = os.getenv("BINANCE_TESTNET_API_SECRET", "")
        base_url = TESTNET_BASE_URL

    proxy = os.getenv("BINANCE_PROXY", "").strip() or None

    return Config(
        settings=settings,
        instruments=instruments,
        majors_for_correlation=majors,
        api_key=api_key,
        api_secret=api_secret,
        base_url=base_url,
        proxy=proxy,
        live=live,
    )
