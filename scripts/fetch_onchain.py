"""Fetch free on-chain daily series from DefiLlama (no API key).

Stablecoin supply (USDT/USDC + total) as a buying-power proxy, and chain TVL
(ETH/SOL) as a capital-flow proxy. Multi-year daily history. Output:
data_cache/onchain/onchain_daily.parquet indexed by UTC date.

SCOPE NOTE: exchange net-flow / reserves / whale transfers are NOT here — they
are paywalled (CryptoQuant/Glassnode). This is the free subset only.

Usage:  python scripts/fetch_onchain.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.logger import get_logger, setup_logging  # noqa: E402

OUT = Path("data_cache/onchain")
SB = "https://stablecoins.llama.fi"
TVL = "https://api.llama.fi/v2/historicalChainTvl"


def _series_from(records, date_key, value_fn, name) -> pd.Series:
    rows = {}
    for r in records:
        try:
            d = pd.to_datetime(int(r[date_key]), unit="s", utc=True).normalize()
            rows[d] = float(value_fn(r))
        except (KeyError, TypeError, ValueError):
            continue
    return pd.Series(rows, name=name).sort_index()


def fetch_stablecoin(sid, name) -> pd.Series:
    js = requests.get(f"{SB}/stablecoin/{sid}", timeout=30).json()
    return _series_from(js.get("tokens", []), "date",
                        lambda r: r["circulating"]["peggedUSD"], name)


def fetch_total_stbl() -> pd.Series:
    js = requests.get(f"{SB}/stablecoincharts/all", timeout=30).json()
    return _series_from(js, "date", lambda r: r["totalCirculating"]["peggedUSD"], "total_stbl")


def fetch_tvl(chain, name) -> pd.Series:
    js = requests.get(f"{TVL}/{chain}", timeout=30).json()
    return _series_from(js, "date", lambda r: r["tvl"], name)


def main() -> int:
    setup_logging("INFO")
    log = get_logger("fetch_onchain")
    OUT.mkdir(parents=True, exist_ok=True)
    series = {
        "usdt_supply": fetch_stablecoin(1, "usdt_supply"),
        "usdc_supply": fetch_stablecoin(2, "usdc_supply"),
        "total_stbl": fetch_total_stbl(),
        "eth_tvl": fetch_tvl("Ethereum", "eth_tvl"),
        "sol_tvl": fetch_tvl("Solana", "sol_tvl"),
    }
    df = pd.concat(series.values(), axis=1).sort_index()
    df.index.name = "date"
    df.to_parquet(OUT / "onchain_daily.parquet")
    for k, s in series.items():
        log.info("%s: %d pts %s -> %s", k, s.notna().sum(),
                 s.dropna().index.min().date(), s.dropna().index.max().date())
    print(f"Done -> {OUT}/onchain_daily.parquet  ({len(df)} daily rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
