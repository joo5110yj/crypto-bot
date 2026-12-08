"""Measure REAL order-book slippage for the listing-short, retrospectively.

The deciding number: shorting at the day-1 close means SELLING into the bid book
(and later BUYING to cover). data.binance.vision bookDepth gives cumulative notional
within +-1..5% of mid at ~2-3 min snapshots. We walk that real book for a target
order size at the day-1-close moment (entry, sell -> bids) and at cover (buy -> asks),
and compute the VWAP slippage per side — vs the 0.5%/side the backtest assumed.

If real slippage ~0.5%/side on the liquid subset -> the edge holds live.
If 1%+ -> the +1.4-2.5% per-trade edge is marginal. Analysis only.
"""
from __future__ import annotations

import io
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.listing_strategy import load, D  # noqa: E402

CACHE = Path("data_cache/bookdepth")
BASE = "https://data.binance.vision/data/futures/um/daily/bookDepth"
SIZES = (10_000.0, 50_000.0, 100_000.0)      # target short notional ($)
N_HOLD = 3
MIN_VOL = 5_000_000.0
SAMPLE = 70                                   # cap fetch


def fetch_bookdepth(sym, date):
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{sym}_{date}.parquet"
    if f.exists():
        try:
            return pd.read_parquet(f)
        except Exception:  # noqa: BLE001
            pass
    url = f"{BASE}/{sym}/{sym}-bookDepth-{date}.zip"
    try:
        r = requests.get(url, timeout=30)
        if r.status_code != 200:
            return None
        zf = zipfile.ZipFile(io.BytesIO(r.content))
        df = pd.read_csv(io.StringIO(zf.read(zf.namelist()[0]).decode()))
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df.to_parquet(f, index=False)
        return df
    except Exception:  # noqa: BLE001
        return None


def vwap_slippage(snap, side, target):
    """VWAP % slippage to fill `target` notional. side='bid' (short entry, sell into
    -% levels) or 'ask' (cover, buy into +% levels). snap: rows for one timestamp."""
    sgn = -1 if side == "bid" else 1
    rows = snap[np.sign(snap["percentage"]) == sgn].copy()
    rows["absp"] = rows["percentage"].abs()
    rows = rows.sort_values("absp")                 # 1%,2%,..5% (cumulative notional)
    prev_n, cost, filled = 0.0, 0.0, 0.0
    for _, r in rows.iterrows():
        band_notional = r["notional"] - prev_n      # liquidity in (prev,p] band
        band_mid = r["absp"] - 0.5                   # avg slippage in this 1% band
        take = min(band_notional, target - filled)
        if take <= 0:
            break
        cost += take * band_mid
        filled += take
        prev_n = r["notional"]
        if filled >= target:
            break
    if filled <= 0:
        return np.nan
    if filled < target:                              # ran out of book within 5% -> penalize
        cost += (target - filled) * 6.0
        filled = target
    return cost / filled                             # % slippage (VWAP)


def nearest_snapshot(df, ts):
    if df is None or df.empty:
        return None
    uts = df["timestamp"].drop_duplicates().reset_index(drop=True)
    target = pd.Timestamp(ts)
    if target.tzinfo is None:
        target = target.tz_localize("UTC")
    best = uts.iloc[(uts - target).abs().values.argmin()]
    return df[df["timestamp"] == best]


def main() -> int:
    L = [r for r in load() if r["year"] >= 2025 and np.nansum(r["v"][:D]) >= MIN_VOL]
    L = L[:SAMPLE]
    print(f"Measuring real book slippage on {len(L)} recent (2025-26) liquid listings "
          f"(>${MIN_VOL:,.0f} day-1 vol)\n")

    def measure(r):
        eb = D - 1
        entry_ts = r["t"][eb]
        cover_ts = r["t"][min(eb + N_HOLD * D, r["n"] - 1)]
        e_df = fetch_bookdepth(r["sym"], str(entry_ts.date()))
        c_df = fetch_bookdepth(r["sym"], str(cover_ts.date()))
        e_snap = nearest_snapshot(e_df, entry_ts)
        c_snap = nearest_snapshot(c_df, cover_ts)
        out = {"sym": r["sym"]}
        for sz in SIZES:
            out[f"e{int(sz)}"] = vwap_slippage(e_snap, "bid", sz) if e_snap is not None else np.nan
            out[f"c{int(sz)}"] = vwap_slippage(c_snap, "ask", sz) if c_snap is not None else np.nan
        return out

    with ThreadPoolExecutor(max_workers=8) as ex:
        recs = [m for m in ex.map(measure, L)]
    df = pd.DataFrame(recs)
    cov = df[f"e{int(SIZES[0])}"].notna().mean()
    print(f"bookDepth coverage at entry: {cov:.0%} of sampled listings\n")

    print(f"{'order size':<12}{'ENTRY slip (sell)':>22}{'COVER slip (buy)':>20}{'round-trip':>12}")
    print(f"{'':12}{'median   mean   p90':>22}{'median  mean':>20}")
    print("-" * 68)
    for sz in SIZES:
        e = df[f"e{int(sz)}"].dropna(); c = df[f"c{int(sz)}"].dropna()
        rt = (e.median() + c.median())
        print(f"${int(sz):>10,}{e.median():>8.2f}%{e.mean():>7.2f}%{e.quantile(.9):>6.2f}%"
              f"{c.median():>9.2f}%{c.mean():>7.2f}%{rt:>10.2f}%")

    # recompute net edge with REAL round-trip slippage at $50k
    e = df["e50000"].dropna(); c = df["c50000"].dropna()
    real_rt = (e.median() + c.median()) / 100.0
    print(f"\nReal round-trip slippage @ $50k (median): {real_rt*100:.2f}%  "
          f"(backtest assumed 1.00% = 0.5%x2)")
    print(f"Backtest gross edge (N=3, recent) ~ +2.4% mean (pre-slippage was net of 1%).")
    gross_recent = 0.024 + 0.01            # add back the assumed 1% to get ~gross
    print(f"  => real net edge @ $50k ~ {(gross_recent - real_rt)*100:+.2f}% mean/trade "
          f"({'PASS' if gross_recent - real_rt > 0 else 'FAIL'} vs 0)")
    print("\nGATE: real slippage ~0.5%/side (round-trip ~1%) -> edge holds; 1.5%+/side -> marginal.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
