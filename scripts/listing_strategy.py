"""STEP 2 — short fresh listings after day-1 close, net of slippage + squeeze-stops.

Event-driven: each fresh listing is one trade. Short the day-1 close, cover after N
days OR on a squeeze-stop (hard buy-stop at +X% adverse, since fresh listings can
rip 2-5x and a naked short loses >100% on one). Per-year is inherently OOS (each
year's listings are different events). Honest modeling:
  * AGGRESSIVE slippage 0.5-1.0%/side (thin listings), fees both sides
  * perps: short = margin, NO borrow -> shortable; liquidity (day-1 $vol) is the
    real constraint -> filter to tradeable names
  * squeeze-stop intrabar (bar high), gap-through fills at the open

GATE (recent-regime primary): net-positive 2025-26 after slippage+stops+liquidity,
Sharpe>0.8 on the tradeable subset, squeeze tail demonstrably capped.
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

FULL = Path("data_cache/vision_full")
D = 6                       # 4h bars/day
NBARS = 14 * D
MIN_BARS = 8 * D
BOUNDARY = pd.Timestamp("2020-02-01", tz="UTC")
FEE = 0.0004
PPY_4H = 6 * 365


def load():
    out = []
    for p in sorted(FULL.glob("*_4h.parquet")):
        df = pd.read_parquet(p).sort_values("open_time").reset_index(drop=True)
        if len(df) < MIN_BARS:
            continue
        listing = pd.Timestamp(df["open_time"].iloc[0])
        if listing.tzinfo is None:
            listing = listing.tz_localize("UTC")
        if listing < BOUNDARY:
            continue
        n = min(NBARS, len(df))
        out.append(dict(
            sym=p.name.split("_")[0], year=listing.year,
            o=df["open"].to_numpy(float)[:n], c=df["close"].to_numpy(float)[:n],
            h=df["high"].to_numpy(float)[:n], l=df["low"].to_numpy(float)[:n],
            v=(df["quote_volume"] if "quote_volume" in df else df["volume"]).to_numpy(float)[:n],
            t=pd.to_datetime(df["close_time"].to_numpy()[:n], utc=True), n=n))
    return out


def trade(r, N, stop_x, slip):
    """One short trade. Returns (net_return, gross, stopped, day1_vol, exit_idx) or None."""
    eb = D - 1
    xb = eb + N * D
    if r["n"] <= xb:
        return None
    entry = r["c"][eb]
    if not (entry > 0):
        return None
    sp = entry * (1 + stop_x) if stop_x else np.inf
    exit_fill, stopped, xi = r["c"][xb], False, xb
    for u in range(eb + 1, xb + 1):
        if r["h"][u] >= sp:                                  # squeeze-stop hit (intrabar)
            exit_fill = max(sp, r["o"][u]) if r["o"][u] > sp else sp   # gap up -> open
            stopped, xi = True, u
            break
    gross = (entry - exit_fill) / entry                      # short P&L (profit if price fell)
    net = gross - 2 * slip - 2 * FEE                         # entry+exit slippage & fees
    return net, gross, stopped, float(np.nansum(r["v"][:D])), xi


def portfolio_sharpe(recs, listings, N, stop_x, slip, min_vol):
    """Equal-weight all concurrently-active listing-shorts, marked at 4h -> Sharpe/DD."""
    bar_ret = defaultdict(list)
    for r in listings:
        tr = trade(r, N, stop_x, slip)
        if tr is None or tr[3] < min_vol:
            continue
        eb = D - 1
        _, _, _, _, xi = tr
        entry = r["c"][eb]
        sp = entry * (1 + stop_x) if stop_x else np.inf
        for u in range(eb + 1, xi + 1):
            sr = -(r["c"][u] / r["c"][u - 1] - 1.0)          # short bar return
            if u == eb + 1:
                sr -= slip + FEE                              # entry cost
            if u == xi:
                sr -= slip + FEE                              # exit cost
                if r["h"][u] >= sp:                           # capped on stop bar
                    sr = -(min(max(sp, r["o"][u]), r["h"][u]) / r["c"][u - 1] - 1.0) - slip - FEE
            bar_ret[r["t"][u]].append(sr)
    if not bar_ret:
        return 0.0, 0.0, np.array([]), np.array([])
    times = np.array(sorted(bar_ret))
    pr = np.array([np.mean(bar_ret[t]) for t in times])      # equal-weight active
    sharpe = float(pr.mean() / pr.std() * np.sqrt(PPY_4H)) if pr.std() > 0 else 0.0
    eq = np.cumprod(1 + pr); dd = float(((np.maximum.accumulate(eq) - eq) / np.maximum.accumulate(eq)).max())
    return sharpe, dd, times, pr


def main() -> int:
    print("Loading fresh listings ...")
    L = load()
    print(f"  {len(L)} fresh listings\n")

    # ---- STOP TRADEOFF (N=3, slip 0.5%, min day-1 $vol 1M) ----
    N, slip, minv = 3, 0.005, 1_000_000.0
    print(f"STOP TRADEOFF — short day-1 close, cover {N}d, slip {slip:.1%}/side, day1$vol>{minv:,.0f}")
    print(f"  {'stop':<8}{'mean':>8}{'median':>8}{'%win':>7}{'%stop':>7}{'maxLoss':>9}{'25-26 mean':>12}")
    for sx in (None, 0.50, 0.30, 0.20):
        rows = [trade(r, N, sx, slip) for r in L]
        rows = [(x, r) for x, r in zip(rows, L) if x is not None and x[3] >= minv]
        nets = np.array([x[0] for x, _ in rows])
        rec = np.array([x[0] for x, r in rows if r["year"] >= 2025])
        lbl = "none" if sx is None else f"+{sx:.0%}"
        print(f"  {lbl:<8}{nets.mean():>+7.1%}{np.median(nets):>+7.1%}{(nets>0).mean()*100:>6.0f}%"
              f"{np.mean([x[2] for x,_ in rows])*100:>6.0f}%{nets.min():>+8.0%}{rec.mean()*100:>+11.1f}%")

    # ---- PER-YEAR (chosen: stop +30%, N=3, slip 0.5%, vol>1M) ----
    sx = 0.30
    print(f"\nPER-YEAR net (stop +{sx:.0%}, cover {N}d, slip {slip:.1%}, day1$vol>{minv:,.0f}):")
    print(f"  {'year':<6}{'n':>5}{'mean':>9}{'median':>9}{'%win':>7}{'maxLoss':>9}")
    by_year = defaultdict(list)
    for r in L:
        x = trade(r, N, sx, slip)
        if x is not None and x[3] >= minv:
            by_year[r["year"]].append(x[0])
    for y in sorted(by_year):
        a = np.array(by_year[y])
        print(f"  {y:<6}{len(a):>5}{a.mean():>+8.1%}{np.median(a):>+8.1%}{(a>0).mean()*100:>6.0f}%{a.min():>+8.0%}")

    # ---- LIQUIDITY FILTER sweep + portfolio Sharpe ----
    print(f"\nLIQUIDITY FILTER + PORTFOLIO (stop +{sx:.0%}, cover {N}d, slip {slip:.1%}):")
    print(f"  {'min day1 $vol':<16}{'n':>5}{'mean':>8}{'Sharpe':>8}{'maxDD':>8}{'25-26 mean':>12}{'25-26 Sh':>10}")
    for mv in (0.0, 1_000_000.0, 5_000_000.0):
        rows = [(trade(r, N, sx, slip), r) for r in L]
        rows = [(x, r) for x, r in rows if x is not None and x[3] >= mv]
        nets = np.array([x[0] for x, _ in rows])
        rec = np.array([x[0] for x, r in rows if r["year"] >= 2025])
        sh, dd, _, _ = portfolio_sharpe(L, L, N, sx, slip, mv)
        # recent-only portfolio
        Lrec = [r for r in L if r["year"] >= 2025]
        shr, _, _, _ = portfolio_sharpe(Lrec, Lrec, N, sx, slip, mv)
        print(f"  >{mv:>13,.0f}{len(nets):>5}{nets.mean():>+7.1%}{sh:>8.2f}{dd:>8.1%}"
              f"{rec.mean()*100:>+11.1f}%{shr:>10.2f}")

    # ---- slippage stress at 1.0%/side ----
    print(f"\nSLIPPAGE STRESS (stop +{sx:.0%}, cover {N}d, day1$vol>1M):")
    for sl in (0.005, 0.010):
        rows = [(trade(r, N, sx, sl), r) for r in L]
        rows = [(x, r) for x, r in rows if x is not None and x[3] >= minv]
        nets = np.array([x[0] for x, _ in rows])
        rec = np.array([x[0] for x, r in rows if r["year"] >= 2025])
        sh, _, _, _ = portfolio_sharpe(L, L, N, sx, sl, minv)
        print(f"  slip {sl:.1%}/side: full mean {nets.mean():+.1%} Sharpe {sh:.2f} | "
              f"2025-26 mean {rec.mean()*100:+.1f}%")
    print("\nGATE: 2025-26 net>0 after slippage+stops+liquidity, Sharpe>0.8, max single-trade loss bounded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
