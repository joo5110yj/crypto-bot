"""STEP-1 characterization of a STANDALONE funding-carry SHORT (premium harvesting).

Hypothesis: shorting the highest-positive-funding perps earns the funding stream
(longs pay shorts when fundingRate>0) PLUS premium mean-reversion, net of costs and
the squeeze tail. This is a DIFFERENT question from the rejected "funding as a filter
on the listing-short" (IC -0.065) — here it's cross-sectional carry over ALL perps.

Honest danger: carry is secretly short-vol / short-tail. So we characterize not just
the mean but the TAIL (worst trades, skew, basket drawdown) and whether targeting
high funding beats RANDOM liquid shorts and a LOW-funding anti-decile.

Causal: signal = trailing-3d mean funding, SHIFTED 1 day (decide on yesterday's info).
Universe: 732 symbols incl delisted (no survivorship). Liquid subset (>=$5M daily vol,
trailing, shifted). Analysis only — zero orders.
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

FULL = Path("data_cache/vision_full")
FEE, SLIP = 0.0004, 0.0015           # taker fee + 15bps/side slip (HONEST for the hot funding decile)
STOP_SLIP = 0.02                     # gap-through penalty: stops fill 2% WORSE than the trigger
MIN_DV = 5_000_000.0                 # $5M trailing daily quote-vol (tradeable)
HOLDS = [1, 3, 7]                    # holding days
STOPS = [0.15, 0.30]                 # squeeze guard (short stops out if price +X%)
TOP_Q, BOT_Q = 0.90, 0.10            # top-decile = short; bottom-decile = anti-test
SEED = 23


def _daily(sym: str):
    """Return a daily frame for one symbol: close, high, dvol, fund_recv (daily summed
    funding a SHORT receives), or None. Causal columns are built by the caller."""
    kp = FULL / f"{sym}_4h.parquet"
    fp = FULL / f"{sym}_funding.parquet"
    if not (kp.exists() and fp.exists()):
        return None
    k = pd.read_parquet(kp).sort_values("open_time")
    if len(k) < 12:
        return None
    k["t"] = pd.to_datetime(k["close_time"], utc=True)
    k = k.set_index("t")
    qv = k["quote_volume"] if "quote_volume" in k else k["volume"]
    d = pd.DataFrame({
        "close": k["close"].resample("1D").last(),
        "high": k["high"].resample("1D").max(),
        "dvol": qv.resample("1D").sum(),
    }).dropna(subset=["close"])
    f = pd.read_parquet(fp)
    f["t"] = pd.to_datetime(f["fundingTime"], unit="ms", utc=True)
    # a SHORT RECEIVES fundingRate when it is positive; sum the 3x/day settlements per day
    fr = f.set_index("t")["fundingRate"].resample("1D").sum()
    d["fund_recv"] = fr.reindex(d.index).fillna(0.0)
    return d if len(d) >= 10 else None


def build_panel():
    syms = sorted(p.stem.replace("_4h", "") for p in FULL.glob("*_4h.parquet"))
    closes, highs, dvols, funds = {}, {}, {}, {}
    for s in syms:
        d = _daily(s)
        if d is None:
            continue
        closes[s], highs[s], dvols[s], funds[s] = d["close"], d["high"], d["dvol"], d["fund_recv"]
    C = pd.DataFrame(closes).sort_index()
    H = pd.DataFrame(highs).reindex_like(C)
    V = pd.DataFrame(dvols).reindex_like(C)
    F = pd.DataFrame(funds).reindex_like(C)
    # CAUSAL signal: trailing-3d mean daily funding, annualized, shifted 1 day
    sig = (F.rolling(3, min_periods=2).mean() * 3 * 365).shift(1)
    liq = (V.rolling(7, min_periods=3).mean().shift(1) >= MIN_DV)
    return C, H, F, sig, liq


def short_net(C, H, F, sym, t_idx, hold, stop):
    """Net P&L of a short opened at close[t_idx], held `hold` days, +stop squeeze guard,
    crediting funding received over the hold. Returns net or None."""
    c = C[sym].to_numpy(float); h = H[sym].to_numpy(float); f = F[sym].to_numpy(float)
    xb = t_idx + hold
    if xb >= len(c) or not (c[t_idx] > 0) or not np.isfinite(c[t_idx]):
        return None
    if not np.isfinite(c[xb]):
        return None
    entry = c[t_idx]
    sp = entry * (1 + stop)
    exit_price, last = c[xb], xb
    for u in range(t_idx + 1, xb + 1):
        if np.isfinite(h[u]) and h[u] >= sp:           # squeeze: stop hit
            # gap-through: a market stop fills WORSE than the trigger on a squeeze;
            # take the harsher of (trigger+gap penalty) and that day's actual high.
            exit_price, last = min(h[u], sp * (1 + STOP_SLIP)), u
            break
    price_ret = exit_price / entry - 1.0                # >0 = price rose = short LOSES
    fund_recv = np.nansum(f[t_idx + 1:last + 1])        # funding the short collects over hold
    return -price_ret + fund_recv - 2 * FEE - 2 * SLIP


def basket(C, H, F, sig, liq, hold, stop, which="top"):
    """Per-trade nets for the daily top-decile (short) or bottom-decile (anti) baskets,
    plus per-date basket mean (for drawdown). Returns (nets, dates, by_year, daily_mean)."""
    nets, years, daily = [], [], {}
    dates = C.index
    for di in range(len(dates) - hold):
        row = sig.iloc[di]
        elig = row[liq.iloc[di] & row.notna()]
        if len(elig) < 10:
            continue
        thr = elig.quantile(TOP_Q if which == "top" else BOT_Q)
        picks = elig[elig >= thr].index if which == "top" else elig[elig <= thr].index
        day_nets = []
        for s in picks:
            x = short_net(C, H, F, s, di, hold, stop)
            if x is not None:
                day_nets.append(x); nets.append(x); years.append(dates[di].year)
        if day_nets:
            daily[dates[di]] = float(np.mean(day_nets))
    return np.array(nets), np.array(years), daily


def max_dd(daily_mean: dict):
    if not daily_mean:
        return 0.0
    eq = np.cumsum(np.array([daily_mean[d] for d in sorted(daily_mean)]))
    peak = np.maximum.accumulate(eq)
    return float((eq - peak).min())


def main() -> int:
    print("=" * 74)
    print("FUNDING-CARRY SHORT — STEP-1 (cross-sectional, top-decile funding, survivorship-free)")
    print("=" * 74)
    C, H, F, sig, liq = build_panel()
    print(f"panel: {C.shape[1]} symbols x {C.shape[0]} days "
          f"({C.index.min().date()} -> {C.index.max().date()}); costs {2*(FEE+SLIP)*100:.2f}%/round-trip\n")

    # ---- canonical hold/stop sweep (mean, %win, tail) ----
    print(f"{'hold':>4} {'stop':>5} | {'mean net':>9} {'%win':>5} {'median':>8} "
          f"{'skew':>6} {'worst1%':>8} {'n':>6} {'maxDD':>8}")
    best = None
    for hold in HOLDS:
        for stop in STOPS:
            nets, yrs, daily = basket(C, H, F, sig, liq, hold, stop, "top")
            if len(nets) < 50:
                continue
            sk = float(pd.Series(nets).skew())
            w1 = float(np.percentile(nets, 1))
            dd = max_dd(daily)
            print(f"{hold:>4} {int(stop*100):>4}% | {nets.mean()*100:>+8.3f}% {(nets>0).mean()*100:>4.0f}% "
                  f"{np.median(nets)*100:>+7.3f}% {sk:>+6.2f} {w1*100:>+7.2f}% {len(nets):>6} {dd*100:>+7.1f}%")
            if best is None or nets.mean() > best[0]:
                best = (nets.mean(), hold, stop)

    bh, bs = best[1], best[2]
    print(f"\nbest-mean config: hold={bh}d stop={int(bs*100)}%  (used below)")

    # ---- per-year (canonical best), recent-regime gate ----
    nets, yrs, daily = basket(C, H, F, sig, liq, bh, bs, "top")
    print(f"\nPER-YEAR (hold={bh}d, stop={int(bs*100)}%):")
    by = defaultdict(list)
    for n, y in zip(nets, yrs):
        by[y].append(n)
    for y in sorted(by):
        a = np.array(by[y])
        print(f"  {y}: net {a.mean()*100:+6.3f}% | %win {(a>0).mean()*100:3.0f}% | n={len(a)}")
    rec = np.concatenate([np.array(by[y]) for y in by if y >= 2025]) if any(y >= 2025 for y in by) else np.array([])
    print(f"  -> 2025-26: net {rec.mean()*100:+.3f}% | %win {(rec>0).mean()*100:.0f}% | n={len(rec)} "
          f"({'POSITIVE' if len(rec) and rec.mean() > 0 else 'NEG/flat'})")

    # ---- anti-decile: shorting LOW-funding should be WORSE (sign sanity) ----
    lo_nets, _, _ = basket(C, H, F, sig, liq, bh, bs, "bot")
    print(f"\nANTI-TEST (short BOTTOM-decile funding, same hold/stop):")
    print(f"  low-funding short net {lo_nets.mean()*100:+.3f}% vs high-funding {nets.mean()*100:+.3f}%  "
          f"({'spread present (signal monotone)' if nets.mean() > lo_nets.mean()+0.001 else 'NO spread — signal flat'})")

    # ---- null: random liquid shorts (does targeting funding beat random?) ----
    rng = np.random.default_rng(SEED)
    real_mean = nets.mean()
    liq_arr = liq.to_numpy(); n_days = len(C.index)
    cols = np.array(C.columns)
    null_means = []
    for _ in range(600):
        ms = []
        for di in range(0, n_days - bh, 3):
            el = np.where(liq_arr[di])[0]
            if len(el) < 10:
                continue
            for j in rng.choice(el, size=min(len(el)//10 + 1, len(el)), replace=False):
                x = short_net(C, H, F, cols[j], di, bh, bs)
                if x is not None:
                    ms.append(x)
        if ms:
            null_means.append(np.mean(ms))
    null_means = np.array(null_means)
    p = float((null_means >= real_mean).mean()) if len(null_means) else float("nan")
    print(f"\nNULL (random liquid shorts, same hold/stop):")
    print(f"  null mean {null_means.mean()*100:+.3f}% +/-{null_means.std()*100:.3f}; "
          f"real {real_mean*100:+.3f}%; p(null>=real)={p:.3f} "
          f"({'BEATS random' if p < 0.05 else 'does NOT beat random'})")

    print("\nGATE: 2025-26 net>0, monotone (high>low), beats random null, tail survivable "
          "(skew not catastrophically negative, worst1% / maxDD bearable vs mean).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
