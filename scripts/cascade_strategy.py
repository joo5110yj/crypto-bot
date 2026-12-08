"""Cascade-reversal STEP 2 — long the post-cascade bounce, net, with mandatory
stop + causal regime filter. The bear-regime inversion (2020/2022/early-2026) is
THE thing it must survive.

Entry: long at the cascade bar's close (ret<=-12% & vol>3x trailing) on a LIQUID
name (trailing $vol >= floor -> tradeable). Exit after N bars (~16h STEP-1 peak)
or a tight stop (cap the falling-knife continuation). Regime filters (all causal,
shift(1)): BTC>50d/200d MA, market breadth (% above 50d MA), market drawdown state.

GATE (recent-regime primary): net-positive 2025-26 after slippage+stops+regime;
specifically, does the regime filter turn 2026 positive (by sitting out the bear
continuation) WITHOUT destroying 2025? Reports per-year + stop/regime tradeoff +
correlation with the listing-short. Analysis only.
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

FULL = Path("data_cache/vision_full")
FEE = 0.0004
DAY = 6
LIQ_FLOOR = 20_000_000.0 / DAY      # ~$20M/day -> per-4h-bar trailing $vol


def load_panels():
    cl, op, lo, qv = {}, {}, {}, {}
    for p in sorted(FULL.glob("*_4h.parquet")):
        df = pd.read_parquet(p).set_index("close_time").sort_index()
        s = p.name.split("_")[0]
        cl[s] = df["close"]; op[s] = df["open"]; lo[s] = df["low"]
        qv[s] = df["quote_volume"] if "quote_volume" in df else df["volume"] * df["close"]
    C = pd.DataFrame(cl).sort_index()
    idx = C.index
    return (C, pd.DataFrame(op).reindex(idx)[C.columns], pd.DataFrame(lo).reindex(idx)[C.columns],
            pd.DataFrame(qv).reindex(idx)[C.columns])


def regimes(C):
    btc = C["BTCUSDT"]
    ma50 = btc.rolling(50 * DAY).mean().shift(1)
    ma200 = btc.rolling(200 * DAY).mean().shift(1)
    above = C > C.rolling(50 * DAY).mean().shift(1)
    breadth = above.mean(axis=1)
    idxret = C.pct_change(fill_method=None).mean(axis=1).fillna(0)
    eqidx = (1 + idxret).cumprod()
    dd = eqidx / eqidx.cummax() - 1
    return {
        "none": np.ones(len(C), bool),
        "BTC>50d": (btc > ma50).to_numpy(),
        "BTC>200d": (btc > ma200).to_numpy(),
        "breadth>50%": (breadth > 0.5).to_numpy(),
        "mktDD>-15%": (dd > -0.15).to_numpy(),
    }


def events(C, QV, thr, volmult):
    """List of (symbol_col, bar_i) cascade events on liquid names (causal)."""
    ret = C / C.shift(1) - 1.0
    dvt = QV.rolling(30).mean().shift(1)
    mask = (ret <= thr) & (QV > volmult * dvt) & (dvt >= LIQ_FLOOR)
    ev = []
    arr = mask.to_numpy()
    for j in range(arr.shape[1]):
        for i in np.where(arr[:, j])[0]:
            ev.append((j, i))
    return ev


def sim(Cn, On, Ln, j, i, N, stop, slip):
    n = Cn.shape[0]
    if i + N >= n:
        return None
    entry = Cn[i, j]
    if not (entry > 0):
        return None
    sp = entry * (1 - stop)
    fill, stopped = Cn[i + N, j], False
    for u in range(1, N + 1):
        if Ln[i + u, j] <= sp:
            o = On[i + u, j]
            fill = o if (np.isfinite(o) and o < sp) else sp     # gap-down -> open
            stopped = True
            break
    if not np.isfinite(fill):
        return None
    return (fill / entry - 1.0) - 2 * slip - 2 * FEE, stopped


def main() -> int:
    print("Loading liquid-universe panels ...")
    C, O, L, QV = load_panels()
    Cn, On, Ln = C.to_numpy(), O.to_numpy(), L.to_numpy()
    yrs = C.index.year.to_numpy()
    reg = regimes(C)
    THR, VM, N, SLIP = -0.12, 3.0, 4, 0.004
    ev = events(C, QV, THR, VM)
    print(f"  {C.shape[1]} symbols; {len(ev)} liquid cascade events "
          f"(ret<={THR:.0%} & vol>{VM:g}x & $vol>${LIQ_FLOOR*DAY:,.0f}/d)\n")

    # ---- STOP TRADEOFF (no regime filter) ----
    print(f"STOP TRADEOFF (long bounce, N={N}={N*4}h, slip {SLIP:.1%}/side, no regime filter):")
    print(f"  {'stop':<8}{'full mean':>11}{'2025 mean':>11}{'2026 mean':>11}{'%win':>7}{'%stop':>7}{'maxLoss':>9}")
    for stop in (1.0, 0.12, 0.08, 0.05):
        rs = [(sim(Cn, On, Ln, j, i, N, stop, SLIP), yrs[i]) for j, i in ev]
        rs = [(x[0], x[1], y) for x, y in rs if x is not None]
        nets = np.array([r[0] for r in rs])
        n25 = np.array([r[0] for r in rs if r[2] == 2025]); n26 = np.array([r[0] for r in rs if r[2] == 2026])
        lbl = "none" if stop >= 1 else f"-{stop:.0%}"
        print(f"  {lbl:<8}{nets.mean():>+10.2%}{n25.mean():>+10.2%}{n26.mean():>+10.2%}"
              f"{(nets>0).mean()*100:>6.0f}%{np.mean([r[1] for r in rs])*100:>6.0f}%{nets.min():>+8.0%}")

    # ---- REGIME FILTER comparison (stop -8%) ----
    STOP = 0.08
    print(f"\nREGIME FILTER (stop -{STOP:.0%}, N={N}, slip {SLIP:.1%}) — make-or-break for 2026:")
    print(f"  {'filter':<14}{'kept%':>7}{'full':>9}{'2024':>9}{'2025':>9}{'2026':>9}{'25-26':>9}")
    base = None
    for name, mask in reg.items():
        rs = []
        for j, i in ev:
            if not mask[i]:
                continue
            x = sim(Cn, On, Ln, j, i, N, STOP, SLIP)
            if x is not None:
                rs.append((x[0], yrs[i]))
        nets = np.array([r[0] for r in rs])
        kept = len(rs) / len(ev) * 100
        def ym(y):
            a = np.array([r[0] for r in rs if r[1] == y]); return a.mean() if len(a) else float("nan")
        rec = np.array([r[0] for r in rs if r[1] >= 2025])
        print(f"  {name:<14}{kept:>6.0f}%{nets.mean():>+8.2%}{ym(2024):>+8.2%}{ym(2025):>+8.2%}"
              f"{ym(2026):>+8.2%}{rec.mean():>+8.2%}")

    # ---- PER-YEAR (best: BTC>200d + stop -8%) ----
    best_mask = reg["BTC>200d"]
    print(f"\nPER-YEAR (BTC>200d regime filter, stop -{STOP:.0%}, N={N}):")
    by = defaultdict(list)
    cas_monthly = defaultdict(float)
    for j, i in ev:
        if not best_mask[i]:
            continue
        x = sim(Cn, On, Ln, j, i, N, STOP, SLIP)
        if x is not None:
            by[yrs[i]].append(x[0])
            cas_monthly[str(C.index[i])[:7]] += x[0]
    for y in sorted(by):
        a = np.array(by[y])
        print(f"  {y}: {a.mean():+6.2%} mean / {(a>0).mean()*100:3.0f}% win / n={len(a)}")

    # ---- correlation with listing-short ----
    try:
        from scripts.listing_strategy import load as load_listings, trade as ltrade
        lst_monthly = defaultdict(float)
        for r in load_listings():
            t = ltrade(r, 3, 0.30, 0.005)
            if t is not None and t[3] >= 5_000_000:
                lst_monthly[str(r["t"][DAY - 1])[:7]] += t[0]
        months = sorted(set(cas_monthly) & set(lst_monthly))
        if len(months) > 6:
            cas = np.array([cas_monthly[m] for m in months])
            lst = np.array([lst_monthly[m] for m in months])
            corr = float(np.corrcoef(cas, lst)[0, 1])
            print(f"\nCorrelation with listing-short (monthly P&L, {len(months)} months): {corr:+.2f}")
            print(f"  {'low corr => the two combine into a more robust book' if abs(corr)<0.4 else 'correlated => less diversification benefit'}")
    except Exception as exc:  # noqa: BLE001
        print(f"\n(listing correlation skipped: {exc})")

    print("\nGATE: 2025-26 net>0 after slippage+stops+regime; regime filter must rescue 2026.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
