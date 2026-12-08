"""Compress the short-leg + stop-fill validation using 6yr of history.

Instead of waiting weeks for the live paper-forward, apply live-realism
adjustments to EVERY historical leg of the deployable config (point-in-time
top-50-liquid universe, dispersion + -20% stop, funding-inclusive):

ADJ-1 short-borrow / funding-harvest realism — flag every SHORT leg likely
      UNFILLABLE at the time (delisted soon after / illiquid / extreme funding
      => one-sided market, borrow scarce) and report what % of short-leg P&L
      (esp. funding) came from realistically-fillable vs optimistic shorts.

ADJ-2 stop-fill realism — model the -20% stop three ways to bracket execution:
      * clean   : fills EXACTLY at -20% (the original optimistic assumption)
      * resting : resting stop-market triggered INTRABAR (bar low/high), fills at
                  -20% normally, at the OPEN when the bar gapped through it
                  (gap slippage) -- THE realistic model for a stop order
      * next    : bot detects breach at 4h bar CLOSE, market-orders next candle
                  (pessimistic: slow/gappy execution)

Re-run OOS under each => a conservative, now-not-in-months estimate of live
performance. Analysis only.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scripts.xs_dd as xd  # noqa: E402
from scripts.xs_liquidity import eligibility, load_close_and_dollar_vol, robust_liq  # noqa: E402
from scripts.xs_pit import load_funding  # noqa: E402

FULL = Path("data_cache/vision_full")
TOP_N = 50
STOP = 0.20
VOL_FLOOR_BAR = 3_000_000.0 / 6.0        # $3M/day floor -> per 4h bar
EXTREME_FUND_WEEK = 0.01                  # short harvesting >1%/wk -> borrow scarce


def load_ohlc(close: pd.DataFrame):
    """Open/High/Low panels aligned to the close index (for intrabar stop fills)."""
    o, h, l = {}, {}, {}
    for p in sorted(FULL.glob("*_4h.parquet")):
        sym = p.name.split("_")[0]
        if sym not in close.columns:
            continue
        df = pd.read_parquet(p).set_index("close_time")
        o[sym], h[sym], l[sym] = df["open"], df["high"], df["low"]
    O = pd.DataFrame(o).reindex(close.index)[close.columns].to_numpy(float)
    H = pd.DataFrame(h).reindex(close.index)[close.columns].to_numpy(float)
    L = pd.DataFrame(l).reindex(close.index)[close.columns].to_numpy(float)
    return O, H, L


def sim_fold(P, O, H, L, F, DV, last_valid, rs, elig, lb, k, reb, t0, t1, recs):
    n_sym = P.shape[1]
    a = 0.5 / k
    prev_end = np.zeros(n_sym)
    keys = ("clean", "rest", "next", "both_rest", "both_next")
    out = {x: [] for x in keys}
    i = max(t0, lb)
    while i + reb <= t1:
        mom = P[i] / P[i - lb] - 1.0
        valid = np.isfinite(mom) & np.isfinite(P[i]) & np.isfinite(P[i + reb]) & elig[i]
        if valid.sum() < 2 * k:
            i += reb; continue
        eff = float(rs[i]) if rs is not None else 1.0
        vidx = np.where(valid)[0]
        order = vidx[np.argsort(mom[vidx])]
        legs = list(order[-k:]) + list(order[:k])
        dirs = [1.0] * k + [-1.0] * k
        if eff == 0.0:
            fee = xd.COST * float(np.abs(prev_end).sum())
            for x in keys:
                out[x].append(-fee)
            prev_end = np.zeros(n_sym); i += reb; continue

        acc = dict.fromkeys(("clean", "rest", "nxt", "b_rest", "b_nxt", "f_all", "f_keep"), 0.0)
        target_w = np.zeros(n_sym)
        for j, d in zip(legs, dirs):
            ep = P[i, j]
            if not np.isfinite(ep) or ep <= 0:
                continue
            target_w[j] = d * a
            full = d * (P[i + reb, j] / ep - 1.0) if np.isfinite(P[i + reb, j]) else 0.0
            sp = ep * (1.0 - d * STOP)            # long: 0.8*ep ; short: 1.2*ep
            r_clean = r_rest = r_next = full
            exit_u = reb
            # intrabar trigger (resting stop): bar low<=sp (long) / high>=sp (short)
            for u in range(1, reb + 1):
                lo, hi, op = L[i + u, j], H[i + u, j], O[i + u, j]
                if not np.isfinite(lo):
                    continue
                if (d > 0 and lo <= sp) or (d < 0 and hi >= sp):
                    r_clean = -STOP
                    if d > 0:
                        fill = op if (np.isfinite(op) and op < sp) else sp   # gap-through -> open
                    else:
                        fill = op if (np.isfinite(op) and op > sp) else sp
                    r_rest = d * (fill / ep - 1.0)
                    exit_u = u
                    break
            # close-detection -> next-candle market fill (pessimistic)
            for u in range(1, reb + 1):
                px = P[i + u, j]
                if np.isfinite(px) and d * (px / ep - 1.0) <= -STOP:
                    nb = i + u + 1
                    nxt = P[nb, j] if (nb < P.shape[0] and np.isfinite(P[nb, j])) else px
                    r_next = d * (nxt / ep - 1.0)
                    break
            fund_sum = float(np.nansum(F[i + 1:i + exit_u + 1, j]))
            fund_pnl = -(d * a) * fund_sum
            acc["clean"] += a * r_clean
            acc["rest"] += a * r_rest
            acc["nxt"] += a * r_next
            acc["f_all"] += fund_pnl
            keep = True
            if d < 0:
                delisted = last_valid[j] <= i + reb + 60
                illiquid = not (np.isfinite(DV[i, j]) and DV[i, j] >= VOL_FLOOR_BAR)
                extreme = fund_sum >= EXTREME_FUND_WEEK
                keep = not (delisted or illiquid or extreme)
                recs.append({"price_pnl": a * r_clean, "fund_pnl": fund_pnl,
                             "unfillable": not keep, "delisted": delisted,
                             "illiquid": illiquid, "extreme": extreme})
            if d > 0 or keep:
                acc["b_rest"] += a * r_rest
                acc["b_nxt"] += a * r_next
                acc["f_keep"] += fund_pnl
        fee = xd.COST * float(np.abs(target_w * eff - prev_end).sum())
        out["clean"].append(eff * (acc["clean"] + acc["f_all"]) - fee)
        out["rest"].append(eff * (acc["rest"] + acc["f_all"]) - fee)
        out["next"].append(eff * (acc["nxt"] + acc["f_all"]) - fee)
        out["both_rest"].append(eff * (acc["b_rest"] + acc["f_keep"]) - fee)
        out["both_next"].append(eff * (acc["b_nxt"] + acc["f_keep"]) - fee)
        prev_end = target_w * eff
        i += reb
    return {x: np.array(v) for x, v in out.items()}


def main() -> int:
    print("Loading point-in-time universe + OHLC + funding + volume ...")
    close, dvol = load_close_and_dollar_vol()
    O, H, L = load_ohlc(close)
    F, nf = load_funding(close)
    P = close.to_numpy(float)
    DV = dvol.rolling(42, min_periods=21).mean().shift(1).to_numpy()
    last_valid = np.array([np.where(np.isfinite(P[:, j]))[0].max()
                           if np.isfinite(P[:, j]).any() else -1 for j in range(P.shape[1])])
    disp = xd.dispersion_scale(close)
    elig = eligibility(dvol, TOP_N)
    idx = close.index
    folds = xd.gen_folds(idx)

    def pos(ts):
        return int(np.searchsorted(idx.values, np.datetime64(ts), "left"))

    grid = [(lb, k) for lb in (12, 42) for k in (3, 5)]
    print(f"  universe {close.shape[1]} syms, funding {nf}, top-{TOP_N} liquid, stop {STOP:.0%}\n")

    keys = ("clean", "rest", "next", "both_rest", "both_next")
    series = {x: [] for x in keys}
    recs: list[dict] = []
    for a_, b_, c_, d_ in folds:
        tr0, tr1, te0, te1 = pos(a_), pos(b_), pos(c_), pos(d_)
        best, bm = None, -np.inf
        for (lb, k) in grid:
            sc = robust_liq(P, F, disp, elig, lb, k, xd.WEEKLY, tr0, tr1)
            if sc > bm:
                best, bm = (lb, k), sc
        if best is None or bm == -np.inf:
            continue
        lb, k = best
        fold = sim_fold(P, O, H, L, F, DV, last_valid, disp, elig, lb, k, xd.WEEKLY, te0, te1, recs)
        for x in keys:
            series[x].append(fold[x])
    series = {x: np.concatenate(v) if v else np.array([]) for x, v in series.items()}

    n_short, n_unfill = len(recs), sum(r["unfillable"] for r in recs)
    tot = sum(r["price_pnl"] + r["fund_pnl"] for r in recs) or 1e-9
    tot_f = sum(r["fund_pnl"] for r in recs) or 1e-9
    uf = sum(r["price_pnl"] + r["fund_pnl"] for r in recs if r["unfillable"])
    uf_f = sum(r["fund_pnl"] for r in recs if r["unfillable"])
    print("=" * 74)
    print("ADJ-1  SHORT-LEG FILLABILITY (funding-harvest realism)")
    print("=" * 74)
    print(f"  short legs: {n_short};  UNFILLABLE: {n_unfill} ({n_unfill/max(n_short,1):.0%}) "
          f"[delisted {sum(r['delisted'] for r in recs)}, illiquid {sum(r['illiquid'] for r in recs)}, "
          f"extreme-funding {sum(r['extreme'] for r in recs)}]")
    print(f"  short TOTAL P&L from unfillable: {uf/tot:+.0%}   FUNDING P&L from unfillable: {uf_f/tot_f:+.0%}")

    print("\n" + "=" * 74)
    print("ADJ-2  OOS UNDER EACH STOP-FILL MODEL (+ ADJ-1 dropping unfillable shorts)")
    print("=" * 74)
    print(f"{'variant':<48}{'PF':>7}{'Sharpe':>8}{'maxDD':>8}")
    print("-" * 71)
    lab = {"clean": "clean -20% fill (optimistic, = the old number)",
           "rest": "resting stop-market, intrabar + gap (REALISTIC)",
           "next": "market @ next candle (pessimistic)",
           "both_rest": "REALISTIC fills + drop unfillable shorts  <= LIVE EST",
           "both_next": "pessimistic fills + drop unfillable shorts"}
    for x in keys:
        m = xd.agg(series[x])
        print(f"{lab[x]:<48}{m['pf']:>7.2f}{m['sharpe']:>8.2f}{m['dd']:>8.1%}")
    print("\nboth_rest = best honest estimate of live (resting stops + only fillable shorts).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
