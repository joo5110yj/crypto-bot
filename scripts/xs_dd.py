"""Final DD mechanism test for breadth XS momentum (dispersion-filter baseline).

The drawdowns are clustered momentum crashes that trailing-vol scaling reacts to
too slowly (Addendum 4). This tests mechanisms that react FAST to realized losses:
  1. per-leg hard stop (-15/-20/-25%)   — clips the violent single-name reversal
  2. book-level DD circuit breaker        — de-lever the whole book on realized DD
  3. mid-period momentum-reversal exit    — exit a leg intra-week when its own
                                            short-lookback momentum flips
  4. lower concentration (k=5/8/10)       — pure diversification

Mechanisms 1-3 need PATH-AWARE (bar-by-bar) period simulation; the production
backtester only computes a single period-end jump, so it physically cannot see an
intra-week crash. This harness reimplements the EXACT selection + cost + funding of
CrossSectionalBacktester (validated to reproduce it bar-for-bar with mechanisms
off) and adds the intra-period path. Same discipline: causal (dispersion via
shift(1)), funding-inclusive, purged walk-forward, a-priori thresholds, all 21 folds.

Analysis only; nothing wired. The production backtester is untouched.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logging.disable(logging.INFO)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.xs_filters import (  # noqa: E402
    load_all, dispersion_scale, gen_folds, agg, WEEKLY, PPY,
)
from src.analysis.cross_sectional import (  # noqa: E402
    CrossSectionalBacktester, XSConfig,
)

COST = 0.0004 + 0.0005    # taker fee + slippage, one-way (matches backtester default)


def select(P, i, lb, k, reb):
    """Replicate CrossSectionalBacktester selection (buffer=0, equal weight, raw
    momentum, no invert). Returns (long_idx, short_idx) or None if too few names."""
    mom = P[i] / P[i - lb] - 1.0
    valid = np.isfinite(mom) & np.isfinite(P[i]) & np.isfinite(P[i + reb])
    if valid.sum() < 2 * k:
        return None
    vidx = np.where(valid)[0]
    order = vidx[np.argsort(mom[vidx])]
    return list(order[-k:]), list(order[:k])      # longs = strongest, shorts = weakest


def period(P, F, i, reb, longs, shorts, a, mech):
    """Path-aware period contribution. Returns (raw_gross, raw_fund, exited_mask,
    legs, dirs). raw_gross/raw_fund are unlevered (gross 1.0), exactly as the
    backtester's, but with intra-period leg exits applied."""
    legs = list(longs) + list(shorts)
    d = np.array([1.0] * len(longs) + [-1.0] * len(shorts))
    p0 = P[i, legs]
    path = P[i + 1:i + reb + 1, legs]                  # [reb, nl] bars i+1..i+reb
    ratio = path / p0
    pnl = d * (ratio - 1.0)                             # directional PnL per bar
    nl = len(legs)
    exit_idx = np.full(nl, reb - 1)                    # default: full hold (last path bar)
    leg_ret = d * (ratio[-1] - 1.0)                    # full-hold directional return
    exited = np.zeros(nl, bool)

    if mech.get("stop") is not None:                   # mech 1: hard per-leg stop
        X = mech["stop"]
        breach = pnl <= -X
        has = breach.any(axis=0)
        ft = np.argmax(breach, axis=0)
        leg_ret = np.where(has, -X, leg_ret)           # realize at the stop level
        exit_idx = np.where(has, ft, exit_idx)
        exited = has
    elif mech.get("rev_lb") is not None:               # mech 3: momentum-reversal exit
        lb = mech["rev_lb"]
        # position's own lb-bar momentum at path bar u (global bar i+1+u); flip = exit.
        legsP = P[:, legs]
        # build [reb, nl] momentum aligned to path bars
        bars = np.arange(i + 1, i + reb + 1)
        cur = legsP[bars]                              # [reb, nl]
        prev = legsP[bars - lb]                        # [reb, nl]
        mom_path = d * (cur / prev - 1.0)
        flip = np.isfinite(mom_path) & (mom_path < 0)
        has = flip.any(axis=0)
        ft = np.argmax(flip, axis=0)
        # leg return realized at the reversal bar (actual PnL there)
        rev_ret = pnl[ft, np.arange(nl)]
        leg_ret = np.where(has, rev_ret, leg_ret)
        exit_idx = np.where(has, ft, exit_idx)
        exited = has

    raw_gross = a * float(np.nansum(leg_ret))
    # funding accrues only while the leg is open (bars i+1 .. exit bar inclusive)
    sumF = np.array([np.nansum(F[i + 1:i + 2 + int(exit_idx[j]), legs[j]]) for j in range(nl)])
    raw_fund = -a * float(np.nansum(d * sumF))
    return raw_gross, raw_fund, exited, legs, d


def psim(P, F, rs, lb, k, reb, mech, first, last):
    """Walk rebalances first..last; returns (period_returns, period_times_idx)."""
    n_sym = P.shape[1]
    a = 0.5 / k
    prev_end = np.zeros(n_sym)
    rets, tidx = [], []
    equity, peak = 1.0, 1.0
    i = max(first, lb)                                 # guard P[i-lb] >= 0 (matches bt's `lo`)
    while i + reb <= last:
        sel = select(P, i, lb, k, reb)
        if sel is None:                                # too few valid names: SKIP entirely
            i += reb                                   # (no row, prev_end unchanged) — matches bt
            continue
        eff = float(rs[i]) if rs is not None else 1.0
        if mech.get("bookdd") is not None:             # mech 2: book DD breaker (causal)
            thresh, cut = mech["bookdd"]
            dd = (peak - equity) / peak if peak > 0 else 0.0
            if dd > thresh:
                eff *= cut
        if eff == 0.0:
            # sit-out (dispersion=0): close any prior book, no new position, record row
            fee = COST * float(np.abs(prev_end).sum())
            net = -fee
            scaled_end = np.zeros(n_sym)
        else:
            longs, shorts = sel
            raw_gross, raw_fund, exited, legs, d = period(P, F, i, reb, longs, shorts, a, mech)
            target_w = np.zeros(n_sym)
            for j, dj in zip(legs, d):
                target_w[j] = dj * a
            scaled_w = target_w * eff
            turnover = float(np.abs(scaled_w - prev_end).sum())
            # legs that exited early are flat at period end -> their re-entry next
            # period is charged via turnover; the early close is charged here.
            scaled_end = scaled_w.copy()
            exit_fee = 0.0
            for n, j in enumerate(legs):
                if exited[n]:
                    exit_fee += abs(scaled_w[j])
                    scaled_end[j] = 0.0
            fee = COST * turnover + COST * exit_fee
            net = eff * (raw_gross + raw_fund) - fee
        rets.append(net)
        tidx.append(i)
        prev_end = scaled_end
        equity *= (1 + net)
        peak = max(peak, equity)
        i += reb
    if rets and np.abs(prev_end).sum() > 0:            # close final book
        rets[-1] -= COST * float(np.abs(prev_end).sum())
    return np.array(rets), np.array(tidx)


def robust(P, F, rs, lb, k, reb, mech, tr0, tr1, n_sub=4):
    b = np.linspace(tr0, tr1, n_sub + 1).astype(int)
    sh = []
    for j in range(n_sub):
        r, _ = psim(P, F, rs, lb, k, reb, mech, b[j], b[j + 1])
        if len(r) >= 3:
            sh.append(agg(r)["sharpe"])
    return float(np.median(sh)) if len(sh) == n_sub else -np.inf


def walk_forward(P, F, rs, times, folds, pos, grid, mech):
    oos, tr_pfs, oos_pfs, per_fold = [], [], [], []
    for a_, b_, c_, d_ in folds:
        tr0, tr1, te0, te1 = pos(a_), pos(b_), pos(c_), pos(d_)
        best, bm = None, -np.inf
        for (lb, k) in grid:
            sc = robust(P, F, rs, lb, k, WEEKLY, mech, tr0, tr1)
            if sc > bm:
                best, bm = (lb, k), sc
        if best is None or bm == -np.inf:
            continue
        lb, k = best
        rtr, _ = psim(P, F, rs, lb, k, WEEKLY, mech, tr0, tr1)
        r, ti = psim(P, F, rs, lb, k, WEEKLY, mech, te0, te1)
        oos.append(r); tr_pfs.append(agg(rtr)["pf"]); oos_pfs.append(agg(r)["pf"])
        per_fold.append((c_, agg(r)))
    allr = np.concatenate(oos) if oos else np.array([])
    m = agg(allr)
    ftr = [p for p in tr_pfs if np.isfinite(p)]; foos = [p for p in oos_pfs if np.isfinite(p)]
    m["gap"] = (np.median(ftr) - np.median(foos)) if ftr and foos else float("nan")
    m["pos"] = sum(1 for _, fm in per_fold if fm["exp"] > 0)
    m["folds"] = len(per_fold)
    rec = [fm for ts, fm in per_fold if ts >= pd.Timestamp("2025-01-01", tz="UTC")]
    m["rec_pf"] = float(np.mean([fm["pf"] for fm in rec])) if rec else float("nan")
    return m


def main() -> int:
    print("Loading 40-symbol panel + funding ...")
    close, atr, fund = load_all()
    disp = dispersion_scale(close)
    P = close.to_numpy(float)
    F = fund.reindex(columns=close.columns).to_numpy(float)
    idx = close.index
    folds = gen_folds(idx)

    def pos(ts):
        return int(np.searchsorted(idx.values, np.datetime64(ts), "left"))

    # ---- validation: path-sim with mechanisms OFF must reproduce the backtester ----
    bt = CrossSectionalBacktester(cost_mode="taker")
    r_ref = bt.run(close, atr, XSConfig(42, 3, WEEKLY), funding_panel=fund, regime_scale=disp).period_returns
    r_sim, _ = psim(P, F, disp, 42, 3, WEEKLY, {}, max(42, 0), len(idx) - 1)
    err = float(np.abs(r_ref - r_sim[:len(r_ref)]).max()) if len(r_ref) else 1.0
    print(f"  path-sim reproduces backtester (mech off): max|Δperiod-ret| = {err:.2e}  "
          f"{'OK' if err < 1e-9 else 'MISMATCH'}\n")

    base_grid = [(lb, k) for lb in (12, 42) for k in (3, 5)]
    scenarios = [
        ("dispersion baseline", base_grid, {}),
        ("1. per-leg stop -15%", base_grid, {"stop": 0.15}),
        ("1. per-leg stop -20%", base_grid, {"stop": 0.20}),
        ("1. per-leg stop -25%", base_grid, {"stop": 0.25}),
        ("2. book-DD breaker -15%/50%", base_grid, {"bookdd": (0.15, 0.5)}),
        ("2. book-DD breaker -20%/50%", base_grid, {"bookdd": (0.20, 0.5)}),
        ("3. reversal exit (6-bar=1d)", base_grid, {"rev_lb": 6}),
        ("3. reversal exit (12-bar=2d)", base_grid, {"rev_lb": 12}),
        ("4. lower-k (k=5,8,10)", [(lb, k) for lb in (12, 42) for k in (5, 8, 10)], {}),
    ]
    print(f"{'mechanism':<30}{'PF':>7}{'Sharpe':>8}{'maxDD':>8}{'+folds':>9}{'25-26 PF':>10}{'gap':>7}")
    print("-" * 79)
    for name, grid, mech in scenarios:
        m = walk_forward(P, F, disp, idx, folds, pos, grid, mech)
        print(f"{name:<30}{m['pf']:>7.2f}{m['sharpe']:>8.2f}{m['dd']:>8.1%}"
              f"{m['pos']:>5}/{m['folds']:<3}{m['rec_pf']:>10.2f}{m['gap']:>+7.2f}")

    print("\n" + "=" * 79)
    print("FINAL GATE: maxDD<25%, Sharpe>0.8, PF>1.2, 25-26 intact, majority folds, gap<0.15")
    print("=" * 79)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
