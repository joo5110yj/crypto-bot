"""Liquidity-filtered survivorship test — the decisive honesty check.

The expanded-universe test (xs_survivorship.py) dropped Sharpe 1.27 -> 0.50, but
that picks the 3 most EXTREME momentum names of 194 — pumping low-caps and dying
coins you cannot actually trade. The legitimate, no-hindsight version: include
the FULL survivorship-free universe but only rank names that were LIQUID AT THE
TIME (top-N by trailing dollar volume, causal via shift(1)). This removes BOTH
survivorship bias AND the untradeable-garbage confound.

If the edge recovers to ~1.0+ with a clean (negative) train-OOS gap -> it is real
and deployable behind a point-in-time liquidity filter (the original 40 was a
crude hindsight proxy for exactly this). If it stays ~0.5 -> the edge was hindsight.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scripts.xs_dd as xd  # noqa: E402
from src.analysis.cross_sectional import build_panels  # noqa: E402

FULL = Path("data_cache/vision_full")
VOL_WIN = 42        # trailing window (bars) for the liquidity estimate (~1 week)


def load_close_and_dollar_vol():
    data, dv = {}, {}
    for p in sorted(FULL.glob("*_4h.parquet")):
        sym = p.name.split("_")[0]
        df = pd.read_parquet(p)
        data[sym] = {"4h": df}
        s = df.set_index("close_time")
        dv[sym] = s["quote_volume"] if "quote_volume" in s else s["volume"] * s["close"]
    close, _ = build_panels(data, "4h")
    dollar_vol = pd.DataFrame(dv).reindex(close.index)[close.columns]
    return close, dollar_vol


def eligibility(dollar_vol: pd.DataFrame, top_n: int) -> np.ndarray:
    """Causal boolean mask [bars, syms]: True if symbol is in the top-N by trailing
    mean dollar volume as of the PRIOR bar (shift(1) -> no lookahead)."""
    trail = dollar_vol.rolling(VOL_WIN, min_periods=VOL_WIN // 2).mean().shift(1)
    rank = trail.rank(axis=1, ascending=False, method="first")   # 1 = most liquid
    return (rank <= top_n).to_numpy()


def select_liq(P, elig, i, lb, k, reb):
    mom = P[i] / P[i - lb] - 1.0
    valid = np.isfinite(mom) & np.isfinite(P[i]) & np.isfinite(P[i + reb]) & elig[i]
    if valid.sum() < 2 * k:
        return None
    vidx = np.where(valid)[0]
    order = vidx[np.argsort(mom[vidx])]
    return list(order[-k:]), list(order[:k])


def psim_liq(P, F, rs, elig, lb, k, reb, first, last):
    n_sym = P.shape[1]
    a = 0.5 / k
    prev_end = np.zeros(n_sym)
    rets, tidx = [], []
    i = max(first, lb)
    while i + reb <= last:
        sel = select_liq(P, elig, i, lb, k, reb)
        if sel is None:
            i += reb
            continue
        eff = float(rs[i]) if rs is not None else 1.0
        if eff == 0.0:
            net = -xd.COST * float(np.abs(prev_end).sum())
            scaled_end = np.zeros(n_sym)
        else:
            longs, shorts = sel
            raw_gross, raw_fund, exited, legs, d = xd.period(P, F, i, reb, longs, shorts, a, {"stop": 0.20})
            target_w = np.zeros(n_sym)
            for j, dj in zip(legs, d):
                target_w[j] = dj * a
            scaled_w = target_w * eff
            turnover = float(np.abs(scaled_w - prev_end).sum())
            scaled_end = scaled_w.copy()
            exit_fee = 0.0
            for n, j in enumerate(legs):
                if exited[n]:
                    exit_fee += abs(scaled_w[j])
                    scaled_end[j] = 0.0
            net = eff * (raw_gross + raw_fund) - xd.COST * turnover - xd.COST * exit_fee
        rets.append(net)
        tidx.append(i)
        prev_end = scaled_end
        i += reb
    if rets and np.abs(prev_end).sum() > 0:
        rets[-1] -= xd.COST * float(np.abs(prev_end).sum())
    return np.array(rets), np.array(tidx)


def robust_liq(P, F, rs, elig, lb, k, reb, tr0, tr1, n_sub=4):
    b = np.linspace(tr0, tr1, n_sub + 1).astype(int)
    sh = []
    for j in range(n_sub):
        r, _ = psim_liq(P, F, rs, elig, lb, k, reb, b[j], b[j + 1])
        if len(r) >= 3:
            sh.append(xd.agg(r)["sharpe"])
    return float(np.median(sh)) if len(sh) == n_sub else -np.inf


def walk_forward_liq(P, F, rs, elig, folds, pos, grid):
    oos, tr_pfs, oos_pfs, per_fold = [], [], [], []
    for a_, b_, c_, d_ in folds:
        tr0, tr1, te0, te1 = pos(a_), pos(b_), pos(c_), pos(d_)
        best, bm = None, -np.inf
        for (lb, k) in grid:
            sc = robust_liq(P, F, rs, elig, lb, k, xd.WEEKLY, tr0, tr1)
            if sc > bm:
                best, bm = (lb, k), sc
        if best is None or bm == -np.inf:
            continue
        lb, k = best
        rtr, _ = psim_liq(P, F, rs, elig, lb, k, xd.WEEKLY, tr0, tr1)
        r, _ = psim_liq(P, F, rs, elig, lb, k, xd.WEEKLY, te0, te1)
        oos.append(r); tr_pfs.append(xd.agg(rtr)["pf"]); oos_pfs.append(xd.agg(r)["pf"])
        per_fold.append((c_, xd.agg(r)))
    allr = np.concatenate(oos) if oos else np.array([])
    m = xd.agg(allr)
    ftr = [p for p in tr_pfs if np.isfinite(p)]; foos = [p for p in oos_pfs if np.isfinite(p)]
    m["gap"] = (np.median(ftr) - np.median(foos)) if ftr and foos else float("nan")
    m["pos"] = sum(1 for _, fm in per_fold if fm["exp"] > 0)
    m["folds"] = len(per_fold)
    rec = [fm for ts, fm in per_fold if ts >= pd.Timestamp("2025-01-01", tz="UTC")]
    m["rec_pf"] = float(np.mean([fm["pf"] for fm in rec])) if rec else float("nan")
    return m


def main() -> int:
    print("Loading expanded universe + dollar-volume ...")
    close, dvol = load_close_and_dollar_vol()
    disp = xd.dispersion_scale(close)
    P = close.to_numpy(float)
    F = np.zeros_like(P)
    idx = close.index
    folds = xd.gen_folds(idx)

    def pos(ts):
        return int(np.searchsorted(idx.values, np.datetime64(ts), "left"))

    grid = [(lb, k) for lb in (12, 42) for k in (3, 5)]
    print(f"  {close.shape[1]} symbols; ranking only top-N liquid (causal) each week\n")
    print(f"{'liquidity filter':<26}{'PF':>7}{'Sharpe':>8}{'maxDD':>8}{'+folds':>9}{'25-26 PF':>10}{'gap':>7}")
    print("-" * 71)
    for top_n in (30, 50, 75):
        elig = eligibility(dvol, top_n)
        m = walk_forward_liq(P, F, disp, elig, folds, pos, grid)
        print(f"{f'top-{top_n} by $vol':<26}{m['pf']:>7.2f}{m['sharpe']:>8.2f}{m['dd']:>8.1%}"
              f"{m['pos']:>5}/{m['folds']:<3}{m['rec_pf']:>10.2f}{m['gap']:>+7.2f}")
    print("\nvs survivorship-free no-filter: Sharpe 0.50 / gap +0.41 (untradeable extremes)")
    print("vs original-40 no-funding:      Sharpe 1.27 / gap -0.28")
    print("If a liquidity filter restores Sharpe~1.0+ with negative gap -> edge is REAL & deployable.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
