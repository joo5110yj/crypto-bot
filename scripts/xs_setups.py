"""Trader-style setup refinements layered on the XS momentum baseline.

Cross-sectional momentum picks WHICH symbols (dispersion filter + per-leg -20%
stop = the Sharpe-1.41 baseline on the 40-symbol panel). These layers refine
WHEN to enter / HOW to exit, each tested independently then best-combo:

  ENTRY:  1. pullback entry (wait for a dip toward a short EMA)
          2. volume confirmation (skip weak-volume legs)
          3. MTF alignment (only take a 4h long if 1h trend agrees)   [needs 1h]
  EXIT:   4. partial take-profit (+1R, scale out, let rest run)
          5. trailing stop on the runner

Path-aware (intra-period bar-by-bar). Same discipline: purged walk-forward,
net funding+fees, robust (median sub-block) selection, 21 folds. A layer is KEPT
only if it beats the baseline OOS (lifts Sharpe or cuts DD) without overfitting
(gap<0.15) and holds in 2025-26. Analysis only.

CAVEAT: the 1.41 baseline is on the survivorship-biased 40-symbol universe
(Addendum 6). This measures RELATIVE improvement; any winner is re-checked on the
survivorship-free universe before being believed.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scripts.xs_dd as xd  # noqa: E402

VISION = Path("data_cache/vision")
WEEKLY = xd.WEEKLY


def load_volume(close: pd.DataFrame) -> pd.DataFrame:
    dv = {}
    for p in sorted(VISION.glob("*_4h.parquet")):
        sym = p.name.split("_")[0]
        if sym not in close.columns:
            continue
        df = pd.read_parquet(p).set_index("close_time")
        dv[sym] = df["quote_volume"] if "quote_volume" in df else df["volume"]
    return pd.DataFrame(dv).reindex(close.index)[close.columns]


def load_mtf_trend(close: pd.DataFrame, fast: int = 12, slow: int = 48) -> np.ndarray | None:
    """1h trend (EMA_fast>EMA_slow) aligned to the 4h panel index. +1 up / -1 down
    / 0 unknown. Returns None if 1h data isn't available."""
    files = list(VISION.glob("*_1h.parquet"))
    if not files:
        return None
    trend = {}
    for p in files:
        sym = p.name.split("_")[0]
        if sym not in close.columns:
            continue
        df = pd.read_parquet(p).set_index("close_time")["close"].sort_index()
        ef, es = df.ewm(span=fast, adjust=False).mean(), df.ewm(span=slow, adjust=False).mean()
        t = np.sign(ef - es)
        # align: latest 1h trend as of each 4h bar (no lookahead)
        trend[sym] = t.reindex(close.index, method="ffill")
    if not trend:
        return None
    return pd.DataFrame(trend).reindex(columns=close.columns).fillna(0.0).to_numpy()


def sim_leg(p, ema, d, i, reb, stop, cfg):
    """Path-aware single-leg sim from rebalance bar i. Returns
    (leg_ret, closed_mid_frac, end_frac, entered, entry_u)."""
    # --- entry timing ---
    entry_u = 0
    if cfg.get("pullback"):
        elen, win = cfg["pullback"]
        entry_u = None
        for u in range(1, min(win, reb) + 1):
            px, em = p[i + u], ema[i + u]
            if np.isfinite(px) and np.isfinite(em) and (
                    (d > 0 and px <= em) or (d < 0 and px >= em)):
                entry_u = u
                break
        if entry_u is None:
            return 0.0, 0.0, 0.0, False, None
    ep = p[i + entry_u]
    if not np.isfinite(ep) or ep <= 0:
        return 0.0, 0.0, 0.0, False, None

    remaining, leg_ret, closed_mid, peak = 1.0, 0.0, 0.0, 0.0
    tp_done = False
    tp_lvl = cfg["partial_tp"][0] * stop if cfg.get("partial_tp") else None
    tp_frac = cfg["partial_tp"][1] if cfg.get("partial_tp") else 0.0
    tr_act = cfg["trailing"][0] * stop if cfg.get("trailing") else None
    tr_dist = cfg["trailing"][1] if cfg.get("trailing") else None

    for u in range(entry_u + 1, reb + 1):
        px = p[i + u]
        if not np.isfinite(px):
            continue
        pnl = d * (px / ep - 1.0)
        # partial take-profit
        if tp_lvl is not None and not tp_done and pnl >= tp_lvl:
            leg_ret += tp_frac * tp_lvl
            remaining -= tp_frac
            closed_mid += tp_frac
            tp_done = True
        # hard stop (all remaining)
        if pnl <= -stop:
            leg_ret += remaining * (-stop)
            closed_mid += remaining
            return leg_ret, closed_mid, 0.0, True, entry_u
        # trailing stop on the runner
        if tr_act is not None and pnl >= tr_act:
            peak = max(peak, pnl)
            if pnl <= peak - tr_dist:
                leg_ret += remaining * (peak - tr_dist)
                closed_mid += remaining
                return leg_ret, closed_mid, 0.0, True, entry_u
    # close remaining at period end (mark; carries to next rebalance)
    end_pnl = d * (p[i + reb] / ep - 1.0) if np.isfinite(p[i + reb]) else 0.0
    leg_ret += remaining * end_pnl
    return leg_ret, closed_mid, remaining, True, entry_u


def select_ext(P, i, lb, k, reb, conf, mtf):
    mom = P[i] / P[i - lb] - 1.0
    valid = np.isfinite(mom) & np.isfinite(P[i]) & np.isfinite(P[i + reb])
    if conf is not None:
        valid = valid & conf[i]
    if valid.sum() < 2 * k:
        return None
    vidx = np.where(valid)[0]
    order = vidx[np.argsort(mom[vidx])]
    longs, shorts = list(order[-k:]), list(order[:k])
    if mtf is not None:                       # direction-specific 1h agreement
        longs = [s for s in longs if mtf[i, s] > 0]
        shorts = [s for s in shorts if mtf[i, s] < 0]
    return longs, shorts


def psim_ext(P, F, EMA, rs, conf, mtf, lb, k, reb, stop, cfg, first, last):
    n_sym = P.shape[1]
    a = 0.5 / k
    prev_end = np.zeros(n_sym)
    rets, tidx = [], []
    i = max(first, lb)
    while i + reb <= last:
        sel = select_ext(P, i, lb, k, reb, conf, mtf)
        if sel is None:
            i += reb; continue
        eff = float(rs[i]) if rs is not None else 1.0
        if eff == 0.0:
            net = -xd.COST * float(np.abs(prev_end).sum())
            prev_end = np.zeros(n_sym)
            rets.append(net); tidx.append(i); i += reb; continue
        longs, shorts = sel
        legs = list(longs) + list(shorts)
        dirs = [1.0] * len(longs) + [-1.0] * len(shorts)
        target_w = np.zeros(n_sym)
        scaled_end = np.zeros(n_sym)
        raw_gross = raw_fund = mid_fee = 0.0
        for j, d in zip(legs, dirs):
            leg_ret, closed_mid, end_frac, entered, entry_u = sim_leg(
                P[:, j], EMA[:, j], d, i, reb, stop, cfg)
            if not entered:
                continue
            target_w[j] = d * a
            scaled_end[j] = d * a * end_frac * eff
            raw_gross += a * leg_ret
            fund_sum = np.nansum(F[i + (entry_u or 0) + 1:i + reb + 1, j])
            raw_fund += -(d * a) * fund_sum
            mid_fee += xd.COST * eff * a * closed_mid
        scaled_w = target_w * eff
        turnover = float(np.abs(scaled_w - prev_end).sum())
        net = eff * (raw_gross + raw_fund) - xd.COST * turnover - mid_fee
        rets.append(net); tidx.append(i)
        prev_end = scaled_end
        i += reb
    if rets and np.abs(prev_end).sum() > 0:
        rets[-1] -= xd.COST * float(np.abs(prev_end).sum())
    return np.array(rets), np.array(tidx)


def robust_ext(P, F, EMA, rs, conf, mtf, lb, k, reb, stop, cfg, tr0, tr1, n_sub=4):
    b = np.linspace(tr0, tr1, n_sub + 1).astype(int)
    sh = []
    for j in range(n_sub):
        r, _ = psim_ext(P, F, EMA, rs, conf, mtf, lb, k, reb, stop, cfg, b[j], b[j + 1])
        if len(r) >= 3:
            sh.append(xd.agg(r)["sharpe"])
    return float(np.median(sh)) if len(sh) == n_sub else -np.inf


def walk_forward_ext(P, F, EMA, rs, conf, mtf, folds, pos, grid, cfg, stop=0.20):
    oos, tr_pfs, oos_pfs, per_fold = [], [], [], []
    for a_, b_, c_, d_ in folds:
        tr0, tr1, te0, te1 = pos(a_), pos(b_), pos(c_), pos(d_)
        best, bm = None, -np.inf
        for (lb, k) in grid:
            sc = robust_ext(P, F, EMA, rs, conf, mtf, lb, k, WEEKLY, stop, cfg, tr0, tr1)
            if sc > bm:
                best, bm = (lb, k), sc
        if best is None or bm == -np.inf:
            continue
        lb, k = best
        rtr, _ = psim_ext(P, F, EMA, rs, conf, mtf, lb, k, WEEKLY, stop, cfg, tr0, tr1)
        r, _ = psim_ext(P, F, EMA, rs, conf, mtf, lb, k, WEEKLY, stop, cfg, te0, te1)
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
    print("Loading 40-symbol panel + funding + volume ...")
    close, atr, fund = xd.load_all()
    disp = xd.dispersion_scale(close)
    P = close.to_numpy(float)
    F = fund.reindex(columns=close.columns).to_numpy(float)
    EMA = close.ewm(span=6, adjust=False).mean().to_numpy()
    vol = load_volume(close)
    vavg = vol.rolling(20, min_periods=10).mean()
    conf = (vol > vavg).to_numpy()                          # volume above its 20-bar avg
    mtf = load_mtf_trend(close)
    idx = close.index
    folds = xd.gen_folds(idx)

    def pos(ts):
        return int(np.searchsorted(idx.values, np.datetime64(ts), "left"))

    grid = [(lb, k) for lb in (12, 42) for k in (3, 5)]
    layers = [
        ("baseline (disp + -20% stop)", {}, None, None),
        ("1. pullback entry (EMA6, 6b)", {"pullback": (6, 6)}, None, None),
        ("2. volume confirmation", {}, conf, None),
        ("4. partial TP +1R 40%", {"partial_tp": (1.0, 0.4)}, None, None),
        ("4. partial TP +2R 50%", {"partial_tp": (2.0, 0.5)}, None, None),
        ("5. trailing +1R act/10%", {"trailing": (1.0, 0.10)}, None, None),
    ]
    if mtf is not None:
        layers.append(("3. MTF 1h-trend align", {}, None, mtf))
    else:
        print("  (1h data not ready -> MTF layer skipped this run)\n")

    print(f"{'layer':<32}{'PF':>7}{'Sharpe':>8}{'maxDD':>8}{'+folds':>9}{'25-26 PF':>10}{'gap':>7}")
    print("-" * 81)
    base = None
    for name, cfg, c, mt in layers:
        m = walk_forward_ext(P, F, EMA, disp, c, mt, folds, pos, grid, cfg)
        if base is None:
            base = m
        flag = ""
        if name != layers[0][0]:
            better = (m["sharpe"] > base["sharpe"] or m["dd"] < base["dd"]) and m["gap"] < 0.15
            flag = "  <- BEATS" if (m["sharpe"] > base["sharpe"] and m["gap"] < 0.15) else \
                   ("  ~DD" if (m["dd"] < base["dd"] - 0.02 and m["gap"] < 0.15) else "  reject")
        print(f"{name:<32}{m['pf']:>7.2f}{m['sharpe']:>8.2f}{m['dd']:>8.1%}"
              f"{m['pos']:>5}/{m['folds']:<3}{m['rec_pf']:>10.2f}{m['gap']:>+7.2f}{flag}")
    print("\nGATE: keep a layer only if Sharpe up or DD down, gap<0.15, holds 25-26.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
