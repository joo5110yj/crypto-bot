"""Lift breadth XS momentum Sharpe (~0.6 -> ~1.0) via regime/timing filters.

Tests four filters as causal exposure overlays on the funding-inclusive,
breadth weekly/40 strategy. Anti-overfit discipline: every filter signal uses a
trailing percentile (shift(1) -> strictly past data), thresholds are fixed
A-PRIORI (NOT tuned to the 2024 trough), and each is validated OOS across ALL
21 folds via purged walk-forward with robust (median sub-block) config selection.

Target = SHARPE and max DD (PF 1.4 is already there). Gates: Sharpe>0.8, DD<25%,
funding-net PF>1.2, edge intact 2025-26, helps a MAJORITY of folds, gap<0.15.
Analysis only; nothing wired.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logging.disable(logging.INFO)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analysis.cross_sectional import (  # noqa: E402
    CrossSectionalBacktester, XSConfig, build_funding_panel, build_panels,
)

VISION = Path("data_cache/vision")
WEEKLY = 7 * 6
PPY = 6 * 365 / WEEKLY          # weekly periods/year (~52)


def load_all():
    syms = sorted(p.name.split("_")[0] for p in VISION.glob("*_4h.parquet"))
    data, fdata = {}, {}
    for s in syms:
        data[s] = {"4h": pd.read_parquet(VISION / f"{s}_4h.parquet")}
        fp = VISION / f"{s}_funding.parquet"
        fdata[s] = pd.read_parquet(fp) if fp.exists() else None
    close, atr = build_panels(data, "4h")
    return close, atr, build_funding_panel(fdata, close.index)


# ---- causal regime signals (each value uses only data <= its bar) ----
def ew_index(close):
    return (1 + close.pct_change().mean(axis=1).fillna(0)).cumprod()

def dispersion_scale(close, lb=6, win=60, pct=0.40):
    disp = close.pct_change(lb).std(axis=1)
    thr = disp.shift(1).rolling(win, min_periods=20).quantile(pct)
    return (disp >= thr).astype(float).fillna(1.0).to_numpy()

def trend_scale(close, T=42, win=60, pct=0.40):
    idx = ew_index(close)
    tr = (idx / idx.shift(T) - 1).abs()
    thr = tr.shift(1).rolling(win, min_periods=20).quantile(pct)
    return (tr >= thr).astype(float).fillna(1.0).to_numpy()

def volregime_scale(close, vlb=20, win=120, pct=0.80):
    mktvol = close.pct_change().rolling(vlb).std().mean(axis=1)
    thr = mktvol.shift(1).rolling(win, min_periods=30).quantile(pct)
    return (mktvol < thr).astype(float).fillna(1.0).to_numpy()   # sit out worst-quintile vol


def gen_folds(index, tr=12, te=3, st=3):
    s, e = index.min().normalize(), index.max()
    out, cur = [], s
    while True:
        a, b = cur, cur + pd.DateOffset(months=tr)
        c, d = b, b + pd.DateOffset(months=te)
        if d > e:
            break
        out.append((a, b, c, d)); cur = cur + pd.DateOffset(months=st)
    return out


def agg(r):
    if len(r) == 0:
        return dict(n=0, pf=0.0, exp=0.0, sharpe=0.0, dd=0.0)
    w, l = r[r > 0].sum(), -r[r < 0].sum()
    eq = np.cumprod(1 + r); peak = np.maximum.accumulate(eq)
    return dict(n=len(r), pf=float(w / l) if l > 0 else float("inf"), exp=float(r.mean()),
                sharpe=float(r.mean() / r.std() * np.sqrt(PPY)) if r.std() > 0 else 0.0,
                dd=float(((peak - eq) / peak).max()))


def robust(bt, close, atr, fund, rscale, cfg, tr0, tr1, n_sub=4):
    b = np.linspace(tr0, tr1, n_sub + 1).astype(int)
    sh = []
    for j in range(n_sub):
        m = bt.run(close, atr, cfg, start_idx=b[j], end_idx=b[j + 1],
                   funding_panel=fund, regime_scale=rscale).metrics
        if m.get("n_periods", 0) >= 3:
            sh.append(m["sharpe"])
    return float(np.median(sh)) if len(sh) == n_sub else -np.inf


def walk_forward(close, atr, fund, folds, pos, rscale=None, confirm=None):
    bt = CrossSectionalBacktester(cost_mode="taker")
    grid = [XSConfig(lb, k, WEEKLY, confirm_lookback=confirm) for lb in (12, 42) for k in (3, 5)]
    oos, tr_pfs, oos_pfs, per_fold = [], [], [], []
    for a, b, c, d in folds:
        tr0, tr1, te0, te1 = pos(a), pos(b), pos(c), pos(d)
        best, bm = None, -np.inf
        for cfg in grid:
            sc = robust(bt, close, atr, fund, rscale, cfg, tr0, tr1)
            if sc > bm:
                best, bm = cfg, sc
        if best is None or bm == -np.inf:
            continue
        trm = agg(bt.run(close, atr, best, start_idx=tr0, end_idx=tr1, funding_panel=fund, regime_scale=rscale).period_returns)
        r = bt.run(close, atr, best, start_idx=te0, end_idx=te1, funding_panel=fund, regime_scale=rscale).period_returns
        oos.append(r); tr_pfs.append(trm["pf"]); oos_pfs.append(agg(r)["pf"])
        per_fold.append((c, agg(r)))
    allr = np.concatenate(oos) if oos else np.array([])
    m = agg(allr)
    ftr = [p for p in tr_pfs if np.isfinite(p)]; foos = [p for p in oos_pfs if np.isfinite(p)]
    m["gap"] = (np.median(ftr) - np.median(foos)) if ftr and foos else float("nan")
    m["pos"] = sum(1 for _, fm in per_fold if fm["exp"] > 0)
    m["folds"] = len(per_fold)
    rec = [fm for ts, fm in per_fold if ts >= pd.Timestamp("2025-01-01", tz="UTC")]
    m["rec_pf"] = float(np.mean([fm["pf"] for fm in rec])) if rec else float("nan")
    m["per_fold"] = per_fold
    return m


def main() -> int:
    print("Loading 40-symbol panel + funding ...")
    close, atr, fund = load_all()
    folds = gen_folds(close.index)
    idx = close.index

    def pos(ts):
        return int(np.searchsorted(idx.values, np.datetime64(ts), "left"))

    print(f"  {close.shape[1]} symbols, {idx.min().date()} → {idx.max().date()}, {len(folds)} folds\n")

    scenarios = [
        ("baseline (no filter)", None, None),
        ("1. dispersion sit-out", dispersion_scale(close), None),
        ("2. trend-strength gate", trend_scale(close), None),
        ("3. momentum-quality", None, 21),       # confirm sign over ~half lookback
        ("4. vol-regime sit-out", volregime_scale(close), None),
        ("1+3 dispersion+momqual", dispersion_scale(close), 21),
    ]
    print(f"{'filter':<26}{'PF':>7}{'Sharpe':>8}{'maxDD':>8}{'+folds':>8}{'25-26 PF':>10}{'gap':>7}")
    print("-" * 76)
    base = None
    for name, rs, cf in scenarios:
        m = walk_forward(close, atr, fund, folds, pos, rscale=rs, confirm=cf)
        if base is None:
            base = m
        print(f"{name:<26}{m['pf']:>7.2f}{m['sharpe']:>8.2f}{m['dd']:>8.1%}"
              f"{m['pos']:>4}/{m['folds']:<3}{m['rec_pf']:>10.2f}{m['gap']:>+7.2f}")

    print("\n" + "=" * 76)
    print("GATES: Sharpe>0.8, maxDD<25%, PF>1.2, edge intact 25-26, helps majority folds, gap<0.15")
    print("=" * 76)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
