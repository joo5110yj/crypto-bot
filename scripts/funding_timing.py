"""STEP 2 — funding-spike timing overlay + BASIS-inclusive net carry.

Thesis: passive harvest bleeds in calm/bear (Addendum 10). Instead harvest
OPPORTUNISTICALLY — enter the delta-neutral carry (short perp + long spot) only
when funding has spiked to an extreme (cascade proxy), sit in CASH otherwise.

Now measures the REAL net, including what funding-only missed:
  * BASIS / tracking P&L = index_return - perp_return over the hold (the hedge is
    not perfect; perp-spot basis moves). Index = the perp's spot reference.
  * both legs' fees on turnover (perp + spot, ~0.35% round-trip).

PRIMARY GATE (recent regime): net-positive in 2025-26 after fees AND basis,
Sharpe > 0.8. Full-sample is inflated by the dead 2021 bull and is NOT the gate.
Analysis only.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scripts.xs_dd as xd  # noqa: E402
from scripts.xs_liquidity import eligibility, load_close_and_dollar_vol  # noqa: E402
from scripts.funding_harvest import load_funding_panel, ONE_WAY, PPY  # noqa: E402

FULL = Path("data_cache/vision_full")
WEEKLY = xd.WEEKLY
N_CAP = 10                      # capacity: up to 10 positions; idle slots = cash


def load_index_panel(close):
    idx = {}
    for p in FULL.glob("*_index.parquet"):
        sym = p.name.split("_")[0]
        if sym in close.columns:
            idx[sym] = pd.read_parquet(p).set_index("close_time")["close"]
    panel = pd.DataFrame(idx).reindex(index=close.index, columns=close.columns)
    return panel.to_numpy(float), len(idx)


def run(P, IDX, F, elig, ann_thresh, one_way=ONE_WAY):
    """Timed harvest: each week deploy (up to N_CAP) hedgeable symbols whose
    annualized trailing funding exceeds `ann_thresh`; cash otherwise. Returns net
    weekly returns (fees+basis incl), period idx, gross-funding, basis, deploy frac."""
    n_bars, n_sym = P.shape
    prev = np.zeros(n_sym)
    net, tidx, gfund, gbasis, dep = [], [], [], [], []
    i = WEEKLY
    while i + WEEKLY <= n_bars - 1:
        trail = np.nansum(F[i - WEEKLY:i], axis=0) * PPY            # annualized, causal
        coming = np.nansum(F[i:i + WEEKLY], axis=0)                 # funding collected
        hedgeable = elig[i] & np.isfinite(P[i]) & np.isfinite(P[i + WEEKLY]) \
            & np.isfinite(IDX[i]) & np.isfinite(IDX[i + WEEKLY])    # need index to hedge
        cand = np.where(hedgeable & (trail > ann_thresh))[0]
        tidx.append(i)
        if len(cand) == 0:
            fee = one_way * np.abs(prev).sum()
            net.append(-fee); gfund.append(0.0); gbasis.append(0.0); dep.append(0.0)
            prev = np.zeros(n_sym); i += WEEKLY; continue
        chosen = cand[np.argsort(trail[cand])[::-1][:N_CAP]]
        w = np.zeros(n_sym); w[chosen] = 1.0 / N_CAP               # idle slots = cash
        perp_ret = P[i + WEEKLY, chosen] / P[i, chosen] - 1.0
        idx_ret = IDX[i + WEEKLY, chosen] / IDX[i, chosen] - 1.0
        basis = idx_ret - perp_ret                                 # long spot - short perp
        f = float(np.nansum(w[chosen] * coming[chosen]))
        b = float(np.nansum(w[chosen] * basis))
        to = float(np.abs(w - prev).sum())
        net.append(f + b - one_way * to)
        gfund.append(f); gbasis.append(b); dep.append(len(chosen) / N_CAP)
        prev = w; i += WEEKLY
    return (np.array(net), np.array(tidx), np.array(gfund), np.array(gbasis), np.array(dep))


def per_year(net, tidx, idx):
    years = pd.to_datetime(idx.values[tidx], utc=True).year
    out = {}
    for y in sorted(set(years)):
        r = net[years == y]
        sh = float(r.mean() / r.std() * np.sqrt(PPY)) if len(r) > 1 and r.std() > 0 else 0.0
        out[y] = (r.mean() * PPY, (r > 0).mean(), sh)
    return out


def sharpe(r):
    return float(r.mean() / r.std() * np.sqrt(PPY)) if len(r) > 1 and r.std() > 0 else 0.0


def main() -> int:
    print("Loading perp + index + funding + liquidity ...")
    close, dvol = load_close_and_dollar_vol()
    IDX, nidx = load_index_panel(close)
    F = load_funding_panel(close)
    P = close.to_numpy(float)
    elig = eligibility(dvol, 50)
    idx = close.index
    print(f"  {close.shape[1]} perp syms, {nidx} with index, funding loaded\n")

    configs = [("passive (T=0, always-on)", 0.0),
               ("timed ann-funding > 20%", 0.20),
               ("timed ann-funding > 40%", 0.40),
               ("timed ann-funding > 60%", 0.60),
               ("timed ann-funding > 100%", 1.00)]
    rows = {}
    for label, T in configs:
        net, ti, gf, gb, dep = run(P, IDX, F, elig, T)
        rows[label] = (net, ti, gf, gb, dep)

    print("FULL-SAMPLE (basis+fees incl) — NOT the gate, shown for context:")
    print(f"  {'config':<30}{'net/yr':>8}{'Sharpe':>8}{'+wks':>7}{'deploy':>8}{'basis/yr':>10}")
    for label, T in configs:
        net, ti, gf, gb, dep = rows[label]
        print(f"  {label:<30}{net.mean()*PPY*100:>7.1f}%{sharpe(net):>8.2f}"
              f"{(net>0).mean()*100:>6.0f}%{dep.mean()*100:>7.0f}%{gb.mean()*PPY*100:>9.1f}%")

    print("\n" + "=" * 78)
    print("PRIMARY GATE — 2025-26 net (basis+fees incl), Sharpe>0.8:")
    print("=" * 78)
    print(f"  {'config':<30}{'2025/yr':>9}{'2026/yr':>9}{'25-26 Sh':>10}{'25-26 net':>11}")
    for label, T in configs:
        net, ti, gf, gb, dep = rows[label]
        years = pd.to_datetime(idx.values[ti], utc=True).year
        recent = net[years >= 2025]
        py = per_year(net, ti, idx)
        n25 = py.get(2025, (0,))[0] * 100
        n26 = py.get(2026, (0,))[0] * 100
        rsh = sharpe(recent)
        rann = recent.mean() * PPY * 100
        gate = "PASS" if (rann > 0 and rsh > 0.8) else "fail"
        print(f"  {label:<30}{n25:>8.1f}%{n26:>8.1f}%{rsh:>10.2f}{rann:>9.1f}%  {gate}")

    print("\nfull per-year (best timed config, ann-funding>40%):")
    net, ti, gf, gb, dep = rows["timed ann-funding > 40%"]
    for y, (a, pw, sh) in per_year(net, ti, idx).items():
        print(f"  {y}: net {a*100:+6.1f}%/yr  +wks {pw*100:3.0f}%  Sharpe {sh:+.2f}")
    print("\nGATE: recent (2025-26) net>0 AND Sharpe>0.8 after fees+basis. Full-sample inflated by 2021.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
