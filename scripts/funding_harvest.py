"""STEP 1 — delta-neutral funding-harvest profitability probe (carry, not prediction).

The trade: when a perp has POSITIVE funding, SHORT the perp (margin only, NO borrow)
and LONG spot (cash, NO borrow) -> delta-neutral, collect funding every 8h. This
sidesteps the borrow constraint that killed the momentum short (that needed to short
losers; this only shorts the perp leg, always available, and buys spot).

Core question (the GATE): on HEDGEABLE symbols (liquid perp => liquid spot exists),
is the funding harvested RELIABLY POSITIVE after real costs?
  - costs: round-trip taker fees on BOTH legs (perp + spot) + slippage, charged on turnover
  - borrow/hedgeability: restrict to top-N liquid (these have tradeable spot); positive
    funding only (negative-funding harvest would need a spot SHORT = borrow = excluded)
  - basis/tracking risk: the hedge P&L over a hold = change in perp-spot basis (mean-
    reverting noise, ~zero expected); measured separately if the gate passes (need index
    /spot data). Here we probe the EXPECTED carry = funding - fees. Basis = risk caveat.

HARD GATE: if net-of-fee carry isn't reliably positive on liquid symbols, STOP.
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
from src.analysis.cross_sectional import build_funding_panel  # noqa: E402

FULL = Path("data_cache/vision_full")
WEEKLY = xd.WEEKLY
PPY = 6 * 365 / WEEKLY                      # ~52 weekly periods/yr
# round-trip cost per $1 deployed: perp (fee+slip) + spot (fee+slip), one way each leg
PERP_OW = 0.0004 + 0.0003
SPOT_OW = 0.00075 + 0.0003
ONE_WAY = PERP_OW + SPOT_OW                  # ~0.175% one way (both legs)


def load_funding_panel(close):
    fdata = {}
    for p in FULL.glob("*_funding.parquet"):
        sym = p.name.split("_")[0]
        if sym in close.columns:
            fdata[sym] = pd.read_parquet(p)
    return build_funding_panel(fdata, close.index).reindex(columns=close.columns).to_numpy(float)


def harvest(F, elig, idx, top_m, one_way, positive_only=True):
    """Weekly delta-neutral funding harvest on the top-M highest-funding hedgeable
    symbols. Returns (net, gross, turnover, period_start_idx, chosen_lists)."""
    n_bars, n_sym = F.shape
    prev = np.zeros(n_sym)
    net, gross, turn, tidx, chosen_all = [], [], [], [], []
    i = WEEKLY
    while i + WEEKLY <= n_bars - 1:
        trail = np.nansum(F[i - WEEKLY:i], axis=0)          # funding known AT i (causal)
        coming = np.nansum(F[i:i + WEEKLY], axis=0)         # funding collected if held
        cand = np.where(elig[i] & np.isfinite(trail) & (trail > 0 if positive_only else True))[0]
        tidx.append(i)
        if len(cand) == 0:
            net.append(-one_way * np.abs(prev).sum()); gross.append(0.0)
            turn.append(np.abs(prev).sum()); chosen_all.append([]); prev = np.zeros(n_sym); i += WEEKLY; continue
        chosen = cand[np.argsort(trail[cand])[::-1][:top_m]]
        w = np.zeros(n_sym); w[chosen] = 1.0 / len(chosen)
        g = float(np.nansum(w * coming))
        to = float(np.abs(w - prev).sum())
        net.append(g - one_way * to); gross.append(g); turn.append(to)
        chosen_all.append(list(chosen)); prev = w; i += WEEKLY
    return np.array(net), np.array(gross), np.array(turn), np.array(tidx), chosen_all


def stats(r):
    if len(r) == 0 or r.std() == 0:
        return dict(ann=0, sharpe=0, pos=0, n=len(r))
    return dict(ann=float(r.mean() * PPY), sharpe=float(r.mean() / r.std() * np.sqrt(PPY)),
                pos=float((r > 0).mean()), n=len(r))


def main() -> int:
    print("Loading funding + liquidity panels ...")
    close, dvol = load_close_and_dollar_vol()
    F = load_funding_panel(close)
    idx = close.index
    elig = eligibility(dvol, 50)            # hedgeable = top-50 liquid (have spot)
    print(f"  {close.shape[1]} symbols, {idx.min().date()} → {idx.max().date()}\n")

    # funding persistence IC (can you predict the carry you'll collect?)
    tr_all, co_all = [], []
    i = WEEKLY
    while i + WEEKLY <= F.shape[0] - 1:
        m = elig[i]
        tr_all.append(np.nansum(F[i - WEEKLY:i], axis=0)[m])
        co_all.append(np.nansum(F[i:i + WEEKLY], axis=0)[m])
        i += WEEKLY
    tr = np.concatenate(tr_all); co = np.concatenate(co_all)
    ok = np.isfinite(tr) & np.isfinite(co)
    ic = float(pd.Series(tr[ok]).corr(pd.Series(co[ok]), method="spearman"))
    print(f"Funding persistence IC (trailing-wk vs next-wk, hedgeable): {ic:+.3f}  "
          f"(high => harvest is predictable)\n")

    print(f"{'config':<34}{'gross/yr':>9}{'net/yr':>8}{'Sharpe':>8}{'+wks':>7}{'turn':>7}")
    print("-" * 73)
    for label, m, ow in [
        ("top-5 (gross, no fees)", 5, 0.0),
        ("top-5 liquid +funding", 5, ONE_WAY),
        ("top-10 liquid +funding", 10, ONE_WAY),
        ("top-20 liquid +funding", 20, ONE_WAY),
        ("top-10 (HALF fees, maker)", 10, ONE_WAY * 0.5),
    ]:
        net, gross, turn, ti, ch = harvest(F, elig, idx, m, ow)
        sn, sg = stats(net), stats(gross)
        print(f"{label:<34}{sg['ann']*100:>8.1f}%{sn['ann']*100:>7.1f}%{sn['sharpe']:>8.2f}"
              f"{sn['pos']*100:>6.0f}%{turn.mean():>7.2f}")

    # --- per-year (regime dependence — the key honesty check) for top-10 taker ---
    net, gross, turn, ti, ch = harvest(F, elig, idx, 10, ONE_WAY)
    years = pd.to_datetime(idx.values[ti], utc=True).year
    print("\nper-year net carry (top-10 liquid, taker) — is it ALL the 2021 bull?")
    print(f"  {'year':<6}{'net/yr':>8}{'+wks':>7}{'gross/yr':>10}")
    for y in sorted(set(years)):
        msk = years == y
        sy = stats(net[msk])
        print(f"  {y:<6}{net[msk].mean()*PPY*100:>7.1f}%{(net[msk]>0).mean()*100:>6.0f}%"
              f"{gross[msk].mean()*PPY*100:>9.1f}%")

    # --- concentration: which symbols, how spread ---
    from collections import Counter
    cnt = Counter()
    for c in ch:
        for j in c:
            cnt[close.columns[j]] += 1
    n_periods = sum(1 for c in ch if c)
    top = cnt.most_common(10)
    print(f"\nconcentration: {len(cnt)} distinct symbols harvested over {n_periods} weeks; "
          f"most frequent: {', '.join(f'{s}({n})' for s, n in top[:8])}")

    print(f"\nfees: perp {PERP_OW*100:.3f}% + spot {SPOT_OW*100:.3f}% one-way/leg "
          f"(round-trip ~{ONE_WAY*2*100:.2f}%).")
    print("CAVEAT: funding-only (basis/tracking NOT yet included -> real Sharpe lower; needs index/spot).")
    print("GATE: net/yr reliably positive (>~3-5%) with decent Sharpe & high +wks on liquid symbols.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
