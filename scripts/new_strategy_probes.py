"""STEP-1 characterization of 3 candidate strategies (zero new data, reuse infra):
  P1 — funding-extreme filter on the listing-short (does day-1 funding predict/tighten the fade?)
  P2 — delisting bleed (do coins decline into delisting? run-into-last-bar, per-year)
  P3 — day-3->14 continuation (conditional on day1->3 drift, is there a 2nd short leg?)
Honest negatives are fine. Analysis only.
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scripts.listing_strategy as ls  # noqa: E402

FULL = Path("data_cache/vision_full")
D = ls.D
DATA_END = pd.Timestamp("2026-05-31", tz="UTC")


def spearman(a, b):
    s = pd.DataFrame({"a": a, "b": b}).dropna()
    return float(s["a"].corr(s["b"], method="spearman")) if len(s) > 5 else float("nan")


# ---------- P1: funding-extreme filter on listing-short ----------
def day1_funding_ann(sym, t0, t_entry):
    fp = FULL / f"{sym}_funding.parquet"
    if not fp.exists():
        return None
    f = pd.read_parquet(fp)
    t = pd.to_datetime(f["fundingTime"], unit="ms", utc=True)
    win = f[(t >= t0) & (t <= t_entry)]                     # funding settled by entry (causal)
    if len(win) == 0:
        return None
    return float(win["fundingRate"].mean()) * 3 * 365       # annualized


def probe_funding():
    print("=" * 72)
    print("P1 — FUNDING-EXTREME filter on listing-short (N=3, +30% stop, $5M liq)")
    print("=" * 72)
    L = [r for r in ls.load() if np.nansum(r["v"][:D]) >= 5e6 and r["n"] > 4 * D]
    annf, nets = [], []
    for r in L:
        af = day1_funding_ann(r["sym"], pd.Timestamp(r["t"][0]), pd.Timestamp(r["t"][D - 1]))
        x = ls.trade(r, 3, 0.30, 0.005)
        if af is None or x is None:
            continue
        annf.append(af); nets.append(x[0])
    annf, nets = np.array(annf), np.array(nets)
    print(f"  {len(nets)} listings with funding coverage")
    print(f"  IC(day-1 ann.funding, short net) = {spearman(annf, nets):+.3f}  "
          f"(positive => higher funding -> bigger fade/short profit)")
    # tercile comparison
    q = np.quantile(annf, [1/3, 2/3])
    lo, mid, hi = nets[annf <= q[0]], nets[(annf > q[0]) & (annf <= q[1])], nets[annf > q[1]]
    print(f"  funding terciles -> short mean net: LOW {lo.mean()*100:+.2f}% (n={len(lo)}) | "
          f"MID {mid.mean()*100:+.2f}% | HIGH {hi.mean()*100:+.2f}% (n={len(hi)})")
    print(f"  HIGH-funding %win {(hi>0).mean()*100:.0f}% vs ALL {(nets>0).mean()*100:.0f}%  "
          f"({'FILTER HELPS' if hi.mean() > nets.mean()*1.1 else 'no clear lift'})")


# ---------- P2: delisting bleed ----------
def probe_delisting():
    print("\n" + "=" * 72)
    print("P2 — DELISTING BLEED (return into last bar; short = profit if price falls)")
    print("=" * 72)
    by_h = defaultdict(list); by_year = defaultdict(list); n_del = 0
    for p in sorted(FULL.glob("*_4h.parquet")):
        df = pd.read_parquet(p).sort_values("open_time")
        if len(df) < 16 * D:
            continue
        last = pd.to_datetime(df["close_time"].iloc[-1], utc=True)
        if last >= DATA_END - pd.Timedelta(days=20):        # still trading / data-truncated, not delisted
            continue
        n_del += 1
        c = df["close"].to_numpy(float)
        for lab, nb in (("3d", 3 * D), ("7d", 7 * D), ("14d", 14 * D)):
            if len(c) > nb + 1 and c[-nb - 1] > 0 and np.isfinite(c[-nb - 1]):
                ret = c[-1] / c[-nb - 1] - 1.0                # price return INTO delisting
                by_h[lab].append(ret)
                if lab == "7d":
                    by_year[last.year].append(ret)
    print(f"  {n_del} delisted symbols detected")
    print(f"  {'horizon':<8}{'mean ret':>10}{'median':>9}{'%neg(bleed)':>13}{'short net*':>11}")
    for lab in ("3d", "7d", "14d"):
        a = np.array(by_h[lab])
        if len(a) == 0:
            continue
        short_net = -a.mean() - 0.01                          # short P&L - ~1% round-trip slip
        print(f"  -{lab:<7}{a.mean()*100:>+9.2f}%{np.median(a)*100:>+8.2f}%{(a<0).mean()*100:>11.0f}%"
              f"{short_net*100:>+10.2f}%")
    print("  per-year (7d into delisting, mean price ret / %neg / n):")
    for y in sorted(by_year):
        a = np.array(by_year[y])
        print(f"    {y}: {a.mean()*100:+6.1f}% / {(a<0).mean()*100:3.0f}% / {len(a)}")
    print("  *short net = -(mean price ret) - 1% slip. NOTE: last-bar proxy; real entry = announcement (~1-2wk earlier).")


# ---------- P3: day-3 -> continuation ----------
def _load_deep(maxbars=200):
    """Listings with DEEP post-listing history (load() caps at 84 bars / 14d)."""
    out = []
    for p in sorted(FULL.glob("*_4h.parquet")):
        df = pd.read_parquet(p).sort_values("open_time").reset_index(drop=True)
        if len(df) < 24:
            continue
        listing = pd.Timestamp(df["open_time"].iloc[0])
        if listing.tzinfo is None:
            listing = listing.tz_localize("UTC")
        if listing < pd.Timestamp("2020-02-01", tz="UTC"):
            continue
        n = min(maxbars, len(df))
        v = (df["quote_volume"] if "quote_volume" in df else df["volume"]).to_numpy(float)[:n]
        out.append(dict(c=df["close"].to_numpy(float)[:n], n=n, year=listing.year, v=v))
    return out


def probe_continuation():
    print("\n" + "=" * 72)
    print("P3 — DAY-3->14 CONTINUATION (entry at base-strategy exit bar 23, if drift down)")
    print("=" * 72)
    L = [r for r in _load_deep() if np.nansum(r["v"][:D]) >= 5e6 and r["n"] > 23 + 7 * D]
    eb1, cov1 = D - 1, (D - 1) + 3 * D                        # day-1 close, base N=3 exit (bar 23)
    drift_down, drift_up = defaultdict(list), defaultdict(list)
    for r in L:
        c = r["c"]
        drift = c[cov1] / c[eb1] - 1.0                        # base-strategy holding return
        for lab, k in (("+3d", cov1 + 3 * D), ("+7d", cov1 + 7 * D), ("+11d", cov1 + 11 * D)):
            if r["n"] <= k or c[cov1] <= 0:
                continue
            fwd = c[k] / c[cov1] - 1.0                        # continuation fwd return
            (drift_down if drift < 0 else drift_up)[lab].append(fwd)
    print("  conditional on day1->3 DRIFT DOWN (base short worked):")
    print(f"    {'horizon':<8}{'fwd mean':>10}{'%neg(continues)':>17}{'short net*':>11}{'n':>6}")
    for lab in ("+3d", "+7d", "+11d"):
        a = np.array(drift_down[lab])
        if len(a):
            print(f"    {lab:<8}{a.mean()*100:>+9.2f}%{(a<0).mean()*100:>15.0f}%"
                  f"{(-a.mean()-0.01)*100:>+10.2f}%{len(a):>6}")
    print("  (vs drift-UP listings, +7d fwd mean: "
          f"{np.mean(drift_up['+7d'])*100:+.2f}%) — is the fade front-loaded or does it continue?")
    print("  *short net = -(fwd mean) - 1% slip.")


def main() -> int:
    probe_funding()
    probe_delisting()
    probe_continuation()
    print("\nGATE: real structure = consistent sign + recent-regime intact + beats ~1% slip.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
