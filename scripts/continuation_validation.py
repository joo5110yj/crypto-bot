"""STEP-2 adversarial validation of the DAY-3->+Nd CONTINUATION leg.

Trade: at the base listing-short's exit (bar 23 = day-1-close + 3d), IF the listing
drifted DOWN through day-3 (base short worked), open a fresh SHORT; hold N days with
a +stop. Net of fees + 0.5%/side slippage. Same gates as the base listing-short:
per-year (recent-regime 2025-26), PBO/CSCV, Deflated Sharpe, plateau, CPCV, nulls.

Honest question: does this conditional 2nd leg add a real, recent-regime-intact edge,
or is it a 2022-style artifact / just diluted base momentum? Analysis only.
"""
from __future__ import annotations

import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.listing_validation import gate_pbo_cpcv, gate_dsr  # noqa: E402

FULL = Path("data_cache/vision_full")
D, FEE, SLIP = 6, 0.0004, 0.005
EB1, COV1 = D - 1, (D - 1) + 3 * D          # day-1 close (5), base-strategy exit (23)
HOLDS, STOPS = [3, 5, 7], [0.20, 0.30]
CANON_H, CANON_S = 7, 0.30


def load_deep(maxbars=200):
    out = []
    for p in sorted(FULL.glob("*_4h.parquet")):
        df = pd.read_parquet(p).sort_values("open_time").reset_index(drop=True)
        if len(df) < COV1 + 7 * D + 2:
            continue
        listing = pd.Timestamp(df["open_time"].iloc[0])
        if listing.tzinfo is None:
            listing = listing.tz_localize("UTC")
        if listing < pd.Timestamp("2020-02-01", tz="UTC"):
            continue
        n = min(maxbars, len(df))
        v = (df["quote_volume"] if "quote_volume" in df else df["volume"]).to_numpy(float)[:n]
        if np.nansum(v[:D]) < 5e6:           # $5M day-1 liquidity (tradeable subset)
            continue
        out.append(dict(c=df["close"].to_numpy(float)[:n], o=df["open"].to_numpy(float)[:n],
                        h=df["high"].to_numpy(float)[:n], n=n, year=listing.year,
                        t=pd.to_datetime(df["close_time"].to_numpy()[:n], utc=True)))
    return out


def cont_trade(r, hold, stop, slip=SLIP, entry_bar=COV1, require_drift=True):
    c, h, o = r["c"], r["h"], r["o"]
    xb = entry_bar + hold * D
    if r["n"] <= xb or not (c[EB1] > 0 and c[entry_bar] > 0):
        return None
    if require_drift and (c[COV1] / c[EB1] - 1.0) >= 0:      # only confirmed-down listings
        return None
    entry = c[entry_bar]
    sp = entry * (1 + stop) if stop else np.inf
    exit_fill = c[xb]
    for u in range(entry_bar + 1, xb + 1):
        if h[u] >= sp:
            exit_fill = max(sp, o[u]) if o[u] > sp else sp
            break
    return (entry - exit_fill) / entry - 2 * slip - 2 * FEE


def main() -> int:
    L = load_deep()
    cfgs = [(hd, st) for hd in HOLDS for st in STOPS]
    # common-obs matrix over drift-down listings
    M = np.full((len(L), len(cfgs)), np.nan)
    for i, r in enumerate(L):
        for j, (hd, st) in enumerate(cfgs):
            x = cont_trade(r, hd, st)
            if x is not None:
                M[i, j] = x
    keep = np.isfinite(M).all(axis=1)
    Lk = [L[i] for i in range(len(L)) if keep[i]]
    M = M[keep]
    print(f"Continuation STEP-2 — {len(L)} liquid listings, {M.shape[0]} drift-down (common-obs), "
          f"{len(cfgs)} (hold,stop) configs\n")

    # ---- per-year (canonical hold=7, stop=30%) ----
    jc = cfgs.index((CANON_H, CANON_S))
    by_year = defaultdict(list)
    for i, r in enumerate(Lk):
        by_year[r["year"]].append(M[i, jc])
    print(f"PER-YEAR (hold={CANON_H}d, stop={int(CANON_S*100)}%, slip {SLIP:.1%}/side):")
    for y in sorted(by_year):
        a = np.array(by_year[y])
        print(f"  {y}: net {a.mean()*100:+6.2f}% | %win {(a>0).mean()*100:3.0f}% | n={len(a)}")
    rec = np.concatenate([np.array(by_year[y]) for y in by_year if y >= 2025]) if any(y >= 2025 for y in by_year) else np.array([])
    print(f"  -> 2025-26: net {rec.mean()*100:+.2f}% | %win {(rec>0).mean()*100:.0f}% | n={len(rec)} "
          f"({'POSITIVE' if len(rec) and rec.mean() > 0 else 'NEG/flat'})")

    # ---- PBO/CSCV + CPCV + DSR (reuse base gates) ----
    print("\nADVERSARIAL GATES:")
    pbo, oos_dist, jstar = gate_pbo_cpcv(M, cfgs)
    print(f"  PBO = {pbo:.2f} ({'PASS' if pbo <= 0.5 else 'FAIL'})  | best cfg = hold {cfgs[jstar][0]}d stop {int(cfgs[jstar][1]*100)}%")
    od = oos_dist[np.isfinite(oos_dist)]
    print(f"  CPCV OOS Sharpe across splits: mean {od.mean():+.3f}, %positive {(od>0).mean()*100:.0f}%, 5th pct {np.percentile(od,5):+.3f}")
    dsr, SR, sk, ku = gate_dsr(M, cfgs, jstar, n_trials_full=len(cfgs))
    for label, (sr, sr0, d) in dsr.items():
        print(f"  DSR ({label}): per-trade SR {sr:.3f}, SR0 {sr0:.3f}, DSR {d:.3f} ({'significant' if d>0.95 else 'NOT sig'})")

    # ---- plateau (hold x stop) ----
    print("  plateau (mean net % by hold x stop):")
    pos = 0
    for hd in HOLDS:
        row = []
        for st in STOPS:
            nets = [cont_trade(r, hd, st) for r in L]
            nets = np.array([x for x in nets if x is not None])
            row.append(nets.mean()); pos += int(nets.mean() > 0)
        print(f"    hold {hd}d: " + " ".join(f"stop{int(s*100)}%={v*100:+.2f}%" for s, v in zip(STOPS, row)))
    print(f"    -> {pos}/{len(cfgs)} cells positive ({'PLATEAU' if pos == len(cfgs) else 'uneven'})")

    # ---- nulls ----
    rng = random.Random(11)
    real = np.array([x for x in (cont_trade(r, CANON_H, CANON_S) for r in L) if x is not None])
    # Null A: drift condition removed (short bar 23 UNCONDITIONALLY) — does the filter add value?
    uncond = np.array([x for x in (cont_trade(r, CANON_H, CANON_S, require_drift=False) for r in L) if x is not None])
    # Null B: random entry bar (shuffled timing) on drift-down listings
    nb = []
    for _ in range(1500):
        ms = []
        for r in L:
            if (r["c"][COV1] / r["c"][EB1] - 1.0) >= 0:
                continue
            hi = r["n"] - CANON_H * D - 1
            if hi <= D:
                continue
            x = cont_trade(r, CANON_H, CANON_S, entry_bar=rng.randint(D, hi), require_drift=False)
            if x is not None:
                ms.append(x)
        if ms:
            nb.append(np.mean(ms))
    nb = np.array(nb)
    print("\nNULLS (canonical hold=7, stop=30%):")
    print(f"  real (drift-down, bar-23 entry): mean {real.mean()*100:+.2f}% | %win {(real>0).mean()*100:.0f}% | n={len(real)}")
    print(f"  vs UNCONDITIONAL bar-23 (no drift filter): mean {uncond.mean()*100:+.2f}%  "
          f"({'drift filter ADDS value' if real.mean() > uncond.mean()+0.002 else 'filter adds little'})")
    print(f"  vs SHUFFLED-timing (random entry bar): null mean {nb.mean()*100:+.2f}% +/-{nb.std()*100:.2f}; "
          f"p(null>=real)={float((nb>=real.mean()).mean()):.3f} "
          f"({'BEATS timing null' if (nb>=real.mean()).mean()<0.05 else 'no timing edge'})")

    print("\nGATE: 2025-26 net>0, PBO<=0.5, DSR sig, plateau, beats nulls, drift-filter adds value.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
