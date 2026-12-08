"""Adversarial validation of the LISTING-SHORT edge — applying the spec's Section-8
gates (cascade_reversal_strategy_spec.md) to our one real lead. Goal: PROVE IT IS
NOT robust; deploy only the residue that refuses to die.

Gates: (1) PBO via CSCV, (2) Deflated Sharpe Ratio, (3) parameter plateau,
(4) CPCV OOS distribution, (5) cost-adjusted random + shuffled-timing nulls.

Universe: fresh listings, point-in-time, $5M day-1-vol liquid subset, fees + 0.5%
slippage/side. Analysis only. Per-trade returns (each fresh listing = one short).
"""
from __future__ import annotations

import itertools
import math
import random
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scripts.listing_strategy as ls  # noqa: E402

PHI = NormalDist().cdf
PHI_INV = NormalDist().inv_cdf
D, FEE, SLIP = ls.D, ls.FEE, 0.005
FULL = Path("data_cache/vision_full")
N_GRID = [1, 3, 7]
STOP_GRID = [0.0, 0.08, 0.12, 0.30]      # incl the DEPLOYED +30% stop
CANON = (3, 0.30)                         # the ACTUAL deployed config


def moments(x):
    mu, sd = x.mean(), x.std()
    if sd == 0:
        return mu, sd, 0.0, 3.0
    z = (x - mu) / sd
    return mu, sd, float((z**3).mean()), float((z**4).mean())


def build_matrix(L):
    cfgs = [(n, s) for n in N_GRID for s in STOP_GRID]
    M = np.full((len(L), len(cfgs)), np.nan)
    for i, r in enumerate(L):
        for j, (n, s) in enumerate(cfgs):
            x = ls.trade(r, n, s, SLIP)
            if x is not None:
                M[i, j] = x[0]
    keep = np.isfinite(M).all(axis=1)
    return M[keep], cfgs, keep


def short_at(c, o, h, l, eb, N, stop, slip=SLIP):
    xb = eb + N * D
    if eb < 1 or xb >= len(c) or not (c[eb] > 0):
        return None
    entry = c[eb]
    sp = entry * (1 + stop) if stop else np.inf
    exit_fill = c[xb]
    for u in range(eb + 1, xb + 1):
        if h[u] >= sp:
            exit_fill = max(sp, o[u]) if o[u] > sp else sp
            break
    return (entry - exit_fill) / entry - 2 * slip - 2 * FEE


def gate_pbo_cpcv(M, cfgs, S=10):
    T = M.shape[0]
    blocks = np.array_split(np.arange(T), S)
    sr = lambda a: a.mean(0) / np.where(a.std(0) > 0, a.std(0), np.nan)
    logits, oos_chosen = [], []
    full_sr = sr(M)
    jstar = int(np.nanargmax(full_sr))
    for trb in itertools.combinations(range(S), S // 2):
        teb = [b for b in range(S) if b not in trb]
        tr = np.concatenate([blocks[b] for b in trb])
        te = np.concatenate([blocks[b] for b in teb])
        is_sr, oos_sr = sr(M[tr]), sr(M[te])
        c = int(np.nanargmax(is_sr))
        r = (np.sum(oos_sr <= oos_sr[c]) ) / len(cfgs)     # relative OOS rank of IS-best
        r = min(max(r, 1e-6), 1 - 1e-6)
        logits.append(math.log(r / (1 - r)))
        oos_chosen.append(oos_sr[jstar])                   # CPCV: chosen config OOS dist
    logits = np.array(logits)
    pbo = float((logits <= 0).mean())
    return pbo, np.array(oos_chosen), jstar


def gate_dsr(M, cfgs, jstar, n_trials_full):
    sr_per = M.mean(0) / np.where(M.std(0) > 0, M.std(0), np.nan)
    SR = float(sr_per[jstar])
    ret = M[:, jstar]
    _, _, sk, ku = moments(ret)
    Nobs = len(ret)
    V = float(np.nanvar(sr_per))                           # variance of SR across trials
    e, emc = math.e, 0.5772156649
    def sr0(nt):
        return math.sqrt(V) * ((1 - emc) * PHI_INV(1 - 1.0 / nt) + emc * PHI_INV(1 - 1.0 / (nt * e)))
    out = {}
    for label, nt in [("grid 12", len(cfgs)), (f"all {n_trials_full}", n_trials_full)]:
        SR0 = sr0(nt)
        denom = math.sqrt(max(1 - sk * SR + (ku - 1) / 4 * SR**2, 1e-9))
        dsr = PHI((SR - SR0) * math.sqrt(Nobs - 1) / denom)
        out[label] = (SR, SR0, dsr)
    return out, SR, sk, ku


def gate_plateau(allL):
    print(f"  {'floor':>8} | " + " ".join(f"N={n},s={int(s*100) if s else 0:>2}" for n in N_GRID for s in STOP_GRID))
    grids = {}
    for floor in (1e6, 5e6, 20e6):
        Lf = [r for r in allL if np.nansum(r["v"][:D]) >= floor]
        row = []
        for n in N_GRID:
            for s in STOP_GRID:
                nets = [ls.trade(r, n, s, SLIP) for r in Lf]
                nets = [x[0] for x in nets if x is not None]
                row.append(np.mean(nets) if nets else float("nan"))
        grids[floor] = np.array(row)
        print(f"  ${floor/1e6:>5.0f}M | " + " ".join(f"{v*100:>+6.2f}" for v in row))
    allv = np.concatenate([g for g in grids.values()])
    allv = allv[np.isfinite(allv)]
    pos = (allv > 0).mean()
    cv = allv.std() / abs(allv.mean()) if allv.mean() != 0 else float("inf")
    print(f"  -> {pos*100:.0f}% of {len(allv)} grid cells positive; mean {allv.mean()*100:+.2f}%, "
          f"spread(std/|mean|)={cv:.2f}  ({'PLATEAU' if pos>0.8 and cv<1.5 else 'uneven/spiky'})")


def gate_nulls(L, n_draws=2000, seed=42):
    rng = random.Random(seed)
    Ncfg, stop = CANON
    real = [ls.trade(r, Ncfg, stop, SLIP) for r in L]
    real = np.array([x[0] for x in real if x is not None])
    real_mean = real.mean()
    # Null A — shuffled TIMING: short a random bar in each listing's window, same N/stop
    nullA = []
    for _ in range(n_draws):
        ms = []
        for r in L:
            hi = r["n"] - Ncfg * D - 1
            if hi <= D:
                continue
            eb = rng.randint(D, hi)
            x = short_at(r["c"], r["o"], r["h"], r["l"], eb, Ncfg, stop)
            if x is not None:
                ms.append(x)
        if ms:
            nullA.append(np.mean(ms))
    nullA = np.array(nullA)
    pA = float((nullA >= real_mean).mean())
    return real_mean, nullA, pA


def gate_null_random_universe(L, n_draws=1000, seed=7):
    """Cost-adjusted random null: short a random LIQUID (sym,bar) from the broad
    universe, same hold/stop/slippage. Does day-1 listing-short beat random shorts?"""
    rng = random.Random(seed)
    Ncfg, stop = CANON
    pool = []   # (c,o,h,l) arrays + valid entry bars (liquid, enough forward)
    for p in sorted(FULL.glob("*_4h.parquet")):
        import pandas as pd
        df = pd.read_parquet(p).sort_values("open_time")
        if len(df) < 60:
            continue
        c = df["close"].to_numpy(float); o = df["open"].to_numpy(float)
        h = df["high"].to_numpy(float); lo = df["low"].to_numpy(float)
        qv = (df["quote_volume"] if "quote_volume" in df else df["volume"]).to_numpy(float)
        dvt = pd.Series(qv).rolling(30).mean().shift(1).to_numpy()
        valid = np.where((dvt >= 5e6) & np.isfinite(c))[0]
        valid = valid[(valid > 1) & (valid < len(c) - Ncfg * D - 1)]
        if len(valid):
            pool.append((c, o, h, lo, valid))
    real = np.array([ls.trade(r, Ncfg, stop, SLIP)[0] for r in L if ls.trade(r, Ncfg, stop, SLIP)])
    real_mean = real.mean(); k = len(real)
    null = []
    for _ in range(n_draws):
        ms = []
        for _ in range(k):
            c, o, h, lo, valid = pool[rng.randrange(len(pool))]
            eb = int(valid[rng.randrange(len(valid))])
            x = short_at(c, o, h, lo, eb, Ncfg, stop)
            if x is not None:
                ms.append(x)
        if ms:
            null.append(np.mean(ms))
    null = np.array(null)
    return real_mean, null, float((null >= real_mean).mean())


def main() -> int:
    allL = [r for r in ls.load() if r["n"] > 7 * D + 1]
    L = [r for r in allL if np.nansum(r["v"][:D]) >= 5e6]
    L.sort(key=lambda r: r["t"][0])
    M, cfgs, keep = build_matrix(L)
    print(f"Listing-short adversarial validation — {len(L)} liquid fresh listings, "
          f"{M.shape[0]} common-obs trades, {len(cfgs)} (N,stop) configs\n")

    print("=" * 72)
    print("GATE 1 — PBO via CSCV (S=10, 252 combos) + GATE 4 — CPCV OOS distribution")
    print("=" * 72)
    pbo, oos_dist, jstar = gate_pbo_cpcv(M, cfgs)
    print(f"  best full-sample config: N={cfgs[jstar][0]}, stop={int(cfgs[jstar][1]*100)}%")
    print(f"  PBO = {pbo:.2f}   ({'PASS <=0.5' if pbo <= 0.5 else 'FAIL >0.5 — selection overfit'})")
    od = oos_dist[np.isfinite(oos_dist)]
    print(f"  CPCV OOS Sharpe (per-trade) of chosen config across 252 splits: "
          f"mean {od.mean():+.3f}, std {od.std():.3f}, %positive {(od>0).mean()*100:.0f}%, "
          f"5th pct {np.percentile(od,5):+.3f}")

    print("\n" + "=" * 72)
    print("GATE 2 — Deflated Sharpe Ratio (per-trade SR, deflated by #trials)")
    print("=" * 72)
    dsr, SR, sk, ku = gate_dsr(M, cfgs, jstar, n_trials_full=len(cfgs) * 3)
    print(f"  chosen per-trade SR={SR:.3f}  skew={sk:+.2f}  kurt={ku:.1f}  (n={M.shape[0]})")
    for label, (sr, sr0, d) in dsr.items():
        print(f"  trials={label:<8}: SR0(expected max)={sr0:.3f}  DSR={d:.3f}  "
              f"({'significant' if d > 0.95 else 'NOT significant'})")

    print("\n" + "=" * 72)
    print("GATE 3 — Parameter plateau (mean net % across N x stop x liquidity floor)")
    print("=" * 72)
    gate_plateau(allL)

    print("\n" + "=" * 72)
    print(f"GATE 5 — Nulls (canonical config N={CANON[0]}, stop={int(CANON[1]*100)}%)")
    print("=" * 72)
    rmA, nullA, pA = gate_nulls(L)
    print(f"  real day-1-short mean/trade: {rmA*100:+.3f}%")
    print(f"  Null A (shuffled TIMING, random bar in same windows): null mean "
          f"{nullA.mean()*100:+.3f}% +/- {nullA.std()*100:.3f}; p(null>=real)={pA:.3f} "
          f"({'BEATS null' if pA < 0.05 else 'does NOT beat — timing not special'})")
    rmB, nullB, pB = gate_null_random_universe(L)
    print(f"  Null B (cost-adj RANDOM liquid sym+time): null mean "
          f"{nullB.mean()*100:+.3f}% +/- {nullB.std()*100:.3f}; p(null>=real)={pB:.3f} "
          f"({'BEATS null' if pB < 0.05 else 'does NOT beat random — illusory'})")

    print("\n" + "=" * 72)
    print("GO/NO-GO (spec Section 9): PBO<=0.5, DSR significant, plateau, beats nulls.")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
