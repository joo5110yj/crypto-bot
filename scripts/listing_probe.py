"""Newly-listed perp behavior — STEP 0 + STEP 1 characterization (no strategy yet).

Thesis: institutions structurally can't trade fresh listings (too small/illiquid),
so inefficiencies may persist — the opposite of the efficient-major games we've
falsified. Characterize the post-listing price path BEFORE building anything, with
a per-year (recent-regime) lens from the start.

STEP 0: listing date = each symbol's first traded 4h bar in vision_full (exclude
        symbols already trading at the 2020-01 data boundary — those aren't fresh).
STEP 1: average/median post-listing path (pump then fade?), first-bar pump
        distribution, volatility & volume decay, and the pump→fade relationship —
        all split by listing year (has it decayed like funding?).
Analysis only.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

FULL = Path("data_cache/vision_full")
BARS_PER_DAY = 6                 # 4h bars
NBARS = 14 * BARS_PER_DAY        # first 14 days
MIN_BARS = 8 * BARS_PER_DAY      # need >= 8 days of post-listing data
BOUNDARY = pd.Timestamp("2020-02-01", tz="UTC")   # exclude pre-existing listings


def load_listings():
    recs = []
    for p in sorted(FULL.glob("*_4h.parquet")):
        sym = p.name.split("_")[0]
        df = pd.read_parquet(p).sort_values("open_time").reset_index(drop=True)
        if len(df) < MIN_BARS:
            continue
        listing = pd.Timestamp(df["open_time"].iloc[0])
        if listing.tzinfo is None:
            listing = listing.tz_localize("UTC")
        if listing < BOUNDARY:
            continue                       # already trading at data start -> not fresh
        o = df["open"].to_numpy(float)[:NBARS]
        c = df["close"].to_numpy(float)[:NBARS]
        h = df["high"].to_numpy(float)[:NBARS]
        l = df["low"].to_numpy(float)[:NBARS]
        v = df["quote_volume"].to_numpy(float)[:NBARS] if "quote_volume" in df else df["volume"].to_numpy(float)[:NBARS]
        recs.append({"sym": sym, "listing": listing, "year": listing.year,
                     "o": o, "c": c, "h": h, "l": l, "v": v, "n": len(c)})
    return recs


def main() -> int:
    print("STEP 0 — identifying fresh listings ...")
    recs = load_listings()
    yrs = pd.Series([r["year"] for r in recs])
    print(f"  fresh listings (listed in-window, >=8d data): {len(recs)}")
    print("  by listing year:", dict(sorted(yrs.value_counts().to_dict().items())))

    D = BARS_PER_DAY
    # first-day pump = day-1 close / first open - 1
    for r in recs:
        r["pump1d"] = r["c"][D - 1] / r["o"][0] - 1.0 if r["n"] >= D else np.nan
        # forward returns FROM day-1 close (the tradeable entry after seeing day 1)
        base = r["c"][D - 1]
        for lab, k in (("fwd1d", 2 * D - 1), ("fwd3d", 4 * D - 1), ("fwd7d", 8 * D - 1)):
            r[lab] = (r["c"][k] / base - 1.0) if r["n"] > k else np.nan

    df = pd.DataFrame([{k: r[k] for k in ("sym", "year", "pump1d", "fwd1d", "fwd3d", "fwd7d")}
                       for r in recs])

    print("\nSTEP 1 — behavioral characterization")
    print("=" * 70)
    print("First-bar-to-day1 pump (close[d1]/open[0]-1):")
    print(f"  mean {df['pump1d'].mean():+.1%}  median {df['pump1d'].median():+.1%}  "
          f"%positive {(df['pump1d']>0).mean():.0%}")

    print("\nForward return FROM day-1 close (does the pump fade?):")
    print(f"  {'horizon':<8}{'mean':>9}{'median':>9}{'%neg':>7}  (neg = fade after day1)")
    for lab in ("fwd1d", "fwd3d", "fwd7d"):
        s = df[lab].dropna()
        print(f"  {lab:<8}{s.mean():>+8.1%}{s.median():>+8.1%}{(s<0).mean():>6.0%}")

    print("\nPump -> fade relationship (Spearman IC, pump1d vs forward):")
    for lab in ("fwd1d", "fwd3d", "fwd7d"):
        d = df[["pump1d", lab]].dropna()
        ic = d["pump1d"].corr(d[lab], method="spearman")
        print(f"  pump1d vs {lab}: IC {ic:+.3f}  (negative => bigger pump, bigger fade)")

    # high-pump subset (top tercile) — is the fade concentrated in big pumps?
    hi = df[df["pump1d"] > df["pump1d"].quantile(0.67)]
    print(f"\nHigh-pump listings (top tercile, pump>{df['pump1d'].quantile(0.67):+.0%}):")
    for lab in ("fwd1d", "fwd3d", "fwd7d"):
        print(f"  {lab}: mean {hi[lab].mean():+.1%}  %neg {(hi[lab]<0).mean():.0%}")

    print("\nPER-YEAR (recent-regime check — has the pattern decayed?):")
    print(f"  {'year':<6}{'n':>4}{'pump1d':>9}{'fwd3d':>9}{'fwd7d':>9}{'IC(pump,fwd7d)':>16}")
    for y in sorted(df["year"].unique()):
        g = df[df["year"] == y]
        d = g[["pump1d", "fwd7d"]].dropna()
        ic = d["pump1d"].corr(d["fwd7d"], method="spearman") if len(d) > 5 else np.nan
        print(f"  {y:<6}{len(g):>4}{g['pump1d'].mean():>+8.1%}{g['fwd3d'].mean():>+8.1%}"
              f"{g['fwd7d'].mean():>+8.1%}{ic:>+15.3f}")

    # volatility & volume decay by bars-since-listing (mean across symbols)
    M = NBARS
    absret = np.full((len(recs), M), np.nan)
    volrel = np.full((len(recs), M), np.nan)
    for i, r in enumerate(recs):
        c = r["c"]
        ar = np.abs(np.diff(c) / c[:-1])
        absret[i, 1:len(ar) + 1] = ar
        base = np.nanmean(r["v"][:D]) if np.nanmean(r["v"][:D]) > 0 else np.nan
        volrel[i, :r["n"]] = r["v"] / base
    print("\nVolatility (mean |bar return|) & volume (vs day-1 avg) decay by day:")
    print(f"  {'day':<5}{'avg|ret|':>10}{'vol/day1':>10}")
    for d in range(0, 14, 2):
        sl = slice(d * D, (d + 1) * D)
        print(f"  {d+1:<5}{np.nanmean(absret[:, sl]):>9.2%}{np.nanmean(volrel[:, sl]):>10.2f}")

    print("\nCAVEATS (for STEP 2): fresh listings = wide spreads/thin liquidity -> model")
    print("0.2-0.5%+ slippage/side; day-1 short availability often ZERO (flag fade-shorts).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
