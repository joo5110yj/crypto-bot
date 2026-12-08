"""Refinement sweep for the listing-short: N (hold days) x liquidity floor.
Pick the config most robust in 2025-26 (recent-regime primary). Stop fixed +30%.
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.listing_strategy import load, trade, portfolio_sharpe  # noqa: E402

STOP, SLIP = 0.30, 0.005


def main() -> int:
    L = load()
    print(f"{len(L)} fresh listings; stop +{STOP:.0%}, slip {SLIP:.1%}/side\n")
    print(f"{'N':>2}{'min$vol':>11}{'n':>5}{'n25-26':>8}{'full mean':>11}"
          f"{'25-26 mean':>12}{'25-26 %win':>12}{'25-26 Sharpe':>14}")
    print("-" * 75)
    best = None
    for N in (1, 3, 7):
        for mv in (1e6, 5e6, 20e6):
            rows = [(trade(r, N, STOP, SLIP), r) for r in L]
            rows = [(x, r) for x, r in rows if x is not None and x[3] >= mv]
            nets = np.array([x[0] for x, _ in rows])
            rec = np.array([x[0] for x, r in rows if r["year"] >= 2025])
            Lrec = [r for r in L if r["year"] >= 2025]
            shr, _, _, _ = portfolio_sharpe(Lrec, Lrec, N, STOP, SLIP, mv)
            rwin = (rec > 0).mean() * 100 if len(rec) else 0
            print(f"{N:>2}{mv:>11,.0f}{len(nets):>5}{len(rec):>8}{nets.mean()*100:>+10.1f}%"
                  f"{rec.mean()*100:>+11.1f}%{rwin:>11.0f}%{shr:>14.2f}")
            score = rec.mean() * shr if len(rec) and shr > 0 else -1
            if best is None or score > best[0]:
                best = (score, N, mv, rec.mean(), shr)
    print(f"\nMost robust 2025-26: N={best[1]}, min$vol>{best[2]:,.0f}  "
          f"(recent mean {best[3]*100:+.1f}%, Sharpe {best[4]:.2f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
