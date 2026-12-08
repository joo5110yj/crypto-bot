"""Train + validate the ML entry classifier — full Phase A->B->C pipeline.

Honest scorecard (spec §6-7): base rate, purged-walk-forward OOS PF/expectancy
NET OF FEES per threshold, train-vs-OOS gap (overfit detector), Brier +
calibration curve, feature importances, and PASS/FAIL vs the hard-stop rules.

Reuses the 3-year full-column data in data_cache/ml. XGBoost only on the first
run (per the hard stop: if it can't beat OOS PF 1.1 net, STOP — don't chase
variants). No look-ahead: features use only past bars; CV is purged + embargoed.

Usage:  python scripts/train_classifier.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logging.disable(logging.INFO)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sklearn.calibration import calibration_curve          # noqa: E402
from sklearn.metrics import brier_score_loss               # noqa: E402

from src.ml.classifier import EntryClassifier              # noqa: E402
from src.ml.dataset import base_rate, build_events         # noqa: E402
from src.ml.features import build_feature_matrix, prune_features  # noqa: E402
from src.ml.purged_cv import fold_summary, purged_walk_forward    # noqa: E402
from src.utils.config import load_config                   # noqa: E402

CACHE = Path("data_cache/ml")
TFS = ["4h", "1h"]
ROUND_TRIP_COST = 0.0018          # 0.18% of notional, both ways (spec §6)
THRESHOLDS = [0.52, 0.55, 0.58, 0.60]
TOP_K = 8
TRADE_FLOOR = 150                 # min OOS trades to call a threshold tradeable


def load_ml_data(symbols):
    data, funding = {}, {}
    for s in symbols:
        frames = {}
        ok = True
        for tf in TFS:
            p = CACHE / f"{s}_{tf}.parquet"
            if not p.exists():
                ok = False
                break
            frames[tf] = pd.read_parquet(p)
        if not ok:
            continue
        data[s] = frames
        fp = CACHE / f"{s}_funding.parquet"
        if fp.exists():
            funding[s] = pd.read_parquet(fp)
    return data, funding


def net_r(labels: np.ndarray, entry: np.ndarray, r_dist: np.ndarray) -> np.ndarray:
    """Per-trade net R: +1R win / -1R loss, minus the round-trip fee in R units."""
    gross = np.where(labels == 1, 1.0, -1.0)
    cost_r = ROUND_TRIP_COST * entry / np.maximum(r_dist, 1e-9)
    return gross - cost_r


def pf_expectancy(rs: np.ndarray) -> tuple[float, float]:
    if len(rs) == 0:
        return 0.0, 0.0
    wins = rs[rs > 0].sum()
    losses = -rs[rs < 0].sum()
    pf = wins / losses if losses > 0 else float("inf")
    return pf, float(rs.mean())


def main() -> int:
    cfg = load_config()
    settings = dict(cfg.settings)
    settings["enable_mean_reversion"] = False
    settings["entry_timeframe"] = "1h"

    print("Loading ML data (data_cache/ml) ...")
    data, funding = load_ml_data(cfg.symbols + ["ADAUSDT", "LTCUSDT", "DOTUSDT", "ATOMUSDT"])
    print(f"  {len(data)} symbols loaded")

    print("Building events (4h trend entries + triple-barrier labels) ...")
    events = build_events(data, funding, settings)
    n = len(events)
    br = base_rate(events)
    print(f"  {n} trend-signal events  |  base rate P(label=1) = {br:.1%}")
    if n < 100:
        print("Too few events to train honestly. STOP.")
        return 1

    print("Building feature matrix (no lookahead) ...")
    X_all = build_feature_matrix(events, data, funding, settings)
    y_all = events["label"].to_numpy().astype(int)
    entry_all = events["entry_price"].to_numpy()
    rdist_all = events["r_distance"].to_numpy()

    folds = purged_walk_forward(events)
    print(fold_summary(folds))

    # Collect out-of-sample (test) and in-sample (train) predictions across folds.
    test_rows = []     # dict per test trade
    train_rows = []
    importances: dict[str, list[float]] = {}
    select_count: dict[str, int] = {}

    for f in folds:
        Xtr, ytr = X_all.iloc[f.train_idx], y_all[f.train_idx]
        Xte = X_all.iloc[f.test_idx]
        feats = prune_features(Xtr, ytr, TOP_K)
        for ft in feats:
            select_count[ft] = select_count.get(ft, 0) + 1

        clf = EntryClassifier()
        clf.fit(Xtr[feats], ytr)
        for ft, v in clf.feature_importances().items():
            importances.setdefault(ft, []).append(v)

        p_te = clf.predict_proba(Xte[feats])
        p_tr = clf.predict_proba(Xtr[feats])
        for i, pos in enumerate(f.test_idx):
            test_rows.append(dict(fold=f.fold, prob=p_te[i], label=int(y_all[pos]),
                                  entry=entry_all[pos], rdist=rdist_all[pos]))
        for i, pos in enumerate(f.train_idx):
            train_rows.append(dict(fold=f.fold, prob=p_tr[i], label=int(y_all[pos]),
                                   entry=entry_all[pos], rdist=rdist_all[pos]))

    test_df = pd.DataFrame(test_rows)
    train_df = pd.DataFrame(train_rows)
    print(f"\nOOS test predictions: {len(test_df)}  |  train predictions: {len(train_df)}")

    # ---- Calibration (Brier) on the purged OOS set ----
    brier = brier_score_loss(test_df["label"], test_df["prob"])
    print(f"\nBrier score (OOS): {brier:.4f}   (target < 0.25)")
    try:
        frac_pos, mean_pred = calibration_curve(test_df["label"], test_df["prob"],
                                                n_bins=5, strategy="quantile")
        print("Calibration (quantile bins):  predicted -> actual")
        for mp, fp in zip(mean_pred, frac_pos):
            print(f"    P~{mp:.2f}  ->  actual win {fp:.2f}")
    except Exception as exc:  # noqa: BLE001
        print(f"  calibration curve unavailable: {exc}")

    # ---- Threshold sweep (net of fees) ----
    print("\nTHRESHOLD SWEEP (net of 0.18% round-trip fees):")
    print(f"{'thr':>5} {'OOSn':>6} {'OOS PF':>7} {'OOS exp':>8} {'OOS WR':>7} "
          f"{'+folds':>7} {'trPF':>6} {'gap':>6}")
    sweep = {}
    for thr in THRESHOLDS:
        te = test_df[test_df["prob"] >= thr]
        tr = train_df[train_df["prob"] >= thr]
        rs = net_r(te["label"].to_numpy(), te["entry"].to_numpy(), te["rdist"].to_numpy())
        pf, exp = pf_expectancy(rs)
        wr = float((te["label"] == 1).mean()) if len(te) else 0.0
        # positive folds
        pos_folds = 0
        for fid in sorted(te["fold"].unique()):
            sub = te[te["fold"] == fid]
            frs = net_r(sub["label"].to_numpy(), sub["entry"].to_numpy(), sub["rdist"].to_numpy())
            if frs.mean() > 0:
                pos_folds += 1
        rtr = net_r(tr["label"].to_numpy(), tr["entry"].to_numpy(), tr["rdist"].to_numpy())
        tr_pf, _ = pf_expectancy(rtr)
        gap = (tr_pf - pf)
        sweep[thr] = dict(n=len(te), pf=pf, exp=exp, wr=wr, pos_folds=pos_folds,
                          tr_pf=tr_pf, gap=gap, n_folds=int(te["fold"].nunique()))
        print(f"{thr:>5.2f} {len(te):>6} {pf:>7.2f} {exp:>+8.3f} {wr:>6.1%} "
              f"{pos_folds:>3}/{int(te['fold'].nunique()):<3} {tr_pf:>6.2f} {gap:>+6.2f}")

    # ---- Feature importances (avg across folds) + selection frequency ----
    print("\nFEATURE IMPORTANCE (avg across folds, selection freq):")
    imp_avg = {k: float(np.mean(v)) for k, v in importances.items()}
    for k in sorted(imp_avg, key=imp_avg.get, reverse=True)[:12]:
        print(f"    {k:<22} imp={imp_avg[k]:.3f}  selected {select_count.get(k,0)}/{len(folds)}")

    # ---- VERDICT (spec §7) ----
    print("\n" + "=" * 64)
    print("VERDICT (spec §7, net of fees)")
    print("=" * 64)
    # Best threshold among those that are tradeable (>= TRADE_FLOOR OOS trades).
    tradeable = {t: s for t, s in sweep.items() if s["n"] >= TRADE_FLOOR}
    best_thr = max(tradeable, key=lambda t: tradeable[t]["pf"]) if tradeable else \
        max(sweep, key=lambda t: sweep[t]["pf"])
    s = sweep[best_thr]
    print(f"Base rate: {br:.1%}  |  best tradeable threshold: {best_thr:.2f}")
    print(f"  OOS PF={s['pf']:.2f}  exp={s['exp']:+.3f}R  trades={s['n']}  "
          f"positive folds={s['pos_folds']}/{s['n_folds']}  "
          f"train-OOS PF gap={s['gap']:+.2f}  Brier={brier:.3f}")

    pass_pf = s["pf"] > 1.3
    pass_folds = s["pos_folds"] >= 5
    pass_brier = brier < 0.25
    pass_gap = s["gap"] < 0.5            # heuristic: train PF not wildly above OOS
    pass_trades = s["n"] >= TRADE_FLOOR
    overall = all([pass_pf, pass_folds, pass_brier, pass_gap, pass_trades])

    for name, ok in [("OOS PF > 1.3", pass_pf), ("positive in >=5/8 folds", pass_folds),
                     ("Brier < 0.25", pass_brier), ("small train-OOS gap", pass_gap),
                     (f">= {TRADE_FLOOR} OOS trades", pass_trades)]:
        print(f"   [{'PASS' if ok else 'FAIL'}] {name}")

    best_pf_any = max((s2["pf"] for s2 in sweep.values() if s2["n"] >= 30), default=0.0)
    print("-" * 64)
    if overall:
        print(">> PASS: classifier clears the bar. Proceed to integration (config-gated).")
    elif best_pf_any < 1.1:
        print(f">> HARD STOP (spec §7): best OOS PF (net) = {best_pf_any:.2f} < 1.1. "
              "Do NOT try more model variants. The edge is not in this data — pivot the alpha source.")
    else:
        print(f">> BORDERLINE: best OOS PF (net) = {best_pf_any:.2f} (1.1-1.3 zone). "
              "Per the data-provider rule, extending Binance history (data.binance.vision) "
              "is the sanctioned next step before concluding.")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
