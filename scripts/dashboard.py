"""Rich live dashboard for the crypto futures bot.

Displays equity / PnL / drawdown / win-rate, open positions with liquidation
distance, today's activity, per-symbol regime, and risk-limit status lights.

Usage
-----
    python scripts/dashboard.py [--live]

The render is a pure function (build_dashboard) so it can be unit-tested
without running a live loop.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
import time
from pathlib import Path
from typing import Optional

# Ensure project root is on the path when run directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rich.columns import Columns
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from src.utils.logger import get_logger

_LOG = get_logger(__name__)
_CONSOLE = Console()

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _status_light(ok: bool) -> Text:
    """Return a coloured status indicator."""
    if ok:
        return Text("● OK", style="bold green")
    return Text("● TRIPPED", style="bold red")


def _pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def _fmt_pnl(pnl: float) -> Text:
    colour = "green" if pnl >= 0 else "red"
    return Text(f"{pnl:+.4f}", style=colour)


# ---------------------------------------------------------------------------
# Pure render function
# ---------------------------------------------------------------------------

def build_dashboard(
    stats: dict,
    positions: list,
    summaries: list[dict],
    regimes: Optional[dict[str, str]] = None,
    settings: Optional[dict] = None,
) -> Group:
    """Build the full dashboard as a renderable Group.

    Parameters
    ----------
    stats:
        dict with keys from journal.stats():
        n_trades, win_rate, total_pnl.
        May also include: equity, drawdown (floats).
    positions:
        list of PositionState objects (or duck-typed equivalents).
    summaries:
        list of dicts from journal.daily_summaries(); today's entry is last.
    regimes:
        Optional mapping of symbol -> regime string.
    settings:
        Bot settings dict used to evaluate risk limits
        (daily_loss_limit, weekly_loss_limit).

    Returns
    -------
    rich.console.Group
        A group of renderables that can be printed or embedded in Live.
    """
    settings = settings or {}
    regimes = regimes or {}

    # -- Account summary panel ----------------------------------------
    equity = stats.get("equity", 0.0)
    total_pnl = stats.get("total_pnl", 0.0)
    drawdown = stats.get("drawdown", 0.0)
    win_rate = stats.get("win_rate", 0.0)
    n_trades = stats.get("n_trades", 0)

    summary_table = Table(show_header=False, box=None, padding=(0, 2))
    summary_table.add_column("Key", style="bold cyan")
    summary_table.add_column("Value")
    summary_table.add_row("Equity", f"${equity:,.2f}")
    summary_table.add_row("Total PnL", _fmt_pnl(total_pnl))
    summary_table.add_row("Max Drawdown", f"{drawdown * 100:.2f}%")
    summary_table.add_row("Win Rate", f"{win_rate * 100:.1f}%")
    summary_table.add_row("Total Trades", str(n_trades))
    account_panel = Panel(summary_table, title="[bold]Account Summary[/bold]", border_style="blue")

    # -- Today's activity --------------------------------------------
    today: dict = {}
    if summaries:
        today = summaries[-1]
    today_table = Table(show_header=False, box=None, padding=(0, 2))
    today_table.add_column("Key", style="bold cyan")
    today_table.add_column("Value")
    today_table.add_row("Day", str(today.get("day", "—")))
    today_table.add_row("Trades", str(today.get("n_trades", 0)))
    today_wr = today.get("win_rate", 0.0)
    today_table.add_row("Win Rate", f"{today_wr * 100:.1f}%")
    today_pnl = today.get("pnl", 0.0)
    today_table.add_row("PnL", _fmt_pnl(today_pnl))
    today_dd = today.get("max_drawdown", 0.0)
    today_table.add_row("Max DD", f"{today_dd * 100:.2f}%")
    today_panel = Panel(today_table, title="[bold]Today[/bold]", border_style="blue")

    # -- Risk status panel ------------------------------------------
    daily_loss_limit = settings.get("daily_loss_limit", 4.0) / 100.0
    weekly_loss_limit = settings.get("weekly_loss_limit", 8.0) / 100.0

    # Derive today PnL as fraction of equity for risk checks.
    today_loss_pct = (-today_pnl / equity) if equity > 0 else 0.0
    # Weekly drawdown: use drawdown from stats as proxy.
    weekly_loss_pct = drawdown

    daily_ok = today_loss_pct < daily_loss_limit
    weekly_ok = weekly_loss_pct < weekly_loss_limit

    risk_table = Table(show_header=False, box=None, padding=(0, 2))
    risk_table.add_column("Limit", style="bold cyan")
    risk_table.add_column("Status")
    risk_table.add_row(f"Daily Loss ({daily_loss_limit * 100:.0f}%)", _status_light(daily_ok))
    risk_table.add_row(f"Weekly Loss ({weekly_loss_limit * 100:.0f}%)", _status_light(weekly_ok))
    risk_panel = Panel(risk_table, title="[bold]Risk Limits[/bold]", border_style="yellow")

    top_row = Columns([account_panel, today_panel, risk_panel], equal=True)

    # -- Open positions table ----------------------------------------
    pos_table = Table(title="Open Positions", show_header=True, header_style="bold magenta")
    pos_table.add_column("Symbol", style="cyan")
    pos_table.add_column("Side")
    pos_table.add_column("Qty", justify="right")
    pos_table.add_column("Entry", justify="right")
    pos_table.add_column("Mark", justify="right")
    pos_table.add_column("Unreal PnL", justify="right")
    pos_table.add_column("Liq Price", justify="right")
    pos_table.add_column("Liq Dist %", justify="right")
    pos_table.add_column("Regime")

    if positions:
        for pos in positions:
            try:
                liq_dist = pos.liquidation_distance_pct()
                # Colour by distance: red < 5%, yellow < 15%, green >= 15%.
                if liq_dist < 0.05:
                    dist_text = Text(f"{liq_dist * 100:.1f}%", style="bold red")
                elif liq_dist < 0.15:
                    dist_text = Text(f"{liq_dist * 100:.1f}%", style="bold yellow")
                else:
                    dist_text = Text(f"{liq_dist * 100:.1f}%", style="green")

                side_str = str(getattr(pos.side, "value", pos.side))
                side_text = Text(side_str, style="green" if side_str == "LONG" else "red")

                regime_str = regimes.get(pos.symbol, "—")

                pos_table.add_row(
                    pos.symbol,
                    side_text,
                    f"{pos.qty:.4f}",
                    f"{pos.entry:.4f}",
                    f"{pos.mark_price:.4f}" if pos.mark_price else "—",
                    _fmt_pnl(pos.unrealized_pnl),
                    f"{pos.liquidation_price:.4f}" if pos.liquidation_price else "—",
                    dist_text,
                    regime_str,
                )
            except Exception as exc:  # noqa: BLE001
                _LOG.warning("dashboard: error rendering position row: %s", exc)
    else:
        pos_table.add_row("—", "—", "—", "—", "—", "—", "—", "—", "—")

    return Group(top_row, pos_table)


# ---------------------------------------------------------------------------
# Live loop
# ---------------------------------------------------------------------------

def _build_live_renderables(client, journal, settings: dict, regimes: Optional[dict]) -> Group:
    """Fetch live data and build a renderable Group."""
    try:
        raw_stats = journal.stats()
    except Exception as exc:  # noqa: BLE001
        _LOG.warning("dashboard: journal.stats() failed: %s", exc)
        raw_stats = {}

    try:
        summaries = journal.daily_summaries(limit=7)
    except Exception as exc:  # noqa: BLE001
        _LOG.warning("dashboard: journal.daily_summaries() failed: %s", exc)
        summaries = []

    # Fetch equity from Binance balance endpoint.
    equity = 0.0
    try:
        balances = client.get_balance()
        for b in balances:
            asset = b.get("asset", "")
            if asset in ("USDT", "BUSD", "BNB"):
                equity += float(b.get("balance", 0))
                break
    except Exception as exc:  # noqa: BLE001
        _LOG.warning("dashboard: get_balance() failed: %s", exc)

    stats: dict = {**raw_stats, "equity": equity}

    # Fetch open positions.
    positions: list = []
    try:
        raw_positions = client.get_positions()
        from src.models import Direction, PositionState

        for p in raw_positions:
            qty = float(p.get("positionAmt", 0))
            if qty == 0:
                continue
            side = Direction.LONG if qty > 0 else Direction.SHORT
            positions.append(
                PositionState(
                    symbol=p.get("symbol", ""),
                    side=side,
                    entry=float(p.get("entryPrice", 0)),
                    qty=abs(qty),
                    liquidation_price=float(p.get("liquidationPrice", 0)),
                    unrealized_pnl=float(p.get("unRealizedProfit", 0)),
                    mark_price=float(p.get("markPrice", 0)),
                )
            )
    except Exception as exc:  # noqa: BLE001
        _LOG.warning("dashboard: get_positions() failed: %s", exc)

    return build_dashboard(stats, positions, summaries, regimes=regimes, settings=settings)


# ---------------------------------------------------------------------------
# XS paper-forward data layer (reads the files the xs_paper_trade.py bot writes
# — NO live-account API calls, simulated equity only)
# ---------------------------------------------------------------------------

XS_LOG = Path("logs/xs_paper_forward.log")
XS_DAILY = Path("data_cache/xs_paper_daily.csv")
XS_STOPS = Path("data_cache/xs_paper_stops.jsonl")
SIM_SHARPE, SIM_DD = 1.41, 0.218            # backtest targets, shown for reference

_TICK_RE = re.compile(
    r"\[xs-paper\] eq=([\d.]+) ret=([+-][\d.]+)% dd=([\d.]+)% wkSharpe=([-+\d.]+) "
    r"legs=(\d+) rebals=(\d+) sat=(\d+) stops=(\d+) avgSlip=([+-][\d.]+)pp")


def load_xs_snapshot(log_path: Path = XS_LOG, daily_path: Path = XS_DAILY,
                     starting_equity: float = 10_000.0) -> dict:
    """Latest simulated state. Prefer the most-recent per-tick log line (current
    to the last tick); fall back to the daily CSV; else the flat starting state."""
    snap = {"equity": starting_equity, "total_return": 0.0, "max_dd": 0.0,
            "weekly_sharpe": 0.0, "open_legs": 0, "n_rebalances": 0,
            "sat_out": 0, "n_stops": 0, "source": "default (no ticks yet)"}
    if log_path.exists():
        for line in reversed(log_path.read_text(errors="replace").splitlines()):
            m = _TICK_RE.search(line)
            if m:
                snap.update(equity=float(m[1]), total_return=float(m[2]) / 100,
                            max_dd=float(m[3]) / 100, weekly_sharpe=float(m[4]),
                            open_legs=int(m[5]), n_rebalances=int(m[6]),
                            sat_out=int(m[7]), n_stops=int(m[8]), source="live tick log")
                return snap
    if daily_path.exists():
        rows = daily_path.read_text().strip().splitlines()
        if len(rows) > 1:
            v = rows[-1].split(",")
            try:
                snap.update(equity=float(v[1]), total_return=float(v[2]), max_dd=float(v[3]),
                            weekly_sharpe=float(v[4]), open_legs=int(v[5]),
                            n_rebalances=int(v[6]), sat_out=int(v[7]), n_stops=int(v[9]),
                            source="daily csv")
            except (ValueError, IndexError):
                pass
    return snap


def latest_book(journal) -> tuple[str, list[str], list[str]]:
    """Current book intent from the newest XS signal: ('SIT OUT'|'OPEN'|'FLAT', longs, shorts)."""
    try:
        sigs = [s for s in journal.recent_signals(20) if s.get("symbol") == "XS_BOOK"]
    except Exception:  # noqa: BLE001
        return "FLAT", [], []
    if not sigs:
        return "FLAT", [], []
    reason = sigs[0].get("reason", "")
    if reason.startswith("sit_out"):
        return "SIT OUT", [], []
    if reason.startswith("rebalance"):
        try:
            longs = ast.literal_eval(reason.split("L=", 1)[1].split(" S=", 1)[0])
            shorts = ast.literal_eval(reason.split(" S=", 1)[1])
            return "OPEN", list(longs), list(shorts)
        except (ValueError, SyntaxError, IndexError):
            return "OPEN", [], []
    return "FLAT", [], []


def recent_stops(stops_path: Path = XS_STOPS, limit: int = 8) -> list[dict]:
    """Most-recent persisted stop fires (assumed vs realized fill)."""
    if not stops_path.exists():
        return []
    out = []
    for line in stops_path.read_text().splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out[-limit:][::-1]


def build_xs_dashboard(snap: dict, book: tuple, stops: list[dict],
                       recent_trades: list[dict]) -> Group:
    """Render the XS paper-forward state (simulated, no live account)."""
    status, longs, shorts = book

    acct = Table(show_header=False, box=None, padding=(0, 2))
    acct.add_column("Key", style="bold cyan"); acct.add_column("Value")
    acct.add_row("Equity (sim)", f"${snap['equity']:,.2f}")
    acct.add_row("Total Return", _fmt_pnl(snap["total_return"] * 100))
    acct.add_row("Max Drawdown", f"{snap['max_dd'] * 100:.2f}%  [dim](sim {SIM_DD*100:.1f}%, cap 12%)[/dim]")
    sh = snap["weekly_sharpe"]
    acct.add_row("Weekly Sharpe", f"[{'green' if sh >= 0.8 else 'yellow'}]{sh:.2f}[/]  [dim](sim {SIM_SHARPE})[/dim]")
    acct.add_row("Rebalances", f"{snap['n_rebalances']}  ([dim]{snap['sat_out']} sat out[/dim])")
    acct.add_row("Stops fired", str(snap["n_stops"]))
    acct.add_row("[dim]data source[/dim]", f"[dim]{snap['source']}[/dim]")
    account_panel = Panel(acct, title="[bold]XS Paper Sleeve[/bold]", border_style="blue")

    # Book status / open positions (composition only — per-leg marks not persisted).
    if snap["open_legs"] > 0 and (longs or shorts):
        book_tbl = Table(show_header=True, header_style="bold magenta", box=None, padding=(0, 2))
        book_tbl.add_column("Long", style="green"); book_tbl.add_column("Short", style="red")
        for i in range(max(len(longs), len(shorts))):
            book_tbl.add_row(longs[i] if i < len(longs) else "",
                             shorts[i] if i < len(shorts) else "")
        book_panel = Panel(book_tbl,
                           title=f"[bold]Open Book[/bold] ({snap['open_legs']} legs, half-size)",
                           border_style="green")
    else:
        msg = ("[bold yellow]SIT OUT[/bold yellow] — cross-sectional dispersion below "
               "threshold; sleeve flat, no risk." if status == "SIT OUT"
               else "[dim]FLAT — no open book.[/dim]")
        book_panel = Panel(msg, title="[bold]Open Book[/bold]", border_style="yellow")

    top_row = Columns([account_panel, book_panel], equal=True)

    # Stop fills — THE validation: assumed -20% vs realized.
    stop_tbl = Table(title="Stop Fills — assumed vs realized (the validation)",
                     show_header=True, header_style="bold magenta")
    for c in ("Symbol", "Side", "Assumed", "Realized", "Slippage"):
        stop_tbl.add_column(c, justify="right" if c not in ("Symbol", "Side") else "left")
    if stops:
        for s in stops:
            slip = s.get("slippage_pp", 0.0)
            slip_txt = Text(f"{slip:+.2f}pp", style="green" if slip >= -0.5 else "red")
            stop_tbl.add_row(s.get("symbol", "—"), s.get("side", "—"),
                             f"{s.get('assumed_loss', 0)*100:.0f}%",
                             f"{s.get('realized_loss', 0)*100:.1f}%", slip_txt)
    else:
        stop_tbl.add_row("[dim]none yet[/dim]", "—", "—", "—", "—")

    # Recent closed legs.
    tr_tbl = Table(title="Recent Closed Legs", show_header=True, header_style="bold magenta")
    for c in ("Symbol", "Side", "Entry", "Exit", "PnL", "Reason"):
        tr_tbl.add_column(c)
    if recent_trades:
        for t in recent_trades[:8]:
            tr_tbl.add_row(t.get("symbol", "—"), str(t.get("side", "—")),
                           f"{t.get('entry', 0):.4f}", f"{t.get('exit', 0):.4f}",
                           _fmt_pnl(t.get("pnl", 0.0)), str(t.get("exit_reason", "—")))
    else:
        tr_tbl.add_row("—", "—", "—", "—", "—", "—")

    return Group(top_row, stop_tbl, tr_tbl)


def _open_journal(db_path):
    """Open the real TradeJournal (correct module path), else a safe stub."""
    try:
        from src.utils.trade_journal import TradeJournal
        return TradeJournal(db_path=str(db_path))
    except Exception as exc:  # noqa: BLE001
        _LOG.warning("TradeJournal unavailable (%s) — using stub.", exc)

        class _Stub:
            def recent_trades(self, limit=20): return []
            def recent_signals(self, limit=20): return []
            def daily_summaries(self, limit=7): return []
            def stats(self): return {}
        return _Stub()


def _run_xs_dashboard(refresh_sec: int) -> None:
    from src.utils.config import load_config
    journal = _open_journal(load_config().path("db_path"))
    _CONSOLE.print(f"[bold green]XS paper dashboard[/bold green] — simulated state, "
                   f"refresh {refresh_sec}s. [dim]Ctrl+C to quit[/dim]")
    try:
        with Live(console=_CONSOLE, refresh_per_second=1, screen=False) as live:
            while True:
                try:
                    snap = load_xs_snapshot()
                    live.update(build_xs_dashboard(snap, latest_book(journal),
                                                   recent_stops(), journal.recent_trades(8)))
                except Exception as exc:  # noqa: BLE001
                    _LOG.warning("dashboard: render error: %s", exc)
                time.sleep(refresh_sec)
    except KeyboardInterrupt:
        _CONSOLE.print("\n[bold yellow]Dashboard stopped.[/bold yellow]")


def _run_live_dashboard(use_live: bool, refresh_sec: int) -> None:
    """Legacy directional-bot dashboard: queries the real account (needs keys)."""
    from src.utils.config import load_config
    from src.data.binance_client import BinanceClient
    cfg = load_config(live=use_live)
    client = BinanceClient(cfg.api_key, cfg.api_secret, cfg.base_url, proxy=cfg.proxy)
    journal = _open_journal(cfg.path("db_path"))
    _CONSOLE.print(f"[bold green]Live dashboard[/bold green] — refresh {refresh_sec}s.")
    try:
        with Live(console=_CONSOLE, refresh_per_second=1, screen=False) as live:
            while True:
                try:
                    live.update(_build_live_renderables(client, journal, cfg.settings, regimes=None))
                except Exception as exc:  # noqa: BLE001
                    _LOG.warning("dashboard: render error: %s", exc)
                time.sleep(refresh_sec)
    except KeyboardInterrupt:
        _CONSOLE.print("\n[bold yellow]Dashboard stopped.[/bold yellow]")


def main() -> None:
    """Entry point. Default = XS paper-forward (simulated, no API). --live = legacy
    directional account dashboard."""
    parser = argparse.ArgumentParser(description="Crypto bot dashboard")
    parser.add_argument("--live", action="store_true",
                        help="legacy directional dashboard querying the real account")
    parser.add_argument("--refresh", type=int, default=10, help="refresh seconds")
    args = parser.parse_args()
    if args.live:
        _run_live_dashboard(use_live=True, refresh_sec=args.refresh)
    else:
        _run_xs_dashboard(refresh_sec=args.refresh)


if __name__ == "__main__":
    main()
