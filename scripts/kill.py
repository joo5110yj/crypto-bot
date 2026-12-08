"""Manual kill-switch CLI: flatten everything and block new entries.

Usage:
    python scripts/kill.py --force            # testnet/live per config, closes all
    python scripts/kill.py --deactivate       # clear the flag (re-enable trading)
    python scripts/kill.py --status
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.binance_client import BinanceClient   # noqa: E402
from src.risk.kill_switch import KillSwitch          # noqa: E402
from src.utils.config import load_config             # noqa: E402
from src.utils.logger import get_logger, setup_logging  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description="Kill switch control")
    p.add_argument("--force", action="store_true", help="activate and flatten all positions")
    p.add_argument("--deactivate", action="store_true", help="clear the kill flag")
    p.add_argument("--status", action="store_true", help="show current state")
    p.add_argument("--live", action="store_true")
    args = p.parse_args()

    setup_logging("INFO")
    log = get_logger("kill")
    cfg = load_config(live=args.live)
    flag = cfg.path("kill_switch_flag") if "kill_switch_flag" in cfg.settings else ".kill_switch_active"

    if args.status:
        ks = KillSwitch(cfg.settings, flag_path=flag)
        print(f"Kill switch active: {ks.is_active()}  reason: {ks.reason() or '-'}")
        return 0

    if args.deactivate:
        KillSwitch(cfg.settings, flag_path=flag).deactivate()
        print("Kill switch deactivated.")
        return 0

    if args.force:
        client = BinanceClient(cfg.api_key, cfg.api_secret, cfg.base_url, proxy=cfg.proxy)
        try:
            client.sync_time()
            KillSwitch(cfg.settings, flag_path=flag, client=client).activate("manual --force")
        finally:
            client.close()
        print("Kill switch ACTIVATED. All positions flattened, new entries blocked.")
        return 0

    p.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
