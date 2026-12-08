"""Read-only: dump non-zero USDS-M futures wallet assets (no secrets printed)."""
import sys; sys.path.insert(0, ".")
from src.utils.config import load_config
from src.data.binance_client import BinanceClient
cfg = load_config(live=True)
c = BinanceClient(cfg.api_key, cfg.api_secret, cfg.base_url, max_retries=2)
try:
    bals = c.get_balance()
    print(f"{'asset':<8}{'balance':>14}{'available':>14}{'crossWallet':>14}")
    any_nonzero = False
    for b in bals:
        bal = float(b.get("balance", 0) or 0)
        av = float(b.get("availableBalance", 0) or 0)
        cw = float(b.get("crossWalletBalance", 0) or 0)
        if bal != 0 or av != 0 or cw != 0:
            any_nonzero = True
            print(f"{b.get('asset',''):<8}{bal:>14.4f}{av:>14.4f}{cw:>14.4f}")
    if not any_nonzero:
        print("(all assets zero — this API key's futures wallet is EMPTY → likely a different account)")
except Exception as e:
    print("ERROR:", str(e)[:200])
finally:
    c.close()
