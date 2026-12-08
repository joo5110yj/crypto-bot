#!/usr/bin/env bash
# Run on the SERVER: one-glance status of both pollers + accumulated data.
SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
for s in crypto-listing-validator crypto-listing-testnet crypto-listing-live; do
  $SUDO systemctl list-unit-files "$s.service" >/dev/null 2>&1 || continue   # skip if not installed
  printf "%-30s active=%s enabled=%s\n" "$s" "$($SUDO systemctl is-active $s 2>/dev/null)" "$($SUDO systemctl is-enabled $s 2>/dev/null)"
  $SUDO journalctl -u "$s" -n 1 --no-pager -o cat 2>/dev/null | sed 's/^/    /'
done
echo "validator listings logged: $([ -f "$ROOT/data_cache/listing_trades.jsonl" ] && wc -l < "$ROOT/data_cache/listing_trades.jsonl" || echo 0)"
echo "testnet trades logged:     $([ -f "$ROOT/data_cache/listing_exec_trades.jsonl" ] && wc -l < "$ROOT/data_cache/listing_exec_trades.jsonl" || echo 0)"
echo "LIVE trades logged:        $([ -f "$ROOT/data_cache/listing_live_trades.jsonl" ] && wc -l < "$ROOT/data_cache/listing_live_trades.jsonl" || echo 0)"
if [ -f "$ROOT/data_cache/listing_live_state.json" ]; then
  python3 -c "import json;d=json.load(open('$ROOT/data_cache/listing_live_state.json'));print(f\"LIVE state: realizedPnL={d.get('realized_pnl_usd',0):.2f} USD | halted={d.get('halted')} | open={len(d.get('trades',{}))}\")" 2>/dev/null || true
fi
