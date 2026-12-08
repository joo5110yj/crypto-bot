#!/usr/bin/env bash
# One-glance status of the live listing-short bot.
cd "$(dirname "$0")/.."
if pgrep -f "[.]venv/bin/python scripts/listing_live" >/dev/null; then
  echo "✅ LIVE bot RUNNING  (PID $(pgrep -f '[.]venv/bin/python scripts/listing_live' | tr '\n' ' '))"
else
  echo "❌ LIVE bot NOT running"
fi
[ -f data_cache/listing_live_state.json ] && .venv/bin/python -c "import json;d=json.load(open('data_cache/listing_live_state.json'));print(f\"   open positions : {len(d['trades'])}\n   realized PnL   : {d.get('realized_pnl_usd',0):.2f} USD\n   loss-cap halt  : {d.get('halted')}\n   perps watched  : {len(d['known'])}\")"
echo "   trades done    : $([ -f data_cache/listing_live_trades.jsonl ] && wc -l < data_cache/listing_live_trades.jsonl || echo 0)"
echo "   last activity  :"; tail -n 1 logs/listing_live.log 2>/dev/null | sed 's/^/     /'
