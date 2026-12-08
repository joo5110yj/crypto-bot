#!/usr/bin/env bash
# Run ON THE VM, from the repo root, AFTER creating .env.
# Creates a minimal venv and installs the pollers as auto-restarting systemd services.
#
#   ./deploy/setup_cloud.sh                 # validator (read-only) + testnet executor
#   ENABLE_LIVE=1 ./deploy/setup_cloud.sh   # ALSO the LIVE real-money bot (needs live keys)
#
# Live config is overridable: NOTIONAL=50 LEVERAGE=1 MAX_LOSS=300 (deployed defaults).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
USER_NAME="$(whoami)"
SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo"
ENABLE_LIVE="${ENABLE_LIVE:-0}"
NOTIONAL="${NOTIONAL:-50}"; LEVERAGE="${LEVERAGE:-1}"; MAX_LOSS="${MAX_LOSS:-300}"

echo ">> repo root: $ROOT   user: $USER_NAME   ENABLE_LIVE=$ENABLE_LIVE"
[ -f "$ROOT/.env" ] || { echo "ERROR: create $ROOT/.env first (testnet keys; live keys if ENABLE_LIVE=1)"; exit 1; }
if [ "$ENABLE_LIVE" = "1" ]; then
  grep -q '^BINANCE_API_KEY=..' "$ROOT/.env" && grep -q '^BINANCE_API_SECRET=..' "$ROOT/.env" \
    || { echo "ERROR: ENABLE_LIVE=1 needs real BINANCE_API_KEY / BINANCE_API_SECRET in .env"; exit 1; }
  echo ">> !! LIVE REAL-MONEY bot WILL be installed: \$$NOTIONAL/trade, ${LEVERAGE}x, \$$MAX_LOSS loss cap"
fi

echo ">> creating venv + installing minimal deps ..."
python3 -m venv .venv
.venv/bin/pip install --upgrade pip -q
.venv/bin/pip install -q -r deploy/requirements-cloud.txt
PY="$ROOT/.venv/bin/python"

mkdir -p logs data_cache

gen() {  # $1=name  $2=description  $3=script+args
  $SUDO tee "/etc/systemd/system/$1.service" >/dev/null <<UNIT
[Unit]
Description=$2
After=network-online.target
Wants=network-online.target
StartLimitIntervalSec=300
StartLimitBurst=5

[Service]
Type=simple
User=$USER_NAME
WorkingDirectory=$ROOT
ExecStart=$PY $ROOT/$3
Restart=always
RestartSec=30
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
UNIT
}

echo ">> writing systemd units ..."
gen "crypto-listing-validator" "Crypto listing validator (read-only)" "scripts/listing_forward.py --poll 3600 --target 20000"
gen "crypto-listing-testnet"   "Crypto listing-short TESTNET executor"  "scripts/listing_testnet.py --poll 3600 --notional 100"
SERVICES="crypto-listing-validator crypto-listing-testnet"

if [ "$ENABLE_LIVE" = "1" ]; then
  gen "crypto-listing-live" "Crypto listing-short LIVE (REAL MONEY)" \
    "scripts/listing_live.py --i-understand-live-risk --notional $NOTIONAL --leverage $LEVERAGE --max-loss $MAX_LOSS"
  SERVICES="$SERVICES crypto-listing-live"
fi

$SUDO systemctl daemon-reload
$SUDO systemctl enable --now $SERVICES
sleep 6
echo; echo ">> STATUS:"
$SUDO systemctl --no-pager --lines=4 status $SERVICES || true
echo; echo ">> Done. Logs: journalctl -u crypto-listing-validator -f   (or -testnet / -live)"
