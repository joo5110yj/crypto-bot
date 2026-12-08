#!/usr/bin/env bash
# Run on the LAPTOP. Bundles CODE ONLY (no data_cache/.venv/logs/.env/secrets).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${1:-/tmp/crypto-bot-deploy.tar.gz}"
tar -czf "$OUT" \
  --exclude='__pycache__' --exclude='*.pyc' \
  src scripts config requirements.txt deploy
echo "bundle -> $OUT ($(du -h "$OUT" | cut -f1))"
echo "scp it:  scp $OUT <user>@<server-ip>:~/"
