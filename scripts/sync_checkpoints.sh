#!/usr/bin/env bash
# Stream remote checkpoints to local while the big run is live.
# Usage: sync_checkpoints.sh HOST [REMOTE_DIR]
set -euo pipefail
HOST="${1:?host}"
REMOTE="${2:-checkpoints/ppo_bigrun_v7}"
PEM="${PEM:-$HOME/.hermes/cache/scratch/tyramitar-test.pem}"
LOCAL="$HOME/Desktop/ps-general-bot/checkpoints/bigrun_synced"
mkdir -p "$LOCAL"
while true; do
  rsync -az --partial -e "ssh -i $PEM -o ConnectTimeout=15 -o ServerAliveInterval=15" \
    "ubuntu@$HOST:$REMOTE/" "$LOCAL/" 2>/dev/null || true
  sleep 60
done
