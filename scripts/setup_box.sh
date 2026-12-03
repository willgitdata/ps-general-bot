#!/usr/bin/env bash
# Idempotent setup for the Tyramitar big-run spot box.
# Usage: ssh ubuntu@HOST 'bash -s' < setup_box.sh
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

echo "==> [1/6] apt + toolchain"
sudo apt-get update -qq >/dev/null 2>&1 || true
sudo apt-get install -y -qq build-essential curl python3-venv python3-pip git >/dev/null 2>&1 || true

echo "==> [2/6] clone repo"
cd ~
rm -rf tyramitar
git clone -q https://github.com/willgitdata/ps-general-bot.git tyramitar
cd tyramitar

echo "==> [3/6] install deps (torch CPU-ish + poke-engine)"
bash scripts/install_deps.sh --no-cuda > /tmp/install.log 2>&1 || { tail -20 /tmp/install.log; exit 1; }
tail -4 /tmp/install.log

echo "==> [4/6] pokemon-showdown data JS (moves/typechart/pokedex)"
# games).  The three JS files ship inside the gitignored showdown install;
# recreate them via the npm package (checked out at the same tag 0.11.11).
git clone -q --depth 1 --branch 0.11.11 https://github.com/smogon/pokemon-showdown.git psd_tmp
mkdir -p pokemon-showdown/dist/data
cp psd_tmp/dist/data/moves.js psd_tmp/dist/data/typechart.js psd_tmp/dist/data/pokedex.js pokemon-showdown/dist/data/ 2>/dev/null || true
# some versions keep data under dist/data; verify at least moves.js exists
if [ ! -s pokemon-showdown/dist/data/moves.js ]; then
  echo "FALLBACK: searching for moves.js in clone"
  find psd_tmp -name moves.js | head -3
  find psd_tmp -name moves.js -exec cp {} pokemon-showdown/dist/data/ \;
fi
rm -rf psd_tmp
ls -la pokemon-showdown/dist/data/ | head -6

echo "==> [5/6] verify imports"
source .venv/bin/activate
python -c "
from engine.state_bridge import build_featurizer
from model.vocab import VocabSet
v = VocabSet.build(gen=9)
f = build_featurizer(v)
print('vocab+featurizer OK:', len(v.species), 'species')
"
python -c "
from engine.teams import sample_team_pair
t1, t2 = sample_team_pair(seed=1)
print('team sample OK:', len(t1), '+', len(t2), 'mons')
"

echo "==> [6/6] setup complete"
