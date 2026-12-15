#!/usr/bin/env bash
# One-time setup on a new laptop, from the repo root:   bash scripts/setup.sh
# Needs: git, uv (https://docs.astral.sh/uv/), Node >= 22 with npm.
# Re-running is safe: every step skips work that is already done.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== submodules (VGC-Bench pinned at bb493b6, Showdown fork at b6225a1; not recursive)"
git submodule update --init --depth 1 third_party/vgc-bench pokemon-showdown

echo "== Python 3.13 venv + pinned requirements"
uv python install 3.13
[ -d venv ] || uv venv --python 3.13 venv
VIRTUAL_ENV=venv uv pip install -r requirements.txt
VIRTUAL_ENV=venv uv pip install -e .

echo "== Showdown: install, add our custom format, build"
cp showdown-custom-formats.ts pokemon-showdown/config/custom-formats.ts
(cd pokemon-showdown && npm install --no-audit --no-fund && node build)
node -e "
const {Dex} = require('./pokemon-showdown/dist/sim');
const f = Dex.formats.get('gen9vgc2025reginotera');
if (!f.exists) { console.error('custom format missing'); process.exit(1); }
console.log('format ok:', f.name);
"

echo "== team validation"
NODE_PATH="$PWD" node perish_study_teams/scripts/validate.js perish_study_teams/Teams | tail -1

echo "== opponent checkpoints (VGC-Bench BC / self-play; ~200 MB)"
venv/bin/python scripts/download_models.py

echo "== done. Start a server with: bash scripts/start_showdown.sh   then: venv/bin/python -m pytest"
