#!/usr/bin/env bash
# Select a ladder run, or use --g6, --checkpoint PATH or --smoke.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [[ -n "${PYTHON:-}" ]]; then
  PYTHON_BIN="$PYTHON"
elif [[ -x /opt/anaconda3/envs/teleopit/bin/python ]]; then
  PYTHON_BIN="/opt/anaconda3/envs/teleopit/bin/python"
else
  PYTHON_BIN="python"
fi

export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${ROOT}/outputs/mpl}"
mkdir -p "$MPLCONFIGDIR"

exec "$PYTHON_BIN" scripts/select_ladder_run.py "$@"
