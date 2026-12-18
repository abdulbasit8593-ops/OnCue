#!/usr/bin/env bash
# OnCue command line (macOS/Linux): ./oncue.sh run clip.mp4 --json
HERE="$(cd "$(dirname "$0")" && pwd)"
SS="$(head -n1 "$HERE/scenescope_path.txt" 2>/dev/null)"
[ -x "$SS/.venv/bin/python" ] || { echo "OnCue is not set up yet: run ./setup.sh first" >&2; exit 1; }
PYTHONPATH="$HERE:$SS" exec "$SS/.venv/bin/python" -X utf8 -m oncue "$@"
