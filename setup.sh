#!/usr/bin/env bash
# OnCue setup (macOS/Linux): finds SceneScope, installs uharfbuzz, downloads the song voice model, installs the skill.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
SS="${1:-$(head -n1 "$HERE/scenescope_path.txt" 2>/dev/null || true)}"
[ -x "$SS/.venv/bin/python" ] || SS="$(cd "$HERE/../SceneScope" 2>/dev/null && pwd || true)"
if [ ! -x "$SS/.venv/bin/python" ]; then
  read -r -p "Path of the SceneScope folder: " SS
fi
[ -x "$SS/.venv/bin/python" ] || { echo "SceneScope's Python was not found in $SS"; exit 1; }
echo "$SS" > "$HERE/scenescope_path.txt"
PY="$SS/.venv/bin/python"
export PYTHONPATH="$HERE:$SS"
"$PY" -m pip install --disable-pip-version-check -q uharfbuzz || echo "(uharfbuzz not installed: Pillow spacing is used)"
"$PY" -X utf8 -c "from oncue import vocals; vocals.ensure_model(); print('voice model ok')"
"$PY" -X utf8 -m oncue skill
"$PY" -X utf8 -m oncue doctor || true
