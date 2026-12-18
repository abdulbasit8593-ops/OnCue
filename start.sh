#!/usr/bin/env bash
# Opens the OnCue app in the browser (http://127.0.0.1:8003).
HERE="$(cd "$(dirname "$0")" && pwd)"
exec "$HERE/oncue.sh" serve --auto-exit
