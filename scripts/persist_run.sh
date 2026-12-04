#!/usr/bin/env bash
# persist_run.sh <session-name> <logfile> <command...>
# Runs <command> under caffeinate inside a detached tmux session so it survives disconnects.
set -euo pipefail
SESSION="$1"; LOG="$2"; shift 2
DONE="${LOG%.out}.done"
rm -f "$DONE"
tmux kill-session -t "$SESSION" 2>/dev/null || true
tmux new-session -d -s "$SESSION" \
  "caffeinate -dimsu bash -lc '$* > \"$LOG\" 2>&1; echo DONE:\$? > \"$DONE\"'"
echo "started tmux session '$SESSION' -> $LOG (sentinel: $DONE)"
