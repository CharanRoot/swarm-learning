#!/usr/bin/env bash
set -euo pipefail
lesson_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$lesson_dir"
if [[ ! -x .venv/bin/inspect ]]; then
  bash setup.sh
fi
echo "Open http://127.0.0.1:7576 in your browser. Press Ctrl-C here to stop."
exec .venv/bin/inspect view --log-dir logs/lesson --host 127.0.0.1 --port 7576
