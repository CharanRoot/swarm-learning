#!/usr/bin/env bash
set -euo pipefail
lesson_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$lesson_dir"
if [[ ! -x .venv/bin/python ]]; then
  bash setup.sh
fi
exec .venv/bin/python lesson.py "$@"
