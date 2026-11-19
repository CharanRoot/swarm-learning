#!/usr/bin/env bash
set -euo pipefail
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$repo_dir"
if ! command -v python3 >/dev/null 2>&1; then
  echo "Install Python 3 from https://www.python.org/downloads/ and run this script again."
  exit 1
fi
if ! command -v git >/dev/null 2>&1; then
  echo "Install git (on macOS: xcode-select --install) and run this script again."
  exit 1
fi
if [[ ! -x .bootstrap/bin/uv ]]; then
  python3 -m venv .bootstrap
  .bootstrap/bin/python -m pip install --disable-pip-version-check 'uv==0.13.6'
fi
export UV_PYTHON_INSTALL_DIR="$repo_dir/.python"
if [[ ! -x .venv/bin/python ]]; then
  .bootstrap/bin/uv venv --python 3.13 .venv
fi
.bootstrap/bin/uv pip install --config-file uv.toml --python .venv/bin/python \
  --requirements requirements.txt --override overrides.txt
.bootstrap/bin/uv pip install --config-file uv.toml --python .venv/bin/python --no-deps -e .
echo "Ready. Try: .venv/bin/python scripts/check_env.py"
