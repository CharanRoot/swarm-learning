import os
from pathlib import Path

os.environ["PYTHON_DOTENV_DISABLED"] = "1"
Path("logs/tests").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("INSPECT_TRACE_FILE", str(Path("logs/tests/trace.log").resolve()))
