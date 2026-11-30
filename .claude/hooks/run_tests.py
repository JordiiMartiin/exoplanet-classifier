"""Claude Code PostToolUse hook: run the test suite after Claude edits Python code.

Reads the hook payload from stdin. If the edited file is a .py file under src/ or tests/,
runs pytest; on failure it exits with code 2 so the failing output is fed back to Claude.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PYTHON = os.environ.get("EXOPLANET_PYTHON", str(Path.home() / ".venvs/exoplanet/bin/python"))


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError:
        return 0
    path = Path(payload.get("tool_input", {}).get("file_path", ""))
    try:
        rel = path.resolve().relative_to(ROOT)
    except ValueError:
        return 0
    if rel.suffix != ".py" or rel.parts[0] not in ("src", "tests"):
        return 0
    res = subprocess.run(
        [PYTHON, "-m", "pytest", "-q", "-x", "--no-header", "-m", "not slow"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if res.returncode != 0:
        print(f"Tests failed after editing {rel}:\n{res.stdout[-3000:]}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
