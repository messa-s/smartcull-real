"""Assemble the small Python runtime and app source shipped with the Windows installer."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "build" / "backend-dist"


def main() -> None:
    if sys.platform != "win32":
        raise SystemExit("The SmartCull Windows package must be assembled on Windows.")
    if DIST.exists():
        shutil.rmtree(DIST)

    python_dir = DIST / "python"
    backend_dir = DIST / "app"
    shutil.copytree(sys.base_prefix, python_dir, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copytree(ROOT / "smartcull", backend_dir / "smartcull",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy2(ROOT / "requirements.txt", backend_dir / "requirements.txt")
    shutil.copy2(ROOT / "requirements-real.txt", backend_dir / "requirements-real.txt")
    print(f"Python runtime and SmartCull source ready: {DIST}")


if __name__ == "__main__":
    main()
