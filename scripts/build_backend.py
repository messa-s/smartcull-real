"""Build the standalone Windows backend folder used by electron-builder."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "build" / "backend-dist"
WORK = ROOT / "build" / "pyinstaller"
SPEC = ROOT / "build" / "spec"
ENTRY = ROOT / "scripts" / "backend_entry.py"


def main() -> None:
    if sys.platform != "win32":
        raise SystemExit("The SmartCull Windows backend must be built on Windows.")
    for path in (DIST, WORK, SPEC):
        if path.exists():
            shutil.rmtree(path)
        path.mkdir(parents=True)

    web = ROOT / "smartcull" / "web"
    args = [
        sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--onedir",
        "--name", "smartcull-backend", "--distpath", str(DIST), "--workpath", str(WORK),
        "--specpath", str(SPEC), "--paths", str(ROOT),
        "--add-data", f"{web};smartcull/web",
        "--collect-all", "torch", "--collect-all", "torchvision",
        "--collect-all", "transformers", "--collect-all", "tokenizers",
        "--collect-all", "sentencepiece", "--collect-all", "ultralytics",
        "--collect-all", "insightface", "--collect-all", "onnxruntime",
        "--collect-all", "cv2",
        "--hidden-import", "insightface.app", "--hidden-import", "uvicorn.logging",
        "--hidden-import", "uvicorn.loops.auto", "--hidden-import", "uvicorn.protocols.http.auto",
        "--hidden-import", "uvicorn.lifespan.on", str(ENTRY),
    ]
    subprocess.run(args, cwd=ROOT, check=True)

    model_dir = DIST / "models"
    model_dir.mkdir(exist_ok=True)
    from ultralytics.utils.downloads import attempt_download_asset

    for name in ("yolov8n.pt", "yolov8n-pose.pt"):
        source = ROOT / name
        if not source.is_file():
            try:
                source = Path(attempt_download_asset(name))
            except Exception as exc:
                print(f"Could not fetch optional bundled model {name}: {exc}")
        if source.is_file():
            shutil.copy2(source, model_dir / name)
    print(f"Backend bundle ready: {DIST}")


if __name__ == "__main__":
    main()
