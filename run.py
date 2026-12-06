"""SmartCull AI launcher: starts the FastAPI backend and opens the Electron desktop GUI (or browser fallback).

    python run.py                      # real engine + Electron GUI (falls back to browser if Electron is not installed)
    SMARTCULL_DUMMY=1 python run.py    # dummy.py placeholder engine: no models, instant, fake library
    SMARTCULL_WEB=1 python run.py      # open in web browser instead of Electron

Optional env vars: SMARTCULL_HOST (default 127.0.0.1), SMARTCULL_PORT (default 8000),
                   SMARTCULL_NO_BROWSER=1, SMARTCULL_WEB=1.
"""
import os
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn

from smartcull import log
from smartcull.api.app import create_app

ROOT = Path(__file__).resolve().parent


def _find_electron() -> Path | None:
    if os.name == "nt":
        cand = ROOT / "node_modules" / "electron" / "dist" / "electron.exe"
        return cand if cand.exists() else None
    for rel in (
        Path("node_modules/electron/dist/Electron.app/Contents/MacOS/Electron"),
        Path("node_modules/electron/dist/electron"),
        Path("node_modules/.bin/electron"),
    ):
        cand = ROOT / rel
        if cand.exists():
            return cand
    return None


def main() -> None:
    host, port = os.getenv("SMARTCULL_HOST", "127.0.0.1"), int(os.getenv("SMARTCULL_PORT", "8000"))
    dummy = os.getenv("SMARTCULL_DUMMY", "0").lower() in ("1", "true", "yes")
    no_gui = os.getenv("SMARTCULL_NO_BROWSER", "0").lower() in ("1", "true", "yes")
    force_web = "--web" in sys.argv[1:] or os.getenv("SMARTCULL_WEB", "0").lower() in ("1", "true", "yes")
    url = f"http://{'localhost' if host in ('127.0.0.1', '0.0.0.0') else host}:{port}"

    log.setup()
    lg = log.get("run")
    electron_exe = None if (no_gui or force_web) else _find_electron()
    gui_mode = "headless" if no_gui else ("electron" if electron_exe else "browser")
    lg.info("SmartCull AI -> %s   (engine: %s; gui: %s; API docs: %s/docs; log level: %s)", url,
            "dummy" if dummy else "real", gui_mode, url, os.getenv("SMARTCULL_LOG_LEVEL", "INFO").upper())
    lg.info("Data folder: %s   (set SMARTCULL_LOG_LEVEL=DEBUG for per-file and per-request detail)",
            __import__("smartcull.config", fromlist=["APP_DIR"]).APP_DIR)

    config = uvicorn.Config(create_app(), host=host, port=port, log_level="warning", access_log=False)
    server = uvicorn.Server(config)

    if not no_gui:
        if electron_exe:
            def launch_electron() -> None:
                while not server.started:
                    if server.should_exit:
                        return
                    time.sleep(0.05)
                env = {**os.environ, "SMARTCULL_URL": url}
                kwargs = {}
                if os.name == "nt":
                    si = subprocess.STARTUPINFO()
                    si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
                    si.wShowWindow = subprocess.SW_SHOWNORMAL
                    kwargs["startupinfo"] = si
                proc = subprocess.Popen([str(electron_exe), str(ROOT)], cwd=str(ROOT), env=env, **kwargs)
                proc.wait()
                server.should_exit = True

            threading.Thread(target=launch_electron, daemon=True).start()
        else:
            threading.Thread(target=lambda: (time.sleep(1.2), webbrowser.open(url)), daemon=True).start()

    server.run()


if __name__ == "__main__":
    main()
