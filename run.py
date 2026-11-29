"""SmartCull AI launcher: starts the FastAPI backend and opens the web UI in your browser.

    python run.py                      # real engine (needs requirements-real.txt)
    SMARTCULL_DUMMY=1 python run.py    # dummy.py placeholder engine: no models, instant, fake library

Optional env vars: SMARTCULL_HOST (default 127.0.0.1), SMARTCULL_PORT (default 8000), SMARTCULL_NO_BROWSER=1.
"""
import os
import threading
import time
import webbrowser

import uvicorn

from smartcull import log
from smartcull.api.app import create_app


def main() -> None:
    host, port = os.getenv("SMARTCULL_HOST", "127.0.0.1"), int(os.getenv("SMARTCULL_PORT", "8000"))
    dummy = os.getenv("SMARTCULL_DUMMY", "0").lower() in ("1", "true", "yes")
    url = f"http://{'localhost' if host in ('127.0.0.1', '0.0.0.0') else host}:{port}"
    log.setup()
    lg = log.get("run")
    lg.info("SmartCull AI -> %s   (engine: %s; API docs: %s/docs; log level: %s)", url, "dummy" if dummy else "real", url,
            os.getenv("SMARTCULL_LOG_LEVEL", "INFO").upper())
    lg.info("Data folder: %s   (set SMARTCULL_LOG_LEVEL=DEBUG for per-file and per-request detail)", __import__("smartcull.config", fromlist=["APP_DIR"]).APP_DIR)
    if not os.getenv("SMARTCULL_NO_BROWSER"):
        threading.Thread(target=lambda: (time.sleep(1.2), webbrowser.open(url)), daemon=True).start()
    uvicorn.run(create_app(), host=host, port=port, log_level="warning", access_log=False)


if __name__ == "__main__":
    main()
