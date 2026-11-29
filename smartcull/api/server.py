"""Backend only (e.g. for a future phone client):  python -m smartcull.api.server   (SMARTCULL_HOST / SMARTCULL_PORT)"""
import os

import uvicorn

from .app import create_app

if __name__ == "__main__":
    uvicorn.run(create_app(), host=os.getenv("SMARTCULL_HOST", "127.0.0.1"), port=int(os.getenv("SMARTCULL_PORT", "8000")),
                log_level="warning", access_log=False)
