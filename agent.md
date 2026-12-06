# Agent guide

## Project overview
SmartCull is a Python FastAPI media-culling backend with a vanilla JavaScript UI and an Electron desktop shell. The backend and UI share one API contract; keep dummy and real engines behaviorally aligned.

## Development
- Python launcher: `python run.py`; use `SMARTCULL_DUMMY=1` for the dummy engine.
- Electron: `npm start`; dummy desktop mode: `npm run start:dummy`.
- Browser mode: set `SMARTCULL_WEB=1` when launching `run.py`.
- Python tests: `python -m pytest tests`.
- Windows installer: install PyInstaller in `.venv`, then run `npm run dist:win` (requires the real-engine dependencies).

## Implementation notes
- API routes live in `smartcull/api/`; engine implementations and media analysis live in `smartcull/engine/`.
- UI source is in `smartcull/web/`; Electron main and preload processes are in `electron/`.
- Preserve API response shapes across dummy and real engines.
- User media, models, caches, and settings are runtime data; do not add them to commits.
- Keep original media read-only. Exported files should go to the chosen output directory.
