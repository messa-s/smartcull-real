# SmartCull AI

Photo + video culling: quality analysis, duplicates, people/eyes/pose, natural-language search, video moment
retrieval and export. Switchable light and dark themes are remembered in the app. **Electron desktop GUI + FastAPI backend**
(HTML/CSS/JS, no build step).

## Run
```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt                           # app + dummy mode
npm install                                               # Electron desktop shell

npm run start:dummy                                       # Electron GUI + dummy engine (no models, instant)
npm start                                                 # Electron GUI + real engine (needs requirements-real.txt)
# Windows installer (Electron + bundled real-engine backend): npm run dist:win
# Or launch via Python (automatically opens Electron if installed; use SMARTCULL_WEB=1 for browser mode):
SMARTCULL_DUMMY=1 python run.py                           # PowerShell: $env:SMARTCULL_DUMMY=1; python run.py

pip install -r requirements-real.txt                      # + torch, transformers, sentencepiece, ultralytics, insightface, onnxruntime
python run.py                                             # Electron GUI + real engine
```

To build the Windows package on GitHub, run **Build Windows installer** from the repository's Actions tab. Download and extract the `SmartCull-AI-Windows-Installer` artifact, keeping the setup `.exe` and `.nsis.7z` package together, then run the setup. This is an NSIS web installer with its app payload supplied alongside it, so it can handle the large CUDA-enabled backend without embedding the full payload in the setup executable. The package includes the Python backend and YOLO models; Hugging Face model weights are downloaded when first needed.
Backend env vars: `SMARTCULL_PORT`, `SMARTCULL_HOST`, `SMARTCULL_NO_BROWSER=1`, `SMARTCULL_WEB=1`. API docs at `/docs`.
Needs `ffmpeg` on PATH to cut clips. Cache/settings live in `~/.smartcull` (override with `SMARTCULL_HOME`).

### NVIDIA GPU on Windows
The standard real-engine requirements use CPU-safe PyTorch/ONNX Runtime packages. In the activated project
environment, install CUDA-enabled replacements (the CUDA 13.0 wheels work with a compatible NVIDIA driver):
```powershell
pip uninstall -y torch torchvision onnxruntime
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install "onnxruntime-gpu[cuda,cudnn]"
```
Install `torch` and `torchvision` together from the same CUDA index; Ultralytics requires their compiled operators
to match. Then restart SmartCull and enable **Use GPU if available** on the Import screen. Check
`torch.cuda.is_available()` and `onnxruntime.get_available_providers()` if it still reports CPU.

## The 4 screens
1. **Import** - drag-and-drop (files are copied into `~/.smartcull/imports`), or **Open folder...** (server-side picker,
   analysed in place). Recent folders; analysis options (duplicates, faces, text index, video sampling, GPU).
2. **Analyze** - progress, cancel; results are cached per file, so re-opening a folder is instant.
3. **Review** - library views (All / Recommended / Rejected / Duplicate groups / Videos), filters, text search with
   retrieved video moments, find-a-person by reference photo, detail panel with Keep / Reject. Double-click a video
   (or "Open in video view") for the moment view: player, sampled-frame timeline (usable / shaky / blurred),
   moment results, timestamps, clip health, **Keep segment**.
   Keys: arrows move, `K` keep, `R` reject, `Enter` opens a video; in video view `Space` plays, arrows seek 5 s.
4. **Export** - kept photos and videos are copied, kept segments are cut with ffmpeg, `manifest.csv` is written.
   Export into the media folder is refused; originals are only ever read.

Recommendations are automatic (best of each duplicate group, no blur / closed eyes / bad exposure / shake) and every
one can be overridden; the "selected for export" counter is what Export will process.

## Layout
```
run.py                      launcher (uvicorn + opens the browser)
smartcull/
  config.py schemas.py      settings + the API contract (pydantic)
  dummy.py                  placeholder engine for fast UI iteration (same contract, fake data)
  web/                      index.html, app.css, app.js  (the whole UI)
  api/                      app.py (routes), review.py (tiles, decisions, search, export), extras.py (folder picker,
                            upload, recent, prefs), jobs.py (background jobs)
  engine/                   base.py (interface), real.py, models.py, photos.py, videos.py, segments.py, prompts.py,
                            refs.py, media.py, store.py, export.py
tests/                      test_api_dummy.py, test_real_pipeline.py (fake models), ui_smoke.mjs (jsdom, see below)
```

## Tests
```bash
pip install pytest && python -m pytest tests
# UI smoke test (drives index.html + app.js in jsdom against a running dummy server):
npm i jsdom && SMARTCULL_DUMMY=1 SMARTCULL_PORT=8765 SMARTCULL_NO_BROWSER=1 python run.py &
node tests/ui_smoke.mjs http://localhost:8765 /tmp/export-test
```

## Notes
* Numpy search replaces FAISS and per-file `.npz` caching replaces Redis. HEIC/RAW are skipped and reported.
* Changing a threshold (Settings API) rebuilds flags/groups instantly; analysis options / sampling re-analyse.
  The real engine's SigLIP text/image index requires `sentencepiece` (included in `requirements-real.txt`).
* The dummy engine and the real engine return identical shapes, so the UI is developed against `dummy.py`.
