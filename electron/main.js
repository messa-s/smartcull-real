"use strict";

const { app, BrowserWindow, Menu, dialog, ipcMain, shell } = require("electron");
const { spawn, execFileSync } = require("child_process");
const fs = require("fs");
const http = require("http");
const net = require("net");
const path = require("path");

const ROOT = path.resolve(__dirname, "..");

let mainWin = null;
let backendProc = null;
let baseUrl = process.env.SMARTCULL_URL || "";
let backendStderr = [];
let shuttingDown = false;

function getFreePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.unref();
    srv.on("error", reject);
    srv.listen(0, "127.0.0.1", () => {
      const addr = srv.address();
      srv.close(() => resolve(addr.port));
    });
  });
}

function findPython() {
  if (process.env.SMARTCULL_PYTHON) return process.env.SMARTCULL_PYTHON;
  const venvPy = process.platform === "win32"
    ? path.join(ROOT, ".venv", "Scripts", "python.exe")
    : path.join(ROOT, ".venv", "bin", "python");
  if (fs.existsSync(venvPy)) return venvPy;
  return process.platform === "win32" ? "python" : "python3";
}

function checkHealth(url) {
  return new Promise((resolve) => {
    const req = http.get(`${url}/api/health`, { timeout: 1000 }, (res) => {
      res.resume();
      resolve(res.statusCode === 200);
    });
    req.on("error", () => resolve(false));
    req.on("timeout", () => {
      req.destroy();
      resolve(false);
    });
  });
}

async function waitForBackend(url, timeoutMs = 30000) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    if (backendProc && backendProc.exitCode !== null) {
      throw new Error(
        `Backend exited with code ${backendProc.exitCode}.\n\n${backendStderr.slice(-20).join("")}`
      );
    }
    if (await checkHealth(url)) return;
    await new Promise((r) => setTimeout(r, 120));
  }
  throw new Error(`Timed out waiting for SmartCull backend at ${url}.`);
}

function startBackend(port) {
  const py = findPython();
  const env = {
    ...process.env,
    SMARTCULL_HOST: "127.0.0.1",
    SMARTCULL_PORT: String(port),
    SMARTCULL_NO_BROWSER: "1",
    PYTHONUNBUFFERED: "1",
  };
  backendStderr = [];
  backendProc = spawn(py, ["-m", "smartcull.api.server"], {
    cwd: ROOT,
    env,
    stdio: ["ignore", "pipe", "pipe"],
    windowsHide: true,
  });

  backendProc.stdout.on("data", (chunk) => {
    process.stdout.write(chunk);
  });
  backendProc.stderr.on("data", (chunk) => {
    const text = chunk.toString();
    backendStderr.push(text);
    if (backendStderr.length > 60) backendStderr.shift();
    process.stderr.write(chunk);
  });
  backendProc.on("error", (err) => {
    backendStderr.push(String(err));
  });
}

function stopBackend() {
  if (!backendProc || backendProc.exitCode !== null) return;
  const pid = backendProc.pid;
  backendProc = null;
  if (!pid) return;
  try {
    if (process.platform === "win32") {
      execFileSync("taskkill", ["/PID", String(pid), "/T", "/F"], { stdio: "ignore", windowsHide: true });
    } else {
      process.kill(pid, "SIGTERM");
    }
  } catch (_) {
    // Process already exited.
  }
}

function splashDataUrl() {
  const html = `<!doctype html><html><head><meta charset="utf-8"><style>
    html,body{height:100%;margin:0;display:flex;align-items:center;justify-content:center;
      font-family:Inter,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
      background:#F2EEF6;color:#2A0B1C}
    @media (prefers-color-scheme: dark){html,body{background:#2A0B1C;color:#F7F1F4}}
    .box{text-align:center}
    .title{font-size:24px;font-weight:700;color:#C53F60;margin-bottom:8px}
    .sub{font-size:13px;opacity:.75}
  </style></head><body><div class="box"><div class="title">SmartCull AI</div>
  <div class="sub">Starting local media engine…</div></div></body></html>`;
  return "data:text/html;charset=utf-8," + encodeURIComponent(html);
}

function buildMenu() {
  const isMac = process.platform === "darwin";
  const template = [
    ...(isMac ? [{ role: "appMenu" }] : []),
    {
      label: "File",
      submenu: [
        {
          label: "Open Folder...",
          accelerator: "CmdOrCtrl+O",
          click: () => {
            if (mainWin) mainWin.webContents.send("smartcull:menu-open-folder");
          },
        },
        { type: "separator" },
        isMac ? { role: "close" } : { role: "quit" },
      ],
    },
    {
      label: "Edit",
      submenu: [
        { role: "undo" },
        { role: "redo" },
        { type: "separator" },
        { role: "cut" },
        { role: "copy" },
        { role: "paste" },
        { role: "selectAll" },
      ],
    },
    {
      label: "View",
      submenu: [
        { role: "reload" },
        { role: "forceReload" },
        { role: "toggleDevTools" },
        { type: "separator" },
        { role: "resetZoom" },
        { role: "zoomIn" },
        { role: "zoomOut" },
        { type: "separator" },
        { role: "togglefullscreen" },
      ],
    },
  ];
  Menu.setApplicationMenu(Menu.buildFromTemplate(template));
}

function showMainWindow() {
  if (!mainWin || mainWin.isDestroyed()) return;
  if (mainWin.isMinimized()) mainWin.restore();
  mainWin.show();
  mainWin.focus();
  mainWin.moveTop();
}

function createWindow() {
  mainWin = new BrowserWindow({
    width: 1380,
    height: 880,
    minWidth: 960,
    minHeight: 640,
    show: true,
    title: "SmartCull AI",
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true,
      nodeIntegration: false,
      spellcheck: false,
    },
  });

  mainWin.webContents.setWindowOpenHandler(({ url }) => {
    if (url.startsWith("http://") || url.startsWith("https://")) {
      shell.openExternal(url);
    }
    return { action: "deny" };
  });

  mainWin.webContents.on("will-navigate", (event, url) => {
    if (baseUrl && !url.startsWith(baseUrl) && !url.startsWith("data:")) {
      event.preventDefault();
    }
  });

  mainWin.once("ready-to-show", showMainWindow);
  mainWin.webContents.once("did-finish-load", showMainWindow);

  mainWin.on("closed", () => {
    mainWin = null;
  });

  mainWin.loadURL(splashDataUrl());
}

ipcMain.handle("smartcull:pick-folder", async (_event, opts = {}) => {
  const props = ["openDirectory"];
  if (opts.create) props.push("createDirectory", "promptToCreate");
  const dialogOpts = {
    title: opts.title || "Choose a folder",
    properties: props,
  };
  if (opts.defaultPath && fs.existsSync(opts.defaultPath)) {
    dialogOpts.defaultPath = opts.defaultPath;
  }
  const res = mainWin
    ? await dialog.showOpenDialog(mainWin, dialogOpts)
    : await dialog.showOpenDialog(dialogOpts);
  if (res.canceled || !res.filePaths.length) return null;
  return res.filePaths[0];
});

ipcMain.handle("smartcull:open-path", async (_event, targetPath) => {
  if (!targetPath || !fs.existsSync(targetPath)) {
    return { ok: false, error: `Path does not exist: ${targetPath}` };
  }
  const err = await shell.openPath(targetPath);
  return err ? { ok: false, error: err } : { ok: true };
});

ipcMain.handle("smartcull:stat-paths", async (_event, paths = []) => {
  return paths.map((p) => {
    try {
      const st = fs.statSync(p);
      return { path: p, isDirectory: st.isDirectory(), isFile: st.isFile() };
    } catch (_) {
      return { path: p, isDirectory: false, isFile: false };
    }
  });
});

app.whenReady().then(async () => {
  buildMenu();
  createWindow();

  try {
    if (!baseUrl) {
      const port = process.env.SMARTCULL_PORT
        ? Number(process.env.SMARTCULL_PORT)
        : await getFreePort();
      baseUrl = `http://127.0.0.1:${port}`;
      if (!(await checkHealth(baseUrl))) {
        startBackend(port);
        await waitForBackend(baseUrl);
      }
    } else {
      await waitForBackend(baseUrl);
    }
    if (mainWin) {
      await mainWin.loadURL(baseUrl);
      showMainWindow();
      if (process.env.SMARTCULL_SMOKE_EXIT === "1") {
        const ok = await mainWin.webContents.executeJavaScript(
          "Boolean(window.smartcullDesktop && window.smartcullDesktop.isElectron && document.querySelector('#screen-import'))"
        );
        console.log("ELECTRON_SMOKE_OK=" + ok);
        shuttingDown = true;
        stopBackend();
        app.exit(ok ? 0 : 1);
      }
    }
  } catch (err) {
    dialog.showErrorBox("SmartCull AI failed to start", err.message || String(err));
    shuttingDown = true;
    stopBackend();
    app.quit();
  }
});

app.on("before-quit", () => {
  shuttingDown = true;
  stopBackend();
});

app.on("window-all-closed", () => {
  shuttingDown = true;
  stopBackend();
  app.quit();
});

process.on("SIGINT", () => {
  if (!shuttingDown) {
    shuttingDown = true;
    stopBackend();
    app.quit();
  }
});
