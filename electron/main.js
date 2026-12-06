"use strict";

const { app, BrowserWindow, Menu, dialog, ipcMain, shell } = require("electron");
const { spawn, execFileSync } = require("child_process");
const fs = require("fs");
const http = require("http");
const net = require("net");
const path = require("path");

const ROOT = path.resolve(__dirname, "..");

if (process.env.SMARTCULL_USER_DATA) {
  app.setPath("userData", path.resolve(process.env.SMARTCULL_USER_DATA));
}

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

function setStartupStatus(message) {
  if (mainWin && !mainWin.isDestroyed()) {
    mainWin.webContents.send("smartcull:startup-status", message);
  }
}

function runPythonCommand(python, args, backendDir, statusLabel) {
  return new Promise((resolve, reject) => {
    const proc = spawn(python, args, {
      cwd: backendDir,
      env: { ...process.env, PYTHONUNBUFFERED: "1" },
      stdio: ["ignore", "pipe", "pipe"],
      windowsHide: true,
    });
    let tail = "";
    const capture = (chunk) => {
      const lines = chunk.toString().split(/\r?\n/).filter(Boolean);
      for (const line of lines) {
        tail = `${tail}${line}\n`.slice(-5000);
        if (/downloading|installing collected|successfully installed/i.test(line)) {
          setStartupStatus(line.slice(-120));
        }
      }
    };
    proc.stdout.on("data", capture);
    proc.stderr.on("data", capture);
    proc.on("error", reject);
    proc.on("close", (code) => {
      if (code === 0) {
        if (statusLabel) console.log(`${statusLabel}=0`);
        resolve();
      }
      else reject(new Error(`Dependency installation failed with exit code ${code}.\n\n${tail}`));
    });
  });
}

function createVirtualEnv(python, venvDir, backendDir) {
  return runPythonCommand(python, ["-m", "venv", venvDir], backendDir, "FIRST_LAUNCH_VENV_CREATED");
}

function runDependencyInstall(python, backendDir) {
  const requirements = path.join(backendDir, "requirements-real.txt");
  return runPythonCommand(python, [
    "-m", "pip", "install", "--disable-pip-version-check", "--upgrade", "--prefer-binary",
    "-r", requirements,
  ], backendDir, "FIRST_LAUNCH_PIP_EXIT");
}

function hasInstalledDependencies(python, backendDir) {
  return new Promise((resolve, reject) => {
    const proc = spawn(python, [
      "-c", "import cv2, fastapi, httpx, insightface, multipart, numpy, onnxruntime, PIL, pydantic, sentencepiece, torch, transformers, ultralytics, uvicorn; from importlib.metadata import version; assert torch.version.cuda; version('onnxruntime-gpu')",
    ], {
      cwd: backendDir,
      env: { ...process.env, PYTHONPATH: backendDir },
      stdio: ["ignore", "pipe", "pipe"],
      windowsHide: true,
    });
    let output = "";
    proc.stdout.on("data", (chunk) => { output = `${output}${chunk}`.slice(-3000); });
    proc.stderr.on("data", (chunk) => { output = `${output}${chunk}`.slice(-3000); });
    proc.on("error", reject);
    proc.on("close", (code) => {
      resolve(code === 0);
    });
  });
}

async function ensurePackagedDependencies() {
  const backendDir = path.join(process.resourcesPath, "backend", "app");
  const bundledPython = path.join(process.resourcesPath, "backend", "python", "python.exe");
  const venvDir = path.join(app.getPath("userData"), "venv");
  const python = path.join(venvDir, "Scripts", "python.exe");
  const marker = path.join(venvDir, "smartcull-dependencies-installed.json");
  if (!fs.existsSync(bundledPython)) throw new Error(`Bundled Python runtime is missing: ${bundledPython}`);

  if (!fs.existsSync(python)) {
    await createVirtualEnv(bundledPython, venvDir, backendDir);
  }

  // A marker can survive a partial upgrade or an interrupted install. Trust the
  // interpreter's imports, not the marker, before skipping the first-run flow.
  if (await hasInstalledDependencies(python, backendDir)) {
    fs.writeFileSync(marker, JSON.stringify({ installedAt: new Date().toISOString(), source: "venv" }, null, 2));
    console.log("FIRST_LAUNCH_DEPENDENCIES_PRESENT=true");
    return true;
  }

  const testAccept = process.env.SMARTCULL_TEST_ACCEPT_DEPENDENCY_PROMPT === "1";
  console.log("FIRST_LAUNCH_DEPENDENCY_PROMPT=shown");
  const answer = testAccept ? { response: 0 } : await dialog.showMessageBox(mainWin, {
    type: "info",
    title: "Install SmartCull AI libraries",
    message: "SmartCull needs to install its AI libraries before the first use.",
    detail: "This one-time download is several gigabytes. It includes GPU-enabled PyTorch and ONNX Runtime. NVIDIA CUDA is used when available; otherwise SmartCull falls back to CPU. An internet connection is required.",
    buttons: ["Install libraries", "Quit"],
    defaultId: 0,
    cancelId: 1,
    noLink: true,
  });
  if (answer.response !== 0) return false;

  fs.mkdirSync(venvDir, { recursive: true });
  setStartupStatus("Downloading and installing GPU-enabled AI libraries…");
  await runDependencyInstall(python, backendDir);
  if (!(await hasInstalledDependencies(python, backendDir))) {
    throw new Error("The GPU-enabled AI libraries were installed but could not be imported by the app's virtual environment.");
  }
  fs.writeFileSync(marker, JSON.stringify({ installedAt: new Date().toISOString() }, null, 2));
  console.log("FIRST_LAUNCH_DEPENDENCIES_INSTALLED=true");
  return true;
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
  const packagedPython = app.isPackaged
    ? path.join(app.getPath("userData"), "venv", "Scripts", "python.exe")
    : null;
  if (packagedPython && !fs.existsSync(packagedPython)) {
    throw new Error(`SmartCull virtual environment is missing: ${packagedPython}`);
  }
  const command = packagedPython || findPython();
  const args = ["-m", "smartcull.api.server"];
  let cwd = ROOT;
  const env = {
    ...process.env,
    SMARTCULL_HOST: "127.0.0.1",
    SMARTCULL_PORT: String(port),
    SMARTCULL_NO_BROWSER: "1",
    PYTHONUNBUFFERED: "1",
  };
  if (packagedPython) {
    cwd = path.join(app.getPath("userData"), "models");
    fs.mkdirSync(cwd, { recursive: true });
    const sourceDir = path.join(process.resourcesPath, "backend", "app");
    env.PYTHONPATH = sourceDir;
    if (!process.env.SMARTCULL_HOME) env.SMARTCULL_HOME = path.join(app.getPath("userData"), "data");
  }
  backendStderr = [];
  backendProc = spawn(command, args, {
    cwd,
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
    :root{color-scheme:light;--bg:#FFFFFF;--bg-drop:#F6F7F9;--panel:#FFFFFF;--border:#E6E7EB;--border-ctl:#D0D2D8;--text:#111111;--muted:#686B73;--accent:#FF5470;--on-accent:#FFFFFF;--chip:#0C0D10}
    *{box-sizing:border-box}html,body{height:100%;margin:0}
    body{overflow:hidden;background:linear-gradient(140deg,#FFFFFF 0%,#FAFAFB 48%,#F1F2F4 100%);color:var(--text);font-family:Inter,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
    .intro{position:fixed;inset:0;display:grid;place-items:center;background:linear-gradient(140deg,#FFFFFF 0%,#FAFAFB 48%,#F1F2F4 100%);overflow:hidden}
    .camera{width:min(46vw,300px);min-width:200px;transform:translateX(70vw) rotate(-320deg);opacity:0;will-change:transform;
      --bg:#FFFFFF;--bg-drop:#F6F7F9;--panel:#FFFFFF;--border:#E6E7EB;--border-ctl:#D0D2D8;--accent:#FF5470;--chip:#0C0D10;
      filter:drop-shadow(0 24px 36px rgba(0,0,0,.42))}
    .camera svg{display:block;width:100%;height:auto;overflow:visible}
    .camera.fly{animation:fly 1.5s cubic-bezier(.16,.84,.3,1) forwards}
    @keyframes fly{0%{transform:translateX(70vw) rotate(-320deg);opacity:0}15%{opacity:1}100%{transform:translateX(0) rotate(0);opacity:1}}
    .shutter{transition:transform .12s ease;transform-box:fill-box;transform-origin:center}.camera.click .shutter{transform:translateY(5px)}
    .flash{position:absolute;inset:0;opacity:0;pointer-events:none;z-index:3;background:radial-gradient(circle at 50% 50%,color-mix(in srgb,var(--accent) 24%,transparent),color-mix(in srgb,var(--bg) 48%,transparent) 60%,transparent)}
    .flash.go{animation:flash 1.3s ease-out forwards}@keyframes flash{0%{opacity:0}12%{opacity:.75}100%{opacity:0}}
    .reveal{position:absolute;inset:0;z-index:2;display:grid;place-content:center;justify-items:center;gap:1.35rem;text-align:center;background:linear-gradient(140deg,#FFFFFF 0%,#FAFAFB 48%,#F1F2F4 100%);opacity:0;pointer-events:none;transition:opacity .8s ease}
    .reveal.show{opacity:1;pointer-events:auto}.eyebrow{margin:0 0 -.65rem;color:var(--muted);font-size:.68rem;font-weight:700;letter-spacing:.24em;text-transform:uppercase}
    .reveal h1{margin:0;font-family:Georgia,"Times New Roman",serif;font-size:clamp(2.8rem,9vw,6.2rem);font-weight:500;letter-spacing:-.055em;line-height:.98;color:var(--text)}
    .reveal h1 span{color:var(--accent)}.reveal p{margin:0;color:var(--muted);font-size:1rem;max-width:30ch;line-height:1.5}
    .reveal .title,.reveal p,.reveal .eyebrow,.reveal .explore{opacity:0;transform:translateY(14px);transition:opacity .6s ease,transform .6s ease}
    .reveal.show .title{opacity:1;transform:none;transition-delay:.45s}.reveal.show p,.reveal.show .eyebrow{opacity:1;transform:none;transition-delay:.7s}.reveal.show .explore{opacity:1;transform:none;transition-delay:1s}
    .explore{background:var(--accent);color:var(--on-accent);border:0;border-radius:999px;padding:.9rem 2.1rem;font-family:inherit;font-size:.95rem;font-weight:700;letter-spacing:.01em;box-shadow:0 8px 26px color-mix(in srgb,var(--accent) 25%,transparent);cursor:pointer;transition:filter .2s ease,transform .2s ease}
    .explore:hover:enabled{filter:brightness(1.08);transform:translateY(-2px)}.explore:active{transform:scale(.97)}.explore:disabled{opacity:.58;cursor:wait}
    .status{position:absolute;top:calc(50% + 180px);color:var(--muted);font-size:12px}
    .wipe{position:fixed;inset:0;background:var(--bg);clip-path:circle(0% at 50% 70%);pointer-events:none;z-index:5}
    .wipe.go{animation:wipe .7s cubic-bezier(.7,0,.2,1) forwards}@keyframes wipe{to{clip-path:circle(150% at 50% 70%)}}
    @media(prefers-reduced-motion:reduce){.camera.fly,.flash.go,.wipe.go{animation-duration:.01s}.reveal,.reveal *{transition-duration:.01s!important;transition-delay:0s!important}}
  </style></head><body><main class="intro" id="intro">
    <div class="camera" id="camera" aria-hidden="true"><svg viewBox="0 0 240 170" xmlns="http://www.w3.org/2000/svg">
      <rect x="82" y="8" width="76" height="26" rx="8" fill="var(--border)"/><rect class="shutter" x="176" y="14" width="30" height="12" rx="5" fill="var(--accent)"/>
      <rect x="30" y="16" width="34" height="18" rx="5" fill="var(--panel)"/><rect x="4" y="28" width="232" height="132" rx="26" fill="var(--panel)"/>
      <rect x="4" y="28" width="232" height="30" rx="26" fill="var(--bg-drop)"/><circle cx="120" cy="100" r="46" fill="var(--border-ctl)"/><circle cx="120" cy="100" r="34" fill="var(--chip)"/>
      <circle cx="120" cy="100" r="20" fill="var(--bg)"/><circle cx="110" cy="90" r="6" fill="var(--accent)" opacity=".55"/><circle cx="36" cy="82" r="5" fill="var(--border-ctl)"/>
    </svg></div><div class="flash" id="flash"></div>
    <section class="reveal" id="reveal"><div class="eyebrow">AI PHOTO &amp; VIDEO CULLING</div><h1 class="title">SmartCull <span>AI</span></h1><p>Make room for your best moments.</p><button class="explore" id="explore" disabled>Explore</button>
      <small class="status" id="status">Starting your media engine…</small></section>
  </main><div class="wipe" id="wipe"></div>
  <script>const $=id=>document.getElementById(id),camera=$('camera'),flash=$('flash'),reveal=$('reveal'),button=$('explore'),status=$('status');
    const wait=ms=>new Promise(resolve=>setTimeout(resolve,ms));
    async function playIntro(){await wait(400);camera.classList.add('fly');await wait(1700);camera.classList.add('click');await wait(160);flash.classList.add('go');await wait(300);reveal.classList.add('show');}
    window.smartcullDesktop?.onStartupStatus?.(message=>{status.textContent=message;});
    window.smartcullDesktop?.onStartupReady?.(()=>{button.disabled=false;status.textContent='Your media engine is ready';});
    button.addEventListener('click',async()=>{if(button.disabled)return;$('wipe').classList.add('go');await wait(650);window.smartcullDesktop?.startApp?.();});playIntro();</script>
  </body></html>`;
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

ipcMain.on("smartcull:startup-ready", (event) => {
  if (mainWin && !mainWin.isDestroyed() && event.sender === mainWin.webContents) {
    mainWin.webContents.send("smartcull:startup-ready");
  }
});

ipcMain.on("smartcull:explore", (event) => {
  if (!mainWin || mainWin.isDestroyed() || event.sender !== mainWin.webContents) return;
  mainWin.loadURL(baseUrl).then(showMainWindow).catch((err) => {
    dialog.showErrorBox("SmartCull AI failed to open", err.message || String(err));
  });
});

app.whenReady().then(async () => {
  buildMenu();
  createWindow();

  try {
    if (app.isPackaged && !baseUrl && !(await ensurePackagedDependencies())) {
      shuttingDown = true;
      app.quit();
      return;
    }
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
      mainWin.webContents.send("smartcull:startup-ready");
      if (process.env.SMARTCULL_SMOKE_EXIT === "1") {
        await mainWin.loadURL(baseUrl);
        showMainWindow();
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
    if (process.env.SMARTCULL_SMOKE_EXIT === "1") app.exit(1);
    else app.quit();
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
