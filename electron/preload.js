"use strict";

const { contextBridge, ipcRenderer, webUtils } = require("electron");

contextBridge.exposeInMainWorld("smartcullDesktop", {
  isElectron: true,
  pickFolder: (opts) => ipcRenderer.invoke("smartcull:pick-folder", opts),
  openPath: (targetPath) => ipcRenderer.invoke("smartcull:open-path", targetPath),
  statPaths: (paths) => ipcRenderer.invoke("smartcull:stat-paths", paths),
  getDroppedPaths: (files) =>
    Array.from(files || []).map((f) => {
      try {
        return webUtils ? webUtils.getPathForFile(f) : f.path || "";
      } catch (_) {
        return f.path || "";
      }
    }),
  onMenuOpenFolder: (cb) => {
    const handler = () => cb();
    ipcRenderer.on("smartcull:menu-open-folder", handler);
    return () => ipcRenderer.removeListener("smartcull:menu-open-folder", handler);
  },
});
