const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("stemNautaDesktop", {
  platform: process.platform,
  version: "1.0.0",
  openExternal: (url) => ipcRenderer.send("stemnauta:open-external", url),
});
