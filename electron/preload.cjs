const { contextBridge, ipcRenderer } = require("electron");

const port = Number(process.env.STEMNAUTA_PORT || 8765);

contextBridge.exposeInMainWorld("stemNautaDesktop", {
  backendUrl: `http://127.0.0.1:${port}`,
  platform: process.platform,
  version: "1.0.0",
  openExternal: (url) => ipcRenderer.send("stemnauta:open-external", url),
});
