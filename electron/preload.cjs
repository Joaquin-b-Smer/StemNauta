const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("stemNautaDesktop", {
  isDesktop: true,
  platform: process.platform,
  version: "1.0.0",
  openExternal: (url) => ipcRenderer.send("stemnauta:open-external", url),
  getNativeInfo: () => ipcRenderer.invoke("stemnauta:native-info"),
  cancelNativeSeparation: () => ipcRenderer.invoke("stemnauta:native-cancel"),
  nativeSeparate: (payload) => ipcRenderer.invoke("stemnauta:native-separate", payload),
  onNativeProgress: (callback) => {
    const listener = (_evt, data) => callback(data);
    ipcRenderer.on("stemnauta:native-progress", listener);
    return () => ipcRenderer.removeListener("stemnauta:native-progress", listener);
  },
});
