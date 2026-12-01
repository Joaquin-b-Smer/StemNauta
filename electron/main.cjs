const { app, BrowserWindow, ipcMain, shell } = require("electron");
const fs = require("fs");
const os = require("os");
const path = require("path");
const { Worker } = require("worker_threads");

const IS_DEV = process.env.STEMNAUTA_DEV === "1";

// Enable WebGPU adapter probing in renderer so we know exact GPU name & shader-f16 support
app.commandLine.appendSwitch("enable-unsafe-webgpu");

let mainWindow = null;
let activeNativeWorker = null;

function getModelsDir() {
  const dir = path.join(app.getPath("userData"), "models");
  fs.mkdirSync(dir, { recursive: true });
  return dir;
}

function resolveWorkerPath() {
  const raw = path.join(__dirname, "native-demucs-worker.cjs");
  if (raw.includes("app.asar")) {
    const unpacked = raw.replace("app.asar", "app.asar.unpacked");
    if (fs.existsSync(unpacked)) return unpacked;
  }
  return raw;
}

function getCachedNativeProfiles() {
  const dir = getModelsDir();
  const check = (name) => {
    const p = path.join(dir, name);
    return fs.existsSync(p) && fs.statSync(p).size > 20_000_000;
  };
  return {
    "webgpu-fp16": check("htdemucs_6s_webgpu_fp16.onnx"),
    "webgpu-fp32": check("htdemucs_6s_webgpu_fp32.onnx"),
    wasm: check("htdemucs_6s_cpu_fp16w.onnx"),
  };
}

function createWindow() {
  const iconPath = path.join(__dirname, "icon.png");
  mainWindow = new BrowserWindow({
    width: 1360,
    height: 900,
    minWidth: 960,
    minHeight: 680,
    title: "StemNauta by JoApps — App de Escritorio (Motor Nativo C++)",
    icon: fs.existsSync(iconPath) ? iconPath : undefined,
    backgroundColor: "#0A0A0A",
    autoHideMenuBar: true,
    webPreferences: {
      preload: path.join(__dirname, "preload.cjs"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: false,
    },
  });

  if (IS_DEV) {
    mainWindow.loadURL("http://127.0.0.1:5173");
  } else {
    mainWindow.loadFile(path.join(__dirname, "..", "dist", "index.html"));
  }

  mainWindow.webContents.setWindowOpenHandler(({ url }) => {
    if (/^https?:\/\//i.test(url)) {
      shell.openExternal(url);
    }
    return { action: "deny" };
  });

  mainWindow.on("closed", () => {
    if (activeNativeWorker) {
      activeNativeWorker.terminate().catch(() => {});
      activeNativeWorker = null;
    }
    mainWindow = null;
  });
}

ipcMain.on("stemnauta:open-external", (_evt, url) => {
  if (typeof url === "string" && /^https?:\/\//i.test(url)) {
    shell.openExternal(url);
  }
});

ipcMain.handle("stemnauta:native-info", () => {
  return {
    available: true,
    platform: process.platform,
    cpuCores: Math.max(1, os.cpus().length),
    modelsDir: getModelsDir(),
    cachedProfiles: getCachedNativeProfiles(),
  };
});

ipcMain.handle("stemnauta:native-cancel", async () => {
  if (activeNativeWorker) {
    const w = activeNativeWorker;
    activeNativeWorker = null;
    await w.terminate().catch(() => {});
  }
  return true;
});

ipcMain.handle("stemnauta:native-separate", (evt, payload) => {
  return new Promise((resolve, reject) => {
    if (activeNativeWorker) {
      activeNativeWorker.terminate().catch(() => {});
      activeNativeWorker = null;
    }

    const left =
      payload.left instanceof Float32Array
        ? payload.left
        : new Float32Array(
            payload.left.buffer,
            payload.left.byteOffset,
            Math.floor(payload.left.byteLength / 4)
          );
    const right =
      payload.right instanceof Float32Array
        ? payload.right
        : new Float32Array(
            payload.right.buffer,
            payload.right.byteOffset,
            Math.floor(payload.right.byteLength / 4)
          );

    const worker = new Worker(resolveWorkerPath(), {
      workerData: {
        left,
        right,
        overlapSamples: payload.overlapSamples || 11025,
        preferredMode: payload.preferredMode || "auto",
        hasWebGpu: Boolean(payload.hasWebGpu),
        hasShaderF16: Boolean(payload.hasShaderF16),
        adapterName: payload.adapterName || null,
        modelsDir: getModelsDir(),
      },
    });
    activeNativeWorker = worker;

    let settled = false;

    worker.on("message", (msg) => {
      if (!msg || settled) return;
      if (msg.type === "progress") {
        if (!evt.sender.isDestroyed()) {
          evt.sender.send("stemnauta:native-progress", msg);
        }
      } else if (msg.type === "done") {
        settled = true;
        if (activeNativeWorker === worker) activeNativeWorker = null;
        resolve({
          stemWavBytes: msg.stemWavBytes,
          elapsedSeconds: msg.elapsedSeconds,
          backend: msg.backend,
          adapterName: msg.adapterName,
          cpuThreads: msg.cpuThreads,
        });
      } else if (msg.type === "error") {
        settled = true;
        if (activeNativeWorker === worker) activeNativeWorker = null;
        reject(new Error(msg.error || "Error en el motor nativo de separación."));
      }
    });

    worker.on("error", (err) => {
      if (settled) return;
      settled = true;
      if (activeNativeWorker === worker) activeNativeWorker = null;
      reject(err);
    });

    worker.on("exit", (code) => {
      if (settled) return;
      settled = true;
      if (activeNativeWorker === worker) activeNativeWorker = null;
      if (code !== 0) {
        reject(new Error("ABORTED_BY_USER"));
      }
    });
  });
});

app.whenReady().then(() => {
  createWindow();

  app.on("activate", () => {
    if (BrowserWindow.getAllWindows().length === 0) {
      createWindow();
    }
  });
});

app.on("window-all-closed", () => {
  if (process.platform !== "darwin") {
    app.quit();
  }
});
