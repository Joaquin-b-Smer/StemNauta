const { app, BrowserWindow, ipcMain, shell } = require("electron");
const { spawn } = require("child_process");
const fs = require("fs");
const http = require("http");
const path = require("path");

const IS_DEV = process.env.STEMNAUTA_DEV === "1" || !app.isPackaged;
const BACKEND_PORT = Number(process.env.STEMNAUTA_PORT || 8765);
const BACKEND_URL = `http://127.0.0.1:${BACKEND_PORT}`;

let mainWindow = null;
let backendProcess = null;

function getBackendDir() {
  if (app.isPackaged) {
    return path.join(process.resourcesPath, "backend");
  }
  return path.join(__dirname, "..", "backend");
}

function findPythonExecutable(backendDir) {
  const candidates =
    process.platform === "win32"
      ? [
          path.join(backendDir, ".venv", "Scripts", "python.exe"),
          path.join(app.getPath("userData"), "venv", "Scripts", "python.exe"),
          "python.exe",
          "python",
        ]
      : [
          path.join(backendDir, ".venv", "bin", "python3"),
          path.join(backendDir, ".venv", "bin", "python"),
          path.join(app.getPath("userData"), "venv", "bin", "python3"),
          "python3",
          "python",
        ];

  for (const candidate of candidates) {
    if (path.isAbsolute(candidate)) {
      if (fs.existsSync(candidate)) return candidate;
    } else {
      return candidate;
    }
  }
  return process.platform === "win32" ? "python" : "python3";
}

function checkBackendAlive() {
  return new Promise((resolve) => {
    const req = http.get(`${BACKEND_URL}/api/health`, (res) => {
      res.resume();
      resolve(res.statusCode === 200);
    });
    req.on("error", () => resolve(false));
    req.setTimeout(800, () => {
      req.destroy();
      resolve(false);
    });
  });
}

async function waitForBackend(maxWaitMs = 20000) {
  const start = Date.now();
  while (Date.now() - start < maxWaitMs) {
    if (await checkBackendAlive()) return true;
    await new Promise((r) => setTimeout(r, 400));
  }
  return false;
}

async function ensureBackendStarted() {
  // In dev mode (`npm run dev`), concurrently may have already booted backend
  if (await checkBackendAlive()) {
    return;
  }

  const backendDir = getBackendDir();
  const mainPy = path.join(backendDir, "main.py");
  if (!fs.existsSync(mainPy)) {
    console.error("[StemNauta] backend/main.py no encontrado en:", mainPy);
    return;
  }

  const pythonExe = findPythonExecutable(backendDir);
  const modelsDir = app.isPackaged
    ? path.join(app.getPath("userData"), "models")
    : path.join(backendDir, "models");
  const jobsDir = app.isPackaged
    ? path.join(app.getPath("userData"), "jobs")
    : path.join(backendDir, "jobs");

  fs.mkdirSync(modelsDir, { recursive: true });
  fs.mkdirSync(jobsDir, { recursive: true });

  const env = {
    ...process.env,
    STEMNAUTA_PORT: String(BACKEND_PORT),
    STEMNAUTA_MODELS_DIR: modelsDir,
    STEMNAUTA_JOBS_DIR: jobsDir,
    TORCH_HOME: modelsDir,
    PYTHONUNBUFFERED: "1",
  };

  backendProcess = spawn(pythonExe, [mainPy], {
    cwd: backendDir,
    env,
    stdio: ["ignore", "pipe", "pipe"],
    windowsHide: true,
  });

  backendProcess.stdout?.on("data", (d) => {
    process.stdout.write(`[StemNauta-Engine] ${d}`);
  });
  backendProcess.stderr?.on("data", (d) => {
    process.stderr.write(`[StemNauta-Engine] ${d}`);
  });
  backendProcess.on("exit", (code) => {
    console.log(`[StemNauta-Engine] Finalizado (código ${code})`);
    backendProcess = null;
  });

  await waitForBackend(20000);
}

function stopBackend() {
  if (!backendProcess) return;
  try {
    if (process.platform === "win32") {
      spawn("taskkill", ["/pid", String(backendProcess.pid), "/f", "/t"], {
        windowsHide: true,
      });
    } else {
      backendProcess.kill("SIGTERM");
    }
  } catch {
    // ignore
  }
  backendProcess = null;
}

function createWindow() {
  mainWindow = new BrowserWindow({
    width: 1360,
    height: 900,
    minWidth: 960,
    minHeight: 680,
    title: "StemNauta by JoApps",
    backgroundColor: "#0A0A0A",
    autoHideMenuBar: true,
    webPreferences: {
      preload: path.join(__dirname, "preload.cjs"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: false,
    },
  });

  if (IS_DEV && process.env.STEMNAUTA_DEV === "1") {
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
    mainWindow = null;
  });
}

ipcMain.on("stemnauta:open-external", (_evt, url) => {
  if (typeof url === "string" && /^https?:\/\//i.test(url)) {
    shell.openExternal(url);
  }
});

app.whenReady().then(async () => {
  await ensureBackendStarted();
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

app.on("will-quit", () => {
  stopBackend();
});
