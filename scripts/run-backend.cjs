const { spawn } = require("child_process");
const fs = require("fs");
const path = require("path");

const backendDir = path.join(__dirname, "..", "backend");
const pythonExe =
  process.platform === "win32"
    ? path.join(backendDir, ".venv", "Scripts", "python.exe")
    : path.join(backendDir, ".venv", "bin", "python3");

const resolvedPython = fs.existsSync(pythonExe)
  ? pythonExe
  : process.platform === "win32"
    ? "python"
    : "python3";

const child = spawn(resolvedPython, [path.join(backendDir, "main.py")], {
  cwd: backendDir,
  stdio: "inherit",
  env: {
    ...process.env,
    PYTHONUNBUFFERED: "1",
  },
});

child.on("exit", (code) => process.exit(code ?? 0));
