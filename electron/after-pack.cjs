/**
 * electron-builder afterPack hook:
 * Embeds `electron/icon.ico` and Windows file metadata into `StemNauta.exe`
 * using the cached `rcedit-x64.exe` directly (works without Developer Mode / admin
 * symlink permissions on Windows!).
 */

const { execFileSync } = require("child_process");
const fs = require("fs");
const os = require("os");
const path = require("path");

function findRcedit() {
  const localAppData =
    process.env.LOCALAPPDATA || path.join(os.homedir(), "AppData", "Local");
  const cacheDir = path.join(localAppData, "electron-builder", "Cache", "winCodeSign");
  if (!fs.existsSync(cacheDir)) return null;
  for (const entry of fs.readdirSync(cacheDir)) {
    const candidate = path.join(cacheDir, entry, "rcedit-x64.exe");
    if (fs.existsSync(candidate)) return candidate;
  }
  return null;
}

exports.default = async function afterPack(context) {
  if (context.electronPlatformName !== "win32") return;

  const exePath = path.join(
    context.appOutDir,
    `${context.packager.appInfo.productFilename}.exe`
  );
  const icoPath = path.join(__dirname, "icon.ico");
  if (!fs.existsSync(exePath) || !fs.existsSync(icoPath)) return;

  const rcedit = findRcedit();
  if (!rcedit) {
    console.warn("[StemNauta afterPack] rcedit-x64.exe no encontrado; omitiendo icono embebido en .exe");
    return;
  }

  console.log("[StemNauta afterPack] Embedding StemNauta icon & metadata into:", exePath);
  execFileSync(rcedit, [
    exePath,
    "--set-icon",
    icoPath,
    "--set-version-string",
    "ProductName",
    "StemNauta",
    "--set-version-string",
    "FileDescription",
    "StemNauta by JoApps — Separador de pistas y metrónomo inteligente",
    "--set-version-string",
    "CompanyName",
    "JoApps",
    "--set-version-string",
    "LegalCopyright",
    "Copyright © 2026 JoApps",
  ]);
};
