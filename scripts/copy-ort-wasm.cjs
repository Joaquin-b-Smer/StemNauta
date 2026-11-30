const fs = require("fs");
const path = require("path");

const srcDir = path.join(
  __dirname,
  "..",
  "node_modules",
  "onnxruntime-web",
  "dist"
);
const destDir = path.join(__dirname, "..", "public", "ort");

// Only copy the lean SIMD/threaded WASM files (~14.8 MB + 24 KB),
// staying safely under Cloudflare Pages' 25 MiB per-file asset limit!
const filesToCopy = [
  "ort-wasm-simd-threaded.wasm",
  "ort-wasm-simd-threaded.mjs",
];

fs.mkdirSync(destDir, { recursive: true });

for (const file of filesToCopy) {
  const from = path.join(srcDir, file);
  const to = path.join(destDir, file);
  if (fs.existsSync(from)) {
    fs.copyFileSync(from, to);
  } else {
    console.warn(`[copy-ort-wasm] Advertencia: no se encontró ${from}`);
  }
}
console.log("[copy-ort-wasm] Assets WASM de onnxruntime-web copiados a public/ort/");
