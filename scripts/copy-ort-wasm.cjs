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

// Copy ONLY the lean runtimes that stay safely under Cloudflare Pages' 25 MiB limit:
// - ort-wasm-simd-threaded.jspi.wasm (~17.09 MB) -> WebGPU (GPU FP16) + JSPI
// - ort-wasm-simd-threaded.wasm      (~14.16 MB) -> Multithreaded CPU WASM SIMD
const filesToCopy = [
  "ort-wasm-simd-threaded.wasm",
  "ort-wasm-simd-threaded.mjs",
  "ort-wasm-simd-threaded.jspi.wasm",
  "ort-wasm-simd-threaded.jspi.mjs",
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
console.log(
  "[copy-ort-wasm] Assets WebGPU (JSPI) y CPU WASM de onnxruntime-web copiados a public/ort/"
);
