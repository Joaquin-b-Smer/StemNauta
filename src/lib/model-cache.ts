/**
 * Browser-side IndexedDB cache for WebGPU-verified 6-stem HTDemucs ONNX models
 * (all MIT license, CORS `*`, exact I/O `mix [1,2,343980] -> stems [1,6,2,343980]`):
 *
 * - `webgpu-fp16` (`aruiki/stemstudio-htdemucs-onnx/htdemucs_6s.opt.fp16.istft.s2s.onnx.gzbin`, 109 MB):
 *     Pre-optimized BEFORE FP16 + inverse-STFT statically folded -> ultra-fast on WebGPU
 *     adapters that support the `shader-f16` feature (RTX/GTX 16+, AMD RDNA2+, Apple Silicon, Intel Xe).
 * - `webgpu-fp32` (`kramp/htdemucs-6s-webgpu-onnx/htdemucs_6s.onnx`, 272 MB):
 *     Pure FP32 with `ConstantOfShape` constant-folded offline (`ORT_ENABLE_BASIC`) -> runs
 *     natively on WebGPU adapters WITHOUT `shader-f16` (e.g., AMD GCN-4 / RX 400-500, GTX 10-series,
 *     older Intel GPUs) with zero `requires f16` shader errors!
 * - `wasm` (`aruiki/stemstudio-htdemucs-onnx/htdemucs_6s.opt.fp16w.onnx.gzbin`, 109 MB):
 *     Low-heap graph (~1.2 GB vs 3.2 GB) for fast multithreaded CPU WASM SIMD execution.
 *
 * Detects gzip strictly by magic bytes (`0x1f 0x8b`) and inflates natively via
 * `DecompressionStream('gzip')`. Cached in IndexedDB so all subsequent runs work 100% offline.
 */

export const LOCAL_MODEL_URL = "./models/demucs.onnx";

export type ModelProfile = "webgpu-fp16" | "webgpu-fp32" | "wasm";

export interface ModelProfileSpec {
  id: ModelProfile;
  url: string;
  cacheKey: string;
  approxMb: number;
  label: string;
  shortLabel: string;
}

export const MODEL_PROFILES: Record<ModelProfile, ModelProfileSpec> = {
  "webgpu-fp16": {
    id: "webgpu-fp16",
    url: "https://huggingface.co/aruiki/stemstudio-htdemucs-onnx/resolve/main/htdemucs_6s.opt.fp16.istft.s2s.onnx.gzbin",
    cacheKey: "htdemucs_6s_webgpu_fp16_istft_v1",
    approxMb: 109,
    label: "Demucs 6s WebGPU FP16",
    shortLabel: "WebGPU FP16",
  },
  "webgpu-fp32": {
    id: "webgpu-fp32",
    url: "https://huggingface.co/kramp/htdemucs-6s-webgpu-onnx/resolve/main/htdemucs_6s.onnx",
    cacheKey: "htdemucs_6s_webgpu_fp32_v1",
    approxMb: 272,
    label: "Demucs 6s WebGPU FP32",
    shortLabel: "WebGPU FP32",
  },
  wasm: {
    id: "wasm",
    url: "https://huggingface.co/aruiki/stemstudio-htdemucs-onnx/resolve/main/htdemucs_6s.opt.fp16w.onnx.gzbin",
    cacheKey: "htdemucs_6s_wasm_fp16w_v1",
    approxMb: 109,
    label: "Demucs 6s CPU WASM",
    shortLabel: "CPU WASM",
  },
};

export const WEBGPU_MODEL_URL = MODEL_PROFILES["webgpu-fp16"].url;
export const WEBGPU_MODEL_CACHE_KEY = MODEL_PROFILES["webgpu-fp16"].cacheKey;
export const WASM_MODEL_URL = MODEL_PROFILES.wasm.url;
export const WASM_MODEL_CACHE_KEY = MODEL_PROFILES.wasm.cacheKey;
export const MODEL_APPROX_MB = MODEL_PROFILES["webgpu-fp16"].approxMb;

const DB_NAME = "stemnauta-ai-models";
const DB_VERSION = 1;
const STORE_NAME = "models";

function openModelDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === "undefined") {
      reject(new Error("IndexedDB no disponible en este navegador."));
      return;
    }
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        db.createObjectStore(STORE_NAME);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error("Error abriendo IndexedDB."));
  });
}

export async function isModelProfileCachedInBrowser(
  profile: ModelProfile
): Promise<boolean> {
  try {
    const db = await openModelDb();
    return await new Promise<boolean>((resolve) => {
      const tx = db.transaction(STORE_NAME, "readonly");
      const store = tx.objectStore(STORE_NAME);
      const req = store.getAllKeys();
      req.onsuccess = () => {
        db.close();
        const keys = (req.result || []) as string[];
        resolve(keys.includes(MODEL_PROFILES[profile].cacheKey));
      };
      req.onerror = () => {
        db.close();
        resolve(false);
      };
    });
  } catch {
    return false;
  }
}

export async function isAnyModelCachedInBrowser(): Promise<boolean> {
  try {
    const db = await openModelDb();
    return await new Promise<boolean>((resolve) => {
      const tx = db.transaction(STORE_NAME, "readonly");
      const store = tx.objectStore(STORE_NAME);
      const req = store.getAllKeys();
      req.onsuccess = () => {
        db.close();
        const keys = (req.result || []) as string[];
        resolve(
          Object.values(MODEL_PROFILES).some((p) => keys.includes(p.cacheKey))
        );
      };
      req.onerror = () => {
        db.close();
        resolve(false);
      };
    });
  } catch {
    return false;
  }
}

export async function loadCachedModelBuffer(
  key: string
): Promise<ArrayBuffer | null> {
  try {
    const db = await openModelDb();
    return await new Promise<ArrayBuffer | null>((resolve) => {
      const tx = db.transaction(STORE_NAME, "readonly");
      const req = tx.objectStore(STORE_NAME).get(key);
      req.onsuccess = () => {
        db.close();
        const val = req.result;
        if (val instanceof ArrayBuffer && val.byteLength > 20_000_000) {
          resolve(val);
        } else if (val instanceof Uint8Array && val.byteLength > 20_000_000) {
          const copy = new Uint8Array(val.byteLength);
          copy.set(val);
          resolve(copy.buffer);
        } else {
          resolve(null);
        }
      };
      req.onerror = () => {
        db.close();
        resolve(null);
      };
    });
  } catch {
    return null;
  }
}

export async function saveCachedModelBuffer(
  buffer: ArrayBuffer,
  key: string
): Promise<void> {
  try {
    const db = await openModelDb();
    await new Promise<void>((resolve) => {
      const tx = db.transaction(STORE_NAME, "readwrite");
      tx.objectStore(STORE_NAME).put(buffer, key);
      tx.oncomplete = () => {
        db.close();
        resolve();
      };
      tx.onerror = () => {
        db.close();
        resolve();
      };
    });
  } catch {
    // Non-fatal if browser quota is tight — model still runs from RAM
  }
}

export async function clearCachedModelBuffer(key: string): Promise<void> {
  try {
    const db = await openModelDb();
    await new Promise<void>((resolve) => {
      const tx = db.transaction(STORE_NAME, "readwrite");
      tx.objectStore(STORE_NAME).delete(key);
      tx.oncomplete = () => {
        db.close();
        resolve();
      };
      tx.onerror = () => {
        db.close();
        resolve();
      };
    });
  } catch {
    // ignore
  }
}

/**
 * Inflate `.gzbin` streams strictly by checking gzip magic bytes (`0x1f 0x8b`),
 * never by filename or HTTP header (avoids double-decompression bugs).
 */
export async function inflateModelIfGzipped(
  rawBuffer: ArrayBuffer
): Promise<Uint8Array> {
  const bytes = new Uint8Array(rawBuffer);
  if (bytes.byteLength >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b) {
    if (typeof DecompressionStream === "undefined") {
      throw new Error(
        "Tu navegador no soporta DecompressionStream('gzip'). Actualizá Chrome, Edge, Firefox o Safari."
      );
    }
    const stream = new Blob([bytes])
      .stream()
      .pipeThrough(new DecompressionStream("gzip"));
    const inflated = await new Response(stream).arrayBuffer();
    return new Uint8Array(inflated);
  }
  return bytes;
}
