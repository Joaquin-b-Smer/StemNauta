/**
 * Browser-side IndexedDB cache for WebGPU-verified 6-stem HTDemucs ONNX models
 * from `aruiki/stemstudio-htdemucs-onnx` (MIT license, CORS `*`):
 *
 * - WebGPU model (`htdemucs_6s.opt.fp16.istft.s2s.onnx.gzbin`, 108.6 MB):
 *     Pre-optimized BEFORE FP16 + inverse-STFT statically folded -> ZERO `ConstantOfShape`
 *     WebGPU crash, ZERO NaN overflow, ~1.4s WebGPU session build!
 * - CPU WASM model (`htdemucs_6s.opt.fp16w.onnx.gzbin`, 108.8 MB):
 *     Unoptimized FP16-weights graph -> 2.7x lower WASM heap (~1.2 GB vs 3.2 GB) for
 *     fast multithreaded CPU WASM execution!
 *
 * Detects gzip strictly by magic bytes (`0x1f 0x8b`) and inflates natively via
 * `DecompressionStream('gzip')`. Cached in IndexedDB so all subsequent runs work 100% offline.
 */

export const LOCAL_MODEL_URL = "./models/demucs.onnx";

export const WEBGPU_MODEL_URL =
  "https://huggingface.co/aruiki/stemstudio-htdemucs-onnx/resolve/main/htdemucs_6s.opt.fp16.istft.s2s.onnx.gzbin";
export const WEBGPU_MODEL_CACHE_KEY = "htdemucs_6s_webgpu_fp16_istft_v1";

export const WASM_MODEL_URL =
  "https://huggingface.co/aruiki/stemstudio-htdemucs-onnx/resolve/main/htdemucs_6s.opt.fp16w.onnx.gzbin";
export const WASM_MODEL_CACHE_KEY = "htdemucs_6s_wasm_fp16w_v1";

export const MODEL_APPROX_MB = 109;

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
          keys.includes(WEBGPU_MODEL_CACHE_KEY) ||
            keys.includes(WASM_MODEL_CACHE_KEY)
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
