/**
 * Browser-side IndexedDB cache for the Demucs ONNX model (~130 MB).
 * - Checks local self-hosted `./models/demucs.onnx` first.
 * - Falls back to verified Hugging Face CDN (`StemSplitio/htdemucs-6s-onnx`).
 * - Persists the downloaded ONNX ArrayBuffer in IndexedDB so subsequent runs
 *   work 100% offline with zero network downloads.
 */

export const LOCAL_MODEL_URL = "./models/demucs.onnx";

export const HF_CDN_MODEL_URL =
  "https://huggingface.co/StemSplitio/htdemucs-6s-onnx/resolve/main/htdemucs_6s_fp16weights.onnx";

export const MODEL_CACHE_KEY = "htdemucs_6s_fp16weights_v1";
export const MODEL_APPROX_MB = 130;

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

export async function isModelCachedInBrowser(
  key: string = MODEL_CACHE_KEY
): Promise<boolean> {
  try {
    const db = await openModelDb();
    return await new Promise<boolean>((resolve) => {
      const tx = db.transaction(STORE_NAME, "readonly");
      const req = tx.objectStore(STORE_NAME).getKey(key);
      req.onsuccess = () => {
        db.close();
        resolve(req.result !== undefined);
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
  key: string = MODEL_CACHE_KEY
): Promise<ArrayBuffer | null> {
  try {
    const db = await openModelDb();
    return await new Promise<ArrayBuffer | null>((resolve) => {
      const tx = db.transaction(STORE_NAME, "readonly");
      const req = tx.objectStore(STORE_NAME).get(key);
      req.onsuccess = () => {
        db.close();
        const val = req.result;
        if (val instanceof ArrayBuffer && val.byteLength > 10_000_000) {
          resolve(val);
        } else if (val instanceof Uint8Array && val.byteLength > 10_000_000) {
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
  key: string = MODEL_CACHE_KEY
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
    // Non-fatal: quota exceeded or private browsing — model still runs in RAM
  }
}

export async function clearCachedModelBuffer(
  key: string = MODEL_CACHE_KEY
): Promise<void> {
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
