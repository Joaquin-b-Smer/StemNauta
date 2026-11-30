/**
 * IndexedDB disk-backed temporary chunk, checkpoint & stem WAV store for
 * WebGPU (FP16) / WASM sequential processing at 22,050 Hz medium quality.
 *
 * Ensures we NEVER accumulate chunks or multiple stems in RAM simultaneously,
 * skips stems/chunks already saved on disk, and persists exact failure counters
 * and adaptive chunk sizes (WebGPU: 20s -> 10s -> 5s -> 2s; WASM: 8s -> 5s -> 2s).
 */

const WORK_DB_NAME = "stemnauta-sequential-work";
const WORK_DB_VERSION = 2;
const STORE_INPUT = "input_chunks";
const STORE_OUTPUT = "output_chunks";
const STORE_WAVS = "stem_wavs";
const STORE_CHECKPOINTS = "checkpoints";
const ACTIVE_CHECKPOINT_KEY = "active_job";

export type ComputeBackend = "webgpu" | "wasm";
export type ChunkDurationSec = 20 | 10 | 8 | 5 | 2;

export interface SequentialCheckpoint {
  filename: string;
  /** Processing sample rate (22,050 Hz medium quality) */
  processSampleRate: number;
  /** Final WAV export sample rate (44,100 Hz) */
  exportSampleRate: number;
  /** Total samples at processSampleRate (22,050 Hz) */
  totalSamples22k: number;
  /** Outer disk chunk length & overlap at processSampleRate */
  outerChunkSamples: number;
  overlapSamples: number;
  numChunks: number;
  refMean: number;
  refStd: number;
  /** Active compute engine: "webgpu" first, switches permanently to "wasm" if incompatible */
  backend: ComputeBackend;
  /** Detected GPU adapter name when WebGPU is available */
  adapterName: string | null;
  /** True once WebGPU failed or was unavailable -> prevents ever retrying WebGPU in a loop */
  webgpuFailed: boolean;
  /** True when running on CPU WASM fallback */
  fellBackToWasm: boolean;
  /** User-facing fallback notice */
  backendNotice: string | null;
  /** Real e.message from session/chunk error for transparent yellow banner display */
  errorDetail: string | null;
  stemIdx: number;
  chunkIdx: number;
  /** Adaptive sub-window size in seconds: 20 -> 10 -> 5 -> 2 (or 8 -> 5 -> 2) */
  chunkDurationSec: ChunkDurationSec;
  /** True on attempt 4 (MONO mode to halve chunk RAM) */
  chunkMono: boolean;
  /** Consecutive failures on the current chunk (0..5) */
  intentosChunkActual: number;
  /** Identifier `"${stemIdx}_${chunkIdx}"` of the last failed chunk */
  ultimoChunkFallido: string | null;
  /** Count of chunks filled with silence after 5 failures */
  silenceChunks: number;
  /** Highest progress percent reached so bar NEVER goes backward */
  maxPercent: number;
  updatedAt: number;
}

export interface StoredChunkRecord {
  start: number;
  validLen: number;
  left: Float32Array;
  right: Float32Array;
  filledWithSilence?: boolean;
  note?: string;
}

function openWorkDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === "undefined") {
      reject(new Error("IndexedDB no disponible."));
      return;
    }
    const req = indexedDB.open(WORK_DB_NAME, WORK_DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_INPUT)) {
        db.createObjectStore(STORE_INPUT);
      }
      if (!db.objectStoreNames.contains(STORE_OUTPUT)) {
        db.createObjectStore(STORE_OUTPUT);
      }
      if (!db.objectStoreNames.contains(STORE_WAVS)) {
        db.createObjectStore(STORE_WAVS);
      }
      if (!db.objectStoreNames.contains(STORE_CHECKPOINTS)) {
        db.createObjectStore(STORE_CHECKPOINTS);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () =>
      reject(req.error ?? new Error("Error abriendo almacenamiento local."));
  });
}

function idbPut(storeName: string, key: string, value: unknown): Promise<void> {
  return openWorkDb().then(
    (db) =>
      new Promise<void>((resolve, reject) => {
        const tx = db.transaction(storeName, "readwrite");
        tx.objectStore(storeName).put(value, key);
        tx.oncomplete = () => {
          db.close();
          resolve();
        };
        tx.onerror = () => {
          const err = tx.error;
          db.close();
          reject(err ?? new Error("Error guardando datos en disco."));
        };
      })
  );
}

function idbGet<T>(storeName: string, key: string): Promise<T | null> {
  return openWorkDb().then(
    (db) =>
      new Promise<T | null>((resolve, reject) => {
        const tx = db.transaction(storeName, "readonly");
        const req = tx.objectStore(storeName).get(key);
        req.onsuccess = () => {
          db.close();
          resolve((req.result as T) ?? null);
        };
        req.onerror = () => {
          const err = req.error;
          db.close();
          reject(err ?? new Error("Error leyendo datos desde disco."));
        };
      })
  );
}

function idbHasKey(storeName: string, key: string): Promise<boolean> {
  return openWorkDb().then(
    (db) =>
      new Promise<boolean>((resolve) => {
        const tx = db.transaction(storeName, "readonly");
        const req = tx.objectStore(storeName).getKey(key);
        req.onsuccess = () => {
          db.close();
          resolve(req.result !== undefined);
        };
        req.onerror = () => {
          db.close();
          resolve(false);
        };
      })
  );
}

function idbClearStore(storeName: string): Promise<void> {
  return openWorkDb().then(
    (db) =>
      new Promise<void>((resolve) => {
        const tx = db.transaction(storeName, "readwrite");
        tx.objectStore(storeName).clear();
        tx.oncomplete = () => {
          db.close();
          resolve();
        };
        tx.onerror = () => {
          db.close();
          resolve();
        };
      })
  );
}

export async function clearAllSequentialWork(): Promise<void> {
  try {
    await idbClearStore(STORE_INPUT);
    await idbClearStore(STORE_OUTPUT);
    await idbClearStore(STORE_WAVS);
    await idbClearStore(STORE_CHECKPOINTS);
  } catch {
    // ignore cleanup failures
  }
}

export async function clearInputChunksStore(): Promise<void> {
  try {
    await idbClearStore(STORE_INPUT);
  } catch {
    // ignore
  }
}

export async function clearOutputChunksStore(): Promise<void> {
  try {
    await idbClearStore(STORE_OUTPUT);
  } catch {
    // ignore
  }
}

export async function saveCheckpointToDisk(
  checkpoint: SequentialCheckpoint
): Promise<void> {
  await idbPut(STORE_CHECKPOINTS, ACTIVE_CHECKPOINT_KEY, checkpoint);
}

export async function loadCheckpointFromDisk(): Promise<SequentialCheckpoint | null> {
  try {
    return await idbGet<SequentialCheckpoint>(
      STORE_CHECKPOINTS,
      ACTIVE_CHECKPOINT_KEY
    );
  } catch {
    return null;
  }
}

export async function clearCheckpointFromDisk(): Promise<void> {
  try {
    await idbClearStore(STORE_CHECKPOINTS);
  } catch {
    // ignore
  }
}

export async function saveInputChunkToDisk(
  chunkIndex: number,
  record: StoredChunkRecord
): Promise<void> {
  await idbPut(STORE_INPUT, `in_${chunkIndex}`, record);
}

export async function loadInputChunkFromDisk(
  chunkIndex: number
): Promise<StoredChunkRecord | null> {
  return idbGet<StoredChunkRecord>(STORE_INPUT, `in_${chunkIndex}`);
}

export async function saveStemChunkToDisk(
  stemId: string,
  chunkIndex: number,
  record: StoredChunkRecord
): Promise<void> {
  await idbPut(STORE_OUTPUT, `${stemId}_${chunkIndex}`, record);
}

export async function hasStemChunkOnDisk(
  stemId: string,
  chunkIndex: number
): Promise<boolean> {
  try {
    return await idbHasKey(STORE_OUTPUT, `${stemId}_${chunkIndex}`);
  } catch {
    return false;
  }
}

export async function loadStemChunkFromDisk(
  stemId: string,
  chunkIndex: number
): Promise<StoredChunkRecord | null> {
  return idbGet<StoredChunkRecord>(STORE_OUTPUT, `${stemId}_${chunkIndex}`);
}

export async function saveStemWavBlobToDisk(
  stemId: string,
  wavBlob: Blob
): Promise<void> {
  await idbPut(STORE_WAVS, `wav_${stemId}`, wavBlob);
}

export async function hasStemWavBlobOnDisk(stemId: string): Promise<boolean> {
  try {
    return await idbHasKey(STORE_WAVS, `wav_${stemId}`);
  } catch {
    return false;
  }
}

export async function loadStemWavBlobFromDisk(
  stemId: string
): Promise<Blob | null> {
  return idbGet<Blob>(STORE_WAVS, `wav_${stemId}`);
}
