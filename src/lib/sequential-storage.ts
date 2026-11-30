/**
 * IndexedDB disk-backed temporary chunk & stem WAV store for ultra-low-RAM
 * sequential processing. Ensures we NEVER accumulate chunks or multiple stems
 * in JavaScript RAM at the same time.
 */

const WORK_DB_NAME = "stemnauta-sequential-work";
const WORK_DB_VERSION = 1;
const STORE_INPUT = "input_chunks";
const STORE_OUTPUT = "output_chunks";
const STORE_WAVS = "stem_wavs";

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
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error("Error abriendo almacenamiento local."));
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
          reject(err ?? new Error("Error guardando chunk en disco."));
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
          reject(err ?? new Error("Error leyendo chunk desde disco."));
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

export interface StoredChunkRecord {
  start: number;
  validLen: number;
  left: Float32Array;
  right: Float32Array;
}

export async function clearAllSequentialWork(): Promise<void> {
  try {
    await idbClearStore(STORE_INPUT);
    await idbClearStore(STORE_OUTPUT);
    await idbClearStore(STORE_WAVS);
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

export async function loadStemWavBlobFromDisk(
  stemId: string
): Promise<Blob | null> {
  return idbGet<Blob>(STORE_WAVS, `wav_${stemId}`);
}
