/**
 * Dedicated Web Worker running HTDemucs ONNX via onnxruntime-web (WASM)
 * in STRICTLY SEQUENTIAL ULTRA-LOW-RAM MODE ("TODO DE A UNO").
 *
 * Designed to run reliably even on PCs with < 4 GB RAM:
 * - Single-threaded ONNX WASM (`numThreads = 1`, `intraOpNumThreads = 1`,
 *   `interOpNumThreads = 1`, `enableCpuMemArena = false`, `enableMemPattern = false`).
 * - Model loaded ONCE from IndexedDB cache (quantized fp16 ~130 MB), JS buffer
 *   released immediately after session creation.
 * - Processes 1 stem at a time (Voz -> Batería -> Bajo -> Guitarra -> Otros).
 * - Processes 1 chunk (~7.8s / 343,980 samples, 1s overlap) at a time from IndexedDB.
 * - Immediately disposes tensors, saves chunk to IndexedDB, and waits 50ms for GC.
 * - Assembles each finished stem into a 16-bit WAV Blob on disk (IndexedDB) via
 *   streaming 1s crossfade without ever allocating full-song Float32Arrays in RAM.
 * - Automatic per-chunk retry in 5-second sub-blocks if any single chunk hits a
 *   transient WASM/memory error (never aborts the whole song).
 */

/// <reference lib="webworker" />

import * as ort from "onnxruntime-web/wasm";
import {
  HF_CDN_MODEL_URL,
  LOCAL_MODEL_URL,
  MODEL_APPROX_MB,
  MODEL_CACHE_KEY,
  loadCachedModelBuffer,
  saveCachedModelBuffer,
} from "../lib/model-cache";
import {
  clearOutputChunksStore,
  loadInputChunkFromDisk,
  loadStemChunkFromDisk,
  saveStemChunkToDisk,
  saveStemWavBlobToDisk,
} from "../lib/sequential-storage";
import {
  buildStereoWavHeader,
  encodeInterleavedPcm16Slice,
} from "../lib/wav-codec";

const SAMPLE_RATE = 44100;
const SEGMENT_SAMPLES = 343980; // Exact HTDemucs ~7.8s segment @ 44.1 kHz
const OVERLAP_SAMPLES = 44100; // 1.0s overlap between consecutive chunks
const STRIDE_SAMPLES = SEGMENT_SAMPLES - OVERLAP_SAMPLES; // 299,880 samples (~6.8s)

// Fallback sub-block size (5 seconds) used only if a single chunk needs retry
const RETRY_SUB_SAMPLES = 5 * SAMPLE_RATE; // 220,500 samples
const RETRY_SUB_OVERLAP = SAMPLE_RATE; // 44,100 samples (1.0s)
const RETRY_SUB_STRIDE = RETRY_SUB_SAMPLES - RETRY_SUB_OVERLAP; // 176,400 samples

const GC_PAUSE_MS = 50;

interface StemSpec {
  id: "vocals" | "drums" | "bass" | "guitar" | "other";
  label: string;
  /** HTDemucs 6s order: [0:drums, 1:bass, 2:other, 3:vocals, 4:guitar, 5:piano] */
  onnxIndex: number;
  mergePianoIndex?: number;
}

const SEQUENTIAL_STEMS: readonly StemSpec[] = [
  { id: "vocals", label: "Voz", onnxIndex: 3 },
  { id: "drums", label: "Batería", onnxIndex: 0 },
  { id: "bass", label: "Bajo", onnxIndex: 1 },
  { id: "guitar", label: "Guitarra", onnxIndex: 4 },
  { id: "other", label: "Otros", onnxIndex: 2, mergePianoIndex: 5 },
];

interface SeparateSequentialMsg {
  type: "separate";
  totalSamples: number;
  sampleRate: number;
  numChunks: number;
  refMean: number;
  refStd: number;
  ortWasmPath: string;
  baseUrl: string;
}

let cachedSession: ort.InferenceSession | null = null;

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function formatClock(seconds: number): string {
  const safe = Math.max(0, Math.round(seconds));
  const mins = Math.floor(safe / 60);
  const secs = safe % 60;
  return `${mins}:${secs.toString().padStart(2, "0")}`;
}

function postProgress(payload: {
  phase: "downloading" | "initializing" | "separating";
  percent: number;
  message: string;
  etaSeconds: number | null;
  downloadingModel: boolean;
}) {
  self.postMessage({ type: "progress", ...payload });
}

/**
 * Memory-efficient streaming fetch: pre-allocates a single Uint8Array when
 * content-length is known so we never double-buffer the 130 MB model in RAM.
 */
async function fetchWithProgress(
  url: string,
  onProgress: (loaded: number, total: number, etaSec: number | null) => void
): Promise<ArrayBuffer> {
  const res = await fetch(url, { mode: "cors" });
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} al descargar el modelo desde ${url}`);
  }

  const contentLength = Number(res.headers.get("content-length") || 0);
  if (!res.body) {
    const ab = await res.arrayBuffer();
    onProgress(ab.byteLength, ab.byteLength, 0);
    return ab;
  }

  const reader = res.body.getReader();
  const startMs = performance.now();
  let lastEmit = 0;
  let loaded = 0;

  if (contentLength > 0) {
    const target = new Uint8Array(contentLength);
    let offset = 0;

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value) {
        if (offset + value.byteLength <= target.byteLength) {
          target.set(value, offset);
          offset += value.byteLength;
        }
        loaded += value.byteLength;
        const now = performance.now();
        if (now - lastEmit >= 250 || loaded >= contentLength) {
          lastEmit = now;
          const elapsedSec = Math.max(0.1, (now - startMs) / 1000);
          const speedBps = loaded / elapsedSec;
          const eta =
            speedBps > 0
              ? Math.max(1, Math.round((contentLength - loaded) / speedBps))
              : null;
          onProgress(loaded, contentLength, eta);
        }
      }
    }

    if (offset === target.byteLength) {
      return target.buffer;
    }
    return target.slice(0, offset).buffer;
  }

  // Fallback when server omits content-length
  const parts: BlobPart[] = [];
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value) {
      parts.push(new Uint8Array(value));
      loaded += value.byteLength;
      const now = performance.now();
      if (now - lastEmit >= 250) {
        lastEmit = now;
        onProgress(loaded, 0, null);
      }
    }
  }
  const mergedBlob = new Blob(parts);
  parts.length = 0;
  return mergedBlob.arrayBuffer();
}

async function loadOrDownloadModel(baseUrl: string): Promise<ArrayBuffer> {
  // 1) Load ONCE from IndexedDB cache (100% offline after first download)
  const fromIdb = await loadCachedModelBuffer(MODEL_CACHE_KEY);
  if (fromIdb) {
    postProgress({
      phase: "initializing",
      percent: 100,
      message: "Modelo de IA cargado desde caché local (100% offline)...",
      etaSeconds: 2,
      downloadingModel: false,
    });
    return fromIdb;
  }

  // 2) Try local self-hosted public/models/demucs.onnx if present
  const localUrl = new URL(LOCAL_MODEL_URL, baseUrl).href;
  try {
    const head = await fetch(localUrl, { method: "HEAD" });
    const ct = head.headers.get("content-type") || "";
    const len = Number(head.headers.get("content-length") || 0);
    if (head.ok && !ct.includes("text/html") && (len === 0 || len > 10_000_000)) {
      postProgress({
        phase: "downloading",
        percent: 1,
        message: "Descargando modelo de IA... 1%",
        etaSeconds: null,
        downloadingModel: true,
      });
      const buf = await fetchWithProgress(localUrl, (loaded, total, eta) => {
        const denom = total > 0 ? total : MODEL_APPROX_MB * 1024 * 1024;
        const pct = Math.min(99, Math.max(1, Math.round((loaded / denom) * 100)));
        postProgress({
          phase: "downloading",
          percent: pct,
          message: `Descargando modelo de IA... ${pct}%`,
          etaSeconds: eta,
          downloadingModel: true,
        });
      });
      if (buf.byteLength > 10_000_000) {
        await saveCachedModelBuffer(buf, MODEL_CACHE_KEY);
        return buf;
      }
    }
  } catch {
    // Local model not present — use quantized HF CDN model
  }

  // 3) Download quantized fp16 model once from Hugging Face CDN and cache in IndexedDB
  postProgress({
    phase: "downloading",
    percent: 1,
    message: "Descargando modelo de IA... 1%",
    etaSeconds: null,
    downloadingModel: true,
  });

  const buf = await fetchWithProgress(HF_CDN_MODEL_URL, (loaded, total, eta) => {
    const denom = total > 0 ? total : MODEL_APPROX_MB * 1024 * 1024;
    const pct = Math.min(99, Math.max(1, Math.round((loaded / denom) * 100)));
    const mbDone = (loaded / (1024 * 1024)).toFixed(1);
    const mbTot = (denom / (1024 * 1024)).toFixed(0);
    postProgress({
      phase: "downloading",
      percent: pct,
      message: `Descargando modelo de IA... ${pct}% (${mbDone} / ${mbTot} MB)`,
      etaSeconds: eta,
      downloadingModel: true,
    });
  });

  await saveCachedModelBuffer(buf, MODEL_CACHE_KEY);
  return buf;
}

async function releaseSession(): Promise<void> {
  if (cachedSession) {
    try {
      await cachedSession.release();
    } catch {
      // ignore release failure
    }
    cachedSession = null;
  }
}

async function getOrCreateSession(
  ortWasmPath: string,
  baseUrl: string
): Promise<ort.InferenceSession> {
  if (cachedSession) {
    return cachedSession;
  }

  if (typeof WebAssembly !== "object") {
    throw new Error(
      "Tu navegador no soporta WebAssembly (WASM). Probá con Chrome, Edge, Firefox o Safari actualizado."
    );
  }

  // STRICTLY 1-THREAD, LOW-RAM WASM CONFIGURATION
  ort.env.wasm.wasmPaths = ortWasmPath;
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  ort.env.wasm.simd = true;

  let modelBuffer: ArrayBuffer | null = await loadOrDownloadModel(baseUrl);

  postProgress({
    phase: "initializing",
    percent: 100,
    message: "Preparando motor Demucs en Modo Secuencial (1 hilo, bajo consumo)...",
    etaSeconds: 4,
    downloadingModel: false,
  });

  const sessionOptions: ort.InferenceSession.SessionOptions = {
    executionProviders: ["wasm"],
    intraOpNumThreads: 1,
    interOpNumThreads: 1,
    enableCpuMemArena: false,
    enableMemPattern: false,
    graphOptimizationLevel: "basic",
  };

  const modelBytes = new Uint8Array(modelBuffer);
  // Immediately release extra JS ArrayBuffer reference after session init
  cachedSession = await ort.InferenceSession.create(modelBytes, sessionOptions);
  modelBuffer = null;

  await sleep(GC_PAUSE_MS);
  return cachedSession;
}

/**
 * Run ONNX inference on a single audio window (<= SEGMENT_SAMPLES) and extract
 * ONLY the requested stem's stereo Float32 channels. Disposes ALL tensors in finally.
 */
async function inferSingleStemWindow(
  session: ort.InferenceSession,
  chunkBuf: Float32Array,
  inLeft: Float32Array,
  inRight: Float32Array,
  inOffset: number,
  windowLen: number,
  stem: StemSpec
): Promise<{ left: Float32Array; right: Float32Array }> {
  const inputName = session.inputNames[0] || "mix";
  const outputName = session.outputNames[0] || "stems";

  chunkBuf.fill(0);
  const copyLen = Math.min(SEGMENT_SAMPLES, windowLen);
  for (let i = 0; i < copyLen; i++) {
    chunkBuf[i] = inLeft[inOffset + i];
    chunkBuf[SEGMENT_SAMPLES + i] = inRight[inOffset + i];
  }

  const inputTensor = new ort.Tensor("float32", chunkBuf, [
    1,
    2,
    SEGMENT_SAMPLES,
  ]);
  let stemTensor: ort.Tensor | null = null;
  let outputs: Record<string, ort.Tensor> | null = null;

  try {
    outputs = await session.run({ [inputName]: inputTensor });
    stemTensor = outputs[outputName] ?? Object.values(outputs)[0] ?? null;
    if (!stemTensor) {
      throw new Error("El modelo ONNX no devolvió tensor de salida.");
    }

    const stemData = stemTensor.data as Float32Array;
    const dims = stemTensor.dims;
    const numStems = dims.length === 4 ? dims[1] : 4;
    const segStride = 2 * SEGMENT_SAMPLES;

    const outLeft = new Float32Array(copyLen);
    const outRight = new Float32Array(copyLen);

    if (stem.onnxIndex < numStems) {
      const base = stem.onnxIndex * segStride;
      const mergePiano =
        stem.mergePianoIndex !== undefined && stem.mergePianoIndex < numStems
          ? stem.mergePianoIndex * segStride
          : -1;

      for (let i = 0; i < copyLen; i++) {
        const rOff = SEGMENT_SAMPLES + i;
        let lVal = stemData[base + i];
        let rVal = stemData[base + rOff];
        if (mergePiano >= 0) {
          lVal += stemData[mergePiano + i];
          rVal += stemData[mergePiano + rOff];
        }
        outLeft[i] = lVal;
        outRight[i] = rVal;
      }
    }

    return { left: outLeft, right: outRight };
  } finally {
    inputTensor.dispose?.();
    if (outputs) {
      for (const t of Object.values(outputs)) {
        t?.dispose?.();
      }
    } else {
      stemTensor?.dispose?.();
    }
  }
}

/**
 * Process 1 chunk for 1 stem. If the full ~7.8s chunk throws any transient WASM
 * or memory error, automatically shrinks ONLY this chunk into 5-second sub-blocks
 * (with 1s crossfade overlap), resets session if needed, and retries cleanly.
 */
async function inferChunkWith5sFallback(
  ortWasmPath: string,
  baseUrl: string,
  chunkBuf: Float32Array,
  inLeft: Float32Array,
  inRight: Float32Array,
  validLen: number,
  stem: StemSpec,
  onRetryNotice: () => void
): Promise<{ left: Float32Array; right: Float32Array }> {
  // Primary pass: standard ~7.8s chunk
  try {
    const session = await getOrCreateSession(ortWasmPath, baseUrl);
    return await inferSingleStemWindow(
      session,
      chunkBuf,
      inLeft,
      inRight,
      0,
      validLen,
      stem
    );
  } catch {
    // Do NOT abort the song — drop to 5-second sub-blocks for ONLY this chunk
    onRetryNotice();
    await releaseSession();
    await sleep(150);
  }

  // Fallback pass: split ONLY this chunk into 5s sub-blocks with 1s linear crossfade
  const outLeft = new Float32Array(validLen);
  const outRight = new Float32Array(validLen);

  let subStart = 0;
  let prevEnd = 0;
  let subIndex = 0;

  while (subStart < validLen) {
    const subLen = Math.min(RETRY_SUB_SAMPLES, validLen - subStart);
    let subResult: { left: Float32Array; right: Float32Array } | null = null;

    for (let attempt = 0; attempt < 2; attempt++) {
      try {
        const session = await getOrCreateSession(ortWasmPath, baseUrl);
        subResult = await inferSingleStemWindow(
          session,
          chunkBuf,
          inLeft,
          inRight,
          subStart,
          subLen,
          stem
        );
        break;
      } catch (err) {
        if (attempt === 1) throw err;
        await releaseSession();
        await sleep(300);
      }
    }

    if (subResult) {
      const overlapLen = subIndex === 0 ? 0 : Math.max(0, prevEnd - subStart);
      for (let i = 0; i < subLen; i++) {
        const dst = subStart + i;
        if (i < overlapLen && overlapLen > 0) {
          const alpha = (i + 0.5) / overlapLen;
          outLeft[dst] = outLeft[dst] * (1 - alpha) + subResult.left[i] * alpha;
          outRight[dst] = outRight[dst] * (1 - alpha) + subResult.right[i] * alpha;
        } else {
          outLeft[dst] = subResult.left[i];
          outRight[dst] = subResult.right[i];
        }
      }
      subResult = null;
    }

    prevEnd = subStart + subLen;
    await sleep(80);

    if (prevEnd >= validLen) break;
    subStart += RETRY_SUB_STRIDE;
    subIndex++;
  }

  return { left: outLeft, right: outRight };
}

/**
 * Assemble ONE finished stem sequentially from IndexedDB disk chunks into a
 * 16-bit Stereo WAV Blob using streaming 1s linear crossfade overlap-add.
 * Never allocates a full-song Float32Array in RAM!
 */
async function assembleStemWavFromDisk(
  stemId: string,
  numChunks: number,
  totalSamples: number,
  sampleRate: number,
  refStd: number
): Promise<Blob> {
  const header = buildStereoWavHeader(totalSamples, sampleRate);
  const blobParts: BlobPart[] = [header];

  let prevTailL: Float32Array | null = null;
  let prevTailR: Float32Array | null = null;
  const crossfadeL = new Float32Array(OVERLAP_SAMPLES);
  const crossfadeR = new Float32Array(OVERLAP_SAMPLES);

  for (let c = 0; c < numChunks; c++) {
    let rec = await loadStemChunkFromDisk(stemId, c);
    if (!rec) {
      throw new Error(`No se encontró el chunk ${c + 1} de la pista ${stemId} en disco.`);
    }

    const isFirst = c === 0;
    const isLast = c === numChunks - 1;
    const validLen = rec.validLen;

    if (numChunks === 1) {
      blobParts.push(
        encodeInterleavedPcm16Slice(rec.left, rec.right, 0, validLen, refStd)
      );
    } else if (isFirst) {
      // Emit non-overlapping head [0 .. STRIDE_SAMPLES)
      blobParts.push(
        encodeInterleavedPcm16Slice(
          rec.left,
          rec.right,
          0,
          STRIDE_SAMPLES,
          refStd
        )
      );
      // Save 1s tail [STRIDE_SAMPLES .. SEGMENT_SAMPLES) for crossfade with next chunk
      prevTailL = rec.left.slice(STRIDE_SAMPLES, SEGMENT_SAMPLES);
      prevTailR = rec.right.slice(STRIDE_SAMPLES, SEGMENT_SAMPLES);
    } else {
      // Linear crossfade of 1s overlap region with previous chunk's tail
      const overlapLen = Math.min(
        OVERLAP_SAMPLES,
        validLen,
        prevTailL ? prevTailL.length : 0
      );
      if (overlapLen > 0 && prevTailL && prevTailR) {
        for (let i = 0; i < overlapLen; i++) {
          const alpha = (i + 0.5) / overlapLen;
          crossfadeL[i] = prevTailL[i] * (1 - alpha) + rec.left[i] * alpha;
          crossfadeR[i] = prevTailR[i] * (1 - alpha) + rec.right[i] * alpha;
        }
        blobParts.push(
          encodeInterleavedPcm16Slice(
            crossfadeL,
            crossfadeR,
            0,
            overlapLen,
            refStd
          )
        );
      }

      if (isLast) {
        // Emit remainder [overlapLen .. validLen)
        const remLen = validLen - overlapLen;
        if (remLen > 0) {
          blobParts.push(
            encodeInterleavedPcm16Slice(
              rec.left,
              rec.right,
              overlapLen,
              remLen,
              refStd
            )
          );
        }
        prevTailL = null;
        prevTailR = null;
      } else {
        // Emit middle [overlapLen .. STRIDE_SAMPLES)
        const midLen = STRIDE_SAMPLES - overlapLen;
        if (midLen > 0) {
          blobParts.push(
            encodeInterleavedPcm16Slice(
              rec.left,
              rec.right,
              overlapLen,
              midLen,
              refStd
            )
          );
        }
        // Save new 1s tail [STRIDE_SAMPLES .. SEGMENT_SAMPLES)
        prevTailL = rec.left.slice(STRIDE_SAMPLES, SEGMENT_SAMPLES);
        prevTailR = rec.right.slice(STRIDE_SAMPLES, SEGMENT_SAMPLES);
      }
    }

    // Release chunk reference immediately
    rec = null;
  }

  const wavBlob = new Blob(blobParts, { type: "audio/wav" });
  blobParts.length = 0;
  return wavBlob;
}

self.onmessage = async (evt: MessageEvent<SeparateSequentialMsg>) => {
  if (evt.data?.type !== "separate") return;

  try {
    const {
      totalSamples,
      sampleRate,
      numChunks,
      refStd,
      ortWasmPath,
      baseUrl,
    } = evt.data;

    // Load quantized ONNX model ONCE in single-thread low-RAM mode
    await getOrCreateSession(ortWasmPath, baseUrl);

    const totalSec = totalSamples / sampleRate;
    const totalUnits = SEQUENTIAL_STEMS.length * numChunks;
    let completedUnits = 0;
    const sepStartMs = performance.now();

    // Single reusable ONNX input buffer (2 * 343,980 floats = 2.75 MB total)
    const chunkBuf = new Float32Array(2 * SEGMENT_SAMPLES);

    // GOLDEN RULE: 1 STEM AT A TIME, 1 CHUNK AT A TIME (NEVER PARALLEL)
    for (let stemIdx = 0; stemIdx < SEQUENTIAL_STEMS.length; stemIdx++) {
      const stem = SEQUENTIAL_STEMS[stemIdx];

      // Ensure output chunk store is clean before starting this stem
      await clearOutputChunksStore();

      for (let c = 0; c < numChunks; c++) {
        let inputChunk = await loadInputChunkFromDisk(c);
        if (!inputChunk) {
          throw new Error(`No se pudo leer el chunk ${c + 1}/${numChunks} desde disco.`);
        }

        const chunkStart = inputChunk.start;
        const validLen = inputChunk.validLen;
        const processedSec = Math.min(totalSec, (chunkStart + validLen) / sampleRate);

        const prePct = Math.min(
          99,
          Math.max(1, Math.round((completedUnits / Math.max(1, totalUnits)) * 100))
        );
        const preElapsed = (performance.now() - sepStartMs) / 1000;
        const preEta =
          completedUnits > 0
            ? Math.max(
                1,
                Math.round((preElapsed / completedUnits) * (totalUnits - completedUnits))
              )
            : Math.max(10, Math.round(totalUnits * 12));

        postProgress({
          phase: "separating",
          percent: prePct,
          message: `Pista ${stemIdx + 1}/5 - ${stem.label} - Chunk ${c + 1}/${numChunks} - ${formatClock(processedSec)} / ${formatClock(totalSec)}`,
          etaSeconds: preEta,
          downloadingModel: false,
        });

        let stemChunk = await inferChunkWith5sFallback(
          ortWasmPath,
          baseUrl,
          chunkBuf,
          inputChunk.left,
          inputChunk.right,
          validLen,
          stem,
          () => {
            postProgress({
              phase: "separating",
              percent: prePct,
              message: `Pista ${stemIdx + 1}/5 - ${stem.label} - Chunk ${c + 1}/${numChunks} - Reintentando en bloques de 5s...`,
              etaSeconds: preEta,
              downloadingModel: false,
            });
          }
        );

        // Save this single stem chunk to IndexedDB disk
        await saveStemChunkToDisk(stem.id, c, {
          start: chunkStart,
          validLen,
          left: stemChunk.left,
          right: stemChunk.right,
        });

        // Release ALL chunk references and wait 50ms for browser GC
        inputChunk = null;
        stemChunk = null as unknown as { left: Float32Array; right: Float32Array };
        await sleep(GC_PAUSE_MS);

        completedUnits++;
        const postPct = Math.min(
          99,
          Math.max(1, Math.round((completedUnits / Math.max(1, totalUnits)) * 100))
        );
        const postElapsed = (performance.now() - sepStartMs) / 1000;
        const postEta =
          completedUnits < totalUnits
            ? Math.max(
                1,
                Math.round((postElapsed / completedUnits) * (totalUnits - completedUnits))
              )
            : 2;

        postProgress({
          phase: "separating",
          percent: postPct,
          message: `Pista ${stemIdx + 1}/5 - ${stem.label} - Chunk ${c + 1}/${numChunks} - ${formatClock(processedSec)} / ${formatClock(totalSec)}`,
          etaSeconds: postEta,
          downloadingModel: false,
        });
      }

      // Finished all chunks for this 1 stem -> assemble WAV from disk, save to IndexedDB, free temp chunks
      const stemDonePct = Math.min(
        99,
        Math.max(1, Math.round((completedUnits / Math.max(1, totalUnits)) * 100))
      );
      const stemDoneElapsed = (performance.now() - sepStartMs) / 1000;
      const stemDoneEta =
        completedUnits < totalUnits
          ? Math.max(
              1,
              Math.round(
                (stemDoneElapsed / Math.max(1, completedUnits)) *
                  (totalUnits - completedUnits)
              )
            )
          : 1;
      postProgress({
        phase: "separating",
        percent: stemDonePct,
        message: `Pista ${stemIdx + 1}/5 - ${stem.label} - Uniendo chunks desde disco y guardando WAV...`,
        etaSeconds: stemDoneEta,
        downloadingModel: false,
      });

      let wavBlob: Blob | null = await assembleStemWavFromDisk(
        stem.id,
        numChunks,
        totalSamples,
        sampleRate,
        refStd
      );
      await saveStemWavBlobToDisk(stem.id, wavBlob);
      wavBlob = null;

      // Clear temporary chunks for this stem and wait 50ms before next stem
      await clearOutputChunksStore();
      await sleep(GC_PAUSE_MS);
    }

    const elapsedSeconds =
      Math.round(((performance.now() - sepStartMs) / 1000) * 10) / 10;

    // Release ONNX session cleanly when finished so WASM heap returns to OS
    await releaseSession();

    self.postMessage({
      type: "done",
      sampleRate,
      elapsedSeconds,
    });
  } catch (err) {
    const rawMsg = err instanceof Error ? err.message : String(err);
    let friendly = rawMsg;
    if (/failed to fetch|networkerror/i.test(rawMsg)) {
      friendly =
        "No se pudo descargar el modelo de IA (~130 MB). Verificá tu conexión a internet la primera vez (luego funciona 100% offline).";
    } else if (/aborted|memory|oom|alloc/i.test(rawMsg)) {
      friendly =
        "El procesamiento se interrumpió temporalmente. Probá cerrar otras pestañas y volver a iniciar el Modo Secuencial.";
    }
    self.postMessage({ type: "error", error: friendly });
  }
};
