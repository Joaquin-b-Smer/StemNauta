/**
 * Dedicated Web Worker running HTDemucs ONNX via onnxruntime-web (WASM)
 * in STRICTLY SEQUENTIAL ULTRA-LOW-RAM MODE with ANTI-LOOP 5-STEP RETRY LADDER.
 *
 * Key guarantees:
 * - Uses bundled ORT glue + `{ wasm: ".../ort-wasm-simd-threaded.wasm" }` and
 *   `graphOptimizationLevel: "disabled"` + `enableCpuMemArena: false` + 1 thread
 *   to prevent startup OOM / module import failures at 19%.
 * - Strictly 1 stem at a time, 1 chunk at a time, skipping any stem/chunk
 *   already saved in IndexedDB.
 * - Per-chunk failure ladder (`intentosChunkActual`, `ultimoChunkFallido`):
 *     Attempt 1 fail -> wait 3s, real memory cleanup, retry same chunk (8s)
 *     Attempt 2 fail -> halve chunk to 4s, save in IndexedDB, retry
 *     Attempt 3 fail -> lower chunk to 2s, clear & reload clean model, retry
 *     Attempt 4 fail -> lower chunk to 1s in MONO mode (half RAM), retry
 *     Attempt 5 fail -> fill this chunk with silence ("chunk con error, rellenado
 *                       con silencio"), advance checkpoint & move to NEXT chunk!
 * - Real memory cleanup between every retry (`1000ms -> dispose tensors ->
 *   session.release() -> globalThis.gc?.() -> null refs -> 500ms`).
 * - Detailed console.error debug log on every single failure.
 */

/// <reference lib="webworker" />

import * as ort from "onnxruntime-web/wasm";
import {
  HF_CDN_MODEL_URL,
  LOCAL_MODEL_URL,
  MODEL_APPROX_MB,
  MODEL_CACHE_KEY,
  clearCachedModelBuffer,
  loadCachedModelBuffer,
  saveCachedModelBuffer,
} from "../lib/model-cache";
import {
  type ChunkDurationSec,
  clearOutputChunksStore,
  hasStemChunkOnDisk,
  hasStemWavBlobOnDisk,
  loadInputChunkFromDisk,
  loadStemChunkFromDisk,
  saveCheckpointToDisk,
  saveStemChunkToDisk,
  saveStemWavBlobToDisk,
} from "../lib/sequential-storage";
import {
  buildStereoWavHeader,
  encodeInterleavedPcm16Slice,
} from "../lib/wav-codec";

const SAMPLE_RATE = 44100;
const SEGMENT_SAMPLES = 343980; // Exact HTDemucs ~7.8s segment @ 44.1 kHz
const OVERLAP_SAMPLES = 44100; // 1.0s overlap
const STRIDE_SAMPLES = SEGMENT_SAMPLES - OVERLAP_SAMPLES; // 299,880 samples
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

interface SeparateResumeMsg {
  type: "separate";
  filename: string;
  totalSamples: number;
  sampleRate: number;
  numChunks: number;
  refMean: number;
  refStd: number;
  startStemIdx: number;
  startChunkIdx: number;
  chunkDurationSec: ChunkDurationSec;
  chunkMono: boolean;
  intentosChunkActual: number;
  ultimoChunkFallido: string | null;
  silenceChunks: number;
  initialMaxPercent: number;
  ortWasmPath: string;
  baseUrl: string;
}

let cachedSession: ort.InferenceSession | null = null;
const activeTensors: ort.Tensor[] = [];

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function formatClock(seconds: number): string {
  const safe = Math.max(0, Math.round(seconds));
  const mins = Math.floor(safe / 60);
  const secs = safe % 60;
  return `${mins}:${secs.toString().padStart(2, "0")}`;
}

function buildWorkingStatusMessage(
  stemIdx: number,
  stemLabel: string,
  processedSec: number,
  totalSec: number
): string {
  return `Separando... Pista ${stemIdx + 1}/5 - ${stemLabel} - ${formatClock(processedSec)} / ${formatClock(totalSec)} - Modo Secuencial: de a una pista a la vez para que funcione en cualquier PC. Si se pausa, continúa solo. No cierres esta pestaña.`;
}

function buildChunkDetail(
  globalChunk: number,
  totalChunks: number,
  attemptNum: number,
  durationSec: ChunkDurationSec,
  mono: boolean
): string {
  const modeSuffix = mono ? " (MONO)" : "";
  return `Chunk ${globalChunk}/${totalChunks} - Intento ${Math.min(5, Math.max(1, attemptNum))}/5 - Tamaño actual: ${durationSec} seg${modeSuffix} - Si falla 5 veces, se salta ese pedacito y sigue`;
}

function postProgress(payload: {
  phase: "downloading" | "initializing" | "separating";
  percent: number;
  message: string;
  chunkDetail?: string;
  etaSeconds: number | null;
  downloadingModel: boolean;
  paused?: boolean;
}) {
  self.postMessage({ type: "progress", ...payload });
}

async function releaseSessionSafe(): Promise<void> {
  if (cachedSession) {
    try {
      await cachedSession.release();
    } catch {
      // ignore
    }
    cachedSession = null;
  }
}

/**
 * Mandatory real memory cleanup between retries:
 * 1) wait 1000ms
 * 2) dispose all active tensors + release ONNX session + optional globalThis.gc()
 * 3) wait 500ms before returning
 */
async function forceRealMemoryCleanup(): Promise<void> {
  await sleep(1000);
  activeTensors.forEach((t) => {
    try {
      t.dispose?.();
    } catch {
      // ignore
    }
  });
  activeTensors.length = 0;
  await releaseSessionSafe();
  try {
    (globalThis as unknown as { gc?: () => void }).gc?.();
  } catch {
    // ignore if --expose-gc is not enabled
  }
  await sleep(500);
}

/**
 * Single-allocation streaming fetch: avoids double-buffering the 130 MB model.
 */
async function fetchWithProgress(
  url: string,
  onProgress: (loaded: number, total: number, etaSec: number | null) => void
): Promise<ArrayBuffer> {
  const res = await fetch(url, { mode: "cors" });
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} al descargar el modelo`);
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

async function loadOrDownloadModel(
  baseUrl: string,
  floorPercent: number,
  chunkDetail: string
): Promise<ArrayBuffer> {
  // 1) Load ONCE from IndexedDB cache
  const fromIdb = await loadCachedModelBuffer(MODEL_CACHE_KEY);
  if (fromIdb) {
    postProgress({
      phase: "initializing",
      percent: Math.max(floorPercent, 10),
      message: "Cargando modelo de IA desde caché local (100% offline)...",
      chunkDetail,
      etaSeconds: 2,
      downloadingModel: false,
    });
    return fromIdb;
  }

  // 2) Try optional local public/models/demucs.onnx
  const localUrl = new URL(LOCAL_MODEL_URL, baseUrl).href;
  try {
    const head = await fetch(localUrl, { method: "HEAD" });
    const ct = head.headers.get("content-type") || "";
    const len = Number(head.headers.get("content-length") || 0);
    if (head.ok && !ct.includes("text/html") && (len === 0 || len > 10_000_000)) {
      const buf = await fetchWithProgress(localUrl, (loaded, total, eta) => {
        const denom = total > 0 ? total : MODEL_APPROX_MB * 1024 * 1024;
        const frac = Math.min(1, loaded / denom);
        const dlPct = Math.min(99, Math.max(1, Math.round(frac * 100)));
        const overallPct = Math.max(floorPercent, Math.round(3 + frac * 15));
        postProgress({
          phase: "downloading",
          percent: overallPct,
          message: `Descargando modelo de IA... ${dlPct}%`,
          chunkDetail,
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
    // Local file absent — use quantized Hugging Face CDN model
  }

  // 3) Download quantized fp16 model once from Hugging Face CDN and cache in IndexedDB
  postProgress({
    phase: "downloading",
    percent: Math.max(floorPercent, 3),
    message: "Descargando modelo de IA... 1%",
    chunkDetail,
    etaSeconds: null,
    downloadingModel: true,
  });

  const buf = await fetchWithProgress(HF_CDN_MODEL_URL, (loaded, total, eta) => {
    const denom = total > 0 ? total : MODEL_APPROX_MB * 1024 * 1024;
    const frac = Math.min(1, loaded / denom);
    const dlPct = Math.min(99, Math.max(1, Math.round(frac * 100)));
    const overallPct = Math.max(floorPercent, Math.round(3 + frac * 15));
    const mbDone = (loaded / (1024 * 1024)).toFixed(1);
    const mbTot = (denom / (1024 * 1024)).toFixed(0);
    postProgress({
      phase: "downloading",
      percent: overallPct,
      message: `Descargando modelo de IA... ${dlPct}% (${mbDone} / ${mbTot} MB)`,
      chunkDetail,
      etaSeconds: eta,
      downloadingModel: true,
    });
  });

  await saveCachedModelBuffer(buf, MODEL_CACHE_KEY);
  return buf;
}

async function createSingleThreadSession(
  ortWasmPath: string,
  baseUrl: string,
  floorPercent: number,
  chunkDetail: string
): Promise<ort.InferenceSession> {
  if (cachedSession) return cachedSession;

  // Use `{ wasm: fullUrl }` so ORT uses its bundled JS glue without dynamic .mjs import failures!
  const wasmFileUrl = new URL("ort-wasm-simd-threaded.wasm", ortWasmPath).href;
  ort.env.wasm.wasmPaths = { wasm: wasmFileUrl };
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  ort.env.wasm.simd = true;

  // `graphOptimizationLevel: "disabled"` avoids cloning 130 MB of weights at startup (prevents 19% OOM!)
  const sessionOptions: ort.InferenceSession.SessionOptions = {
    executionProviders: ["wasm"],
    intraOpNumThreads: 1,
    interOpNumThreads: 1,
    enableCpuMemArena: false,
    enableMemPattern: false,
    graphOptimizationLevel: "disabled",
  };

  {
    let modelBuffer: ArrayBuffer | null = await loadOrDownloadModel(
      baseUrl,
      floorPercent,
      chunkDetail
    );
    postProgress({
      phase: "initializing",
      percent: Math.max(floorPercent, 19),
      message: "Preparando motor Demucs en Modo Secuencial (1 hilo, bajo consumo)...",
      chunkDetail,
      etaSeconds: 4,
      downloadingModel: false,
    });
    let modelBytes: Uint8Array | null = new Uint8Array(modelBuffer);
    modelBuffer = null;
    cachedSession = await ort.InferenceSession.create(modelBytes, sessionOptions);
    modelBytes = null;
  }

  await sleep(GC_PAUSE_MS);
  return cachedSession;
}

/**
 * Run ONNX inference on a single audio window (<= SEGMENT_SAMPLES).
 * Supports stereo or MONO mode (1s mono uses half the output audio buffer RAM).
 * Always tracks & disposes ALL tensors in `finally`.
 */
async function inferSingleStemWindow(
  session: ort.InferenceSession,
  chunkBuf: Float32Array,
  inLeft: Float32Array,
  inRight: Float32Array,
  inOffset: number,
  windowLen: number,
  stem: StemSpec,
  monoMode: boolean
): Promise<{ left: Float32Array; right: Float32Array }> {
  const inputName = session.inputNames[0] || "mix";
  const outputName = session.outputNames[0] || "stems";

  chunkBuf.fill(0);
  const copyLen = Math.min(SEGMENT_SAMPLES, windowLen);
  if (monoMode) {
    for (let i = 0; i < copyLen; i++) {
      const m = 0.5 * (inLeft[inOffset + i] + inRight[inOffset + i]);
      chunkBuf[i] = m;
      chunkBuf[SEGMENT_SAMPLES + i] = m;
    }
  } else {
    for (let i = 0; i < copyLen; i++) {
      chunkBuf[i] = inLeft[inOffset + i];
      chunkBuf[SEGMENT_SAMPLES + i] = inRight[inOffset + i];
    }
  }

  const inputTensor = new ort.Tensor("float32", chunkBuf, [
    1,
    2,
    SEGMENT_SAMPLES,
  ]);
  activeTensors.push(inputTensor);

  let outputs: Record<string, ort.Tensor> | null = null;

  try {
    outputs = await session.run({ [inputName]: inputTensor });
    for (const t of Object.values(outputs)) {
      if (t) activeTensors.push(t);
    }

    const stemTensor = outputs[outputName] ?? Object.values(outputs)[0] ?? null;
    if (!stemTensor) {
      throw new Error("Tensor de salida vacío en ONNX");
    }

    const stemData = stemTensor.data as Float32Array;
    const dims = stemTensor.dims;
    const numStems = dims.length === 4 ? dims[1] : 4;
    const segStride = 2 * SEGMENT_SAMPLES;

    if (monoMode) {
      // Allocate only ONE Float32Array in MONO mode (half RAM!)
      const outMono = new Float32Array(copyLen);
      if (stem.onnxIndex < numStems) {
        const base = stem.onnxIndex * segStride;
        const mergePiano =
          stem.mergePianoIndex !== undefined && stem.mergePianoIndex < numStems
            ? stem.mergePianoIndex * segStride
            : -1;

        for (let i = 0; i < copyLen; i++) {
          const rOff = SEGMENT_SAMPLES + i;
          let mVal = 0.5 * (stemData[base + i] + stemData[base + rOff]);
          if (mergePiano >= 0) {
            mVal +=
              0.5 * (stemData[mergePiano + i] + stemData[mergePiano + rOff]);
          }
          outMono[i] = mVal;
        }
      }
      return { left: outMono, right: outMono };
    }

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
    activeTensors.forEach((t) => {
      try {
        t.dispose?.();
      } catch {
        // ignore
      }
    });
    activeTensors.length = 0;
  }
}

/**
 * Run inference for ONE chunk using the adaptive block size:
 * - 8s: single ~7.8s pass
 * - 4s: sequential 4-second sub-blocks (0.75s overlap)
 * - 2s: sequential 2-second sub-blocks (0.5s overlap)
 * - 1s (+ MONO): sequential 1-second mono sub-blocks (0.25s overlap)
 */
async function inferChunkAdaptive(
  session: ort.InferenceSession,
  chunkBuf: Float32Array,
  inLeft: Float32Array,
  inRight: Float32Array,
  validLen: number,
  stem: StemSpec,
  durationSec: ChunkDurationSec,
  monoMode: boolean
): Promise<{ left: Float32Array; right: Float32Array }> {
  if (durationSec === 8 && !monoMode) {
    return inferSingleStemWindow(
      session,
      chunkBuf,
      inLeft,
      inRight,
      0,
      validLen,
      stem,
      false
    );
  }

  const subSamples =
    durationSec === 4
      ? 4 * SAMPLE_RATE
      : durationSec === 2
        ? 2 * SAMPLE_RATE
        : 1 * SAMPLE_RATE;
  const subOverlap =
    durationSec === 4
      ? Math.round(0.75 * SAMPLE_RATE)
      : durationSec === 2
        ? Math.round(0.5 * SAMPLE_RATE)
        : Math.round(0.25 * SAMPLE_RATE);
  const subStride = Math.max(1, subSamples - subOverlap);

  const outLeft = new Float32Array(validLen);
  const outRight = monoMode ? outLeft : new Float32Array(validLen);

  let subStart = 0;
  let prevEnd = 0;
  let subIndex = 0;

  while (subStart < validLen) {
    const subLen = Math.min(subSamples, validLen - subStart);
    let subResult: { left: Float32Array; right: Float32Array } | null =
      await inferSingleStemWindow(
        session,
        chunkBuf,
        inLeft,
        inRight,
        subStart,
        subLen,
        stem,
        monoMode
      );

    const overlapLen = subIndex === 0 ? 0 : Math.max(0, prevEnd - subStart);
    for (let i = 0; i < subLen; i++) {
      const dst = subStart + i;
      if (i < overlapLen && overlapLen > 0) {
        const alpha = (i + 0.5) / overlapLen;
        outLeft[dst] = outLeft[dst] * (1 - alpha) + subResult.left[i] * alpha;
        if (!monoMode) {
          outRight[dst] =
            outRight[dst] * (1 - alpha) + subResult.right[i] * alpha;
        }
      } else {
        outLeft[dst] = subResult.left[i];
        if (!monoMode) {
          outRight[dst] = subResult.right[i];
        }
      }
    }

    subResult = null;
    prevEnd = subStart + subLen;
    await sleep(GC_PAUSE_MS);

    if (prevEnd >= validLen) break;
    subStart += subStride;
    subIndex++;
  }

  return { left: outLeft, right: outRight };
}

/**
 * Assemble ONE finished stem sequentially from IndexedDB disk chunks into a
 * 16-bit Stereo WAV Blob using streaming 1s linear crossfade overlap-add.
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
      // Defensive silence fallback if a chunk record was missing
      const start = c * STRIDE_SAMPLES;
      const validLen = Math.min(SEGMENT_SAMPLES, totalSamples - start);
      const zeros = new Float32Array(validLen);
      rec = { start, validLen, left: zeros, right: zeros, filledWithSilence: true };
    }

    const isFirst = c === 0;
    const isLast = c === numChunks - 1;
    const validLen = rec.validLen;

    if (numChunks === 1) {
      blobParts.push(
        encodeInterleavedPcm16Slice(rec.left, rec.right, 0, validLen, refStd)
      );
    } else if (isFirst) {
      blobParts.push(
        encodeInterleavedPcm16Slice(
          rec.left,
          rec.right,
          0,
          STRIDE_SAMPLES,
          refStd
        )
      );
      prevTailL = rec.left.slice(STRIDE_SAMPLES, SEGMENT_SAMPLES);
      prevTailR = rec.right.slice(STRIDE_SAMPLES, SEGMENT_SAMPLES);
    } else {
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
        prevTailL = rec.left.slice(STRIDE_SAMPLES, SEGMENT_SAMPLES);
        prevTailR = rec.right.slice(STRIDE_SAMPLES, SEGMENT_SAMPLES);
      }
    }

    rec = null;
  }

  const wavBlob = new Blob(blobParts, { type: "audio/wav" });
  blobParts.length = 0;
  return wavBlob;
}

self.onmessage = async (evt: MessageEvent<SeparateResumeMsg>) => {
  if (evt.data?.type !== "separate") return;

  const {
    filename,
    totalSamples,
    sampleRate,
    numChunks,
    refMean,
    refStd,
    startStemIdx,
    startChunkIdx,
    ortWasmPath,
    baseUrl,
  } = evt.data;

  let currentStemIdx = Math.max(0, startStemIdx);
  let currentChunkIdx = Math.max(0, startChunkIdx);
  let chunkDurationSec: ChunkDurationSec = evt.data.chunkDurationSec;
  let chunkMono: boolean = Boolean(evt.data.chunkMono);
  let intentosChunkActual: number = evt.data.intentosChunkActual || 0;
  let ultimoChunkFallido: string | null = evt.data.ultimoChunkFallido ?? null;
  let silenceChunks: number = evt.data.silenceChunks || 0;
  let maxPercent = Math.max(2, Math.min(97, evt.data.initialMaxPercent));

  const totalUnits = SEQUENTIAL_STEMS.length * numChunks;
  const mapUnitsToPercent = (units: number): number => {
    const frac = Math.min(1, units / Math.max(1, totalUnits));
    return Math.min(97, Math.max(maxPercent, Math.round(20 + frac * 77)));
  };

  let chunkBuf: Float32Array | null = null;
  let inputChunkRef: Awaited<ReturnType<typeof loadInputChunkFromDisk>> = null;
  let stemChunkRef: { left: Float32Array; right: Float32Array } | null = null;

  try {
    // If resuming right after the last chunk of a stem was already saved, assemble WAV first (no ONNX needed!)
    while (
      currentStemIdx < SEQUENTIAL_STEMS.length &&
      currentChunkIdx >= numChunks
    ) {
      const doneStem = SEQUENTIAL_STEMS[currentStemIdx];
      let wavBlob: Blob | null = await assembleStemWavFromDisk(
        doneStem.id,
        numChunks,
        totalSamples,
        sampleRate,
        refStd
      );
      await saveStemWavBlobToDisk(doneStem.id, wavBlob);
      wavBlob = null;
      await clearOutputChunksStore();

      currentStemIdx += 1;
      currentChunkIdx = 0;
      maxPercent = mapUnitsToPercent(currentStemIdx * numChunks);
      await saveCheckpointToDisk({
        filename,
        totalSamples,
        sampleRate,
        numChunks,
        refMean,
        refStd,
        stemIdx: currentStemIdx,
        chunkIdx: 0,
        chunkDurationSec,
        chunkMono: false,
        intentosChunkActual: 0,
        ultimoChunkFallido: null,
        silenceChunks,
        maxPercent,
        updatedAt: Date.now(),
      });
    }

    if (currentStemIdx >= SEQUENTIAL_STEMS.length) {
      self.postMessage({
        type: "done",
        sampleRate,
        maxPercent: 97,
        silenceChunks,
      });
      return;
    }

    const firstGlobalChunk = Math.min(
      totalUnits,
      currentStemIdx * numChunks + currentChunkIdx + 1
    );
    const initialDetail = buildChunkDetail(
      firstGlobalChunk,
      totalUnits,
      intentosChunkActual + 1,
      chunkDurationSec,
      chunkMono
    );

    // Load quantized model ONCE in 1-thread low-RAM mode
    const session = await createSingleThreadSession(
      ortWasmPath,
      baseUrl,
      maxPercent,
      initialDetail
    );

    const totalSec = totalSamples / sampleRate;
    const sepStartMs = performance.now();
    let sessionProcessedUnits = 0;

    // Single reusable ONNX input buffer (2 * 343,980 floats = 2.75 MB total)
    chunkBuf = new Float32Array(2 * SEGMENT_SAMPLES);

    // GOLDEN RULE: 1 STEM AT A TIME, 1 CHUNK AT A TIME
    for (
      let stemIdx = currentStemIdx;
      stemIdx < SEQUENTIAL_STEMS.length;
      stemIdx++
    ) {
      currentStemIdx = stemIdx;
      const stem = SEQUENTIAL_STEMS[stemIdx];

      // Skip entire stem if its finished WAV is ALREADY saved in IndexedDB!
      if (await hasStemWavBlobOnDisk(stem.id)) {
        const nextStemIdx = stemIdx + 1;
        maxPercent = mapUnitsToPercent(nextStemIdx * numChunks);
        await saveCheckpointToDisk({
          filename,
          totalSamples,
          sampleRate,
          numChunks,
          refMean,
          refStd,
          stemIdx: nextStemIdx,
          chunkIdx: 0,
          chunkDurationSec,
          chunkMono: false,
          intentosChunkActual: 0,
          ultimoChunkFallido: null,
          silenceChunks,
          maxPercent,
          updatedAt: Date.now(),
        });
        currentChunkIdx = 0;
        continue;
      }

      const firstChunk = stemIdx === startStemIdx ? currentChunkIdx : 0;

      // Only clear output_chunks when starting a brand-new stem from chunk 0
      if (firstChunk === 0) {
        await clearOutputChunksStore();
      }

      for (let c = firstChunk; c < numChunks; c++) {
        currentChunkIdx = c;
        const chunkKey = `${stemIdx}_${c}`;
        const globalChunkNum = stemIdx * numChunks + c + 1;

        // SKIP chunks already saved in IndexedDB (never re-process finished chunks!)
        if (await hasStemChunkOnDisk(stem.id, c)) {
          const completedAfterSkip = stemIdx * numChunks + (c + 1);
          maxPercent = mapUnitsToPercent(completedAfterSkip);
          await saveCheckpointToDisk({
            filename,
            totalSamples,
            sampleRate,
            numChunks,
            refMean,
            refStd,
            stemIdx,
            chunkIdx: c + 1,
            chunkDurationSec,
            chunkMono: false,
            intentosChunkActual: 0,
            ultimoChunkFallido: null,
            silenceChunks,
            maxPercent,
            updatedAt: Date.now(),
          });
          continue;
        }

        // Reset failure counter when moving to a different chunk
        if (ultimoChunkFallido !== null && ultimoChunkFallido !== chunkKey) {
          intentosChunkActual = 0;
          ultimoChunkFallido = null;
          chunkMono = false;
        }

        inputChunkRef = await loadInputChunkFromDisk(c);
        if (!inputChunkRef) {
          throw new Error(`No se encontró input_chunk ${c} en IndexedDB`);
        }

        const chunkStart = inputChunkRef.start;
        const validLen = inputChunkRef.validLen;
        const processedSec = Math.min(
          totalSec,
          (chunkStart + validLen) / sampleRate
        );

        const completedBefore = stemIdx * numChunks + c;
        maxPercent = mapUnitsToPercent(completedBefore);

        const elapsedSec = (performance.now() - sepStartMs) / 1000;
        const remainingUnits = Math.max(1, totalUnits - completedBefore);
        const eta =
          sessionProcessedUnits > 0
            ? Math.max(
                1,
                Math.round((elapsedSec / sessionProcessedUnits) * remainingUnits)
              )
            : Math.max(10, Math.round(remainingUnits * 12));

        const detailText = buildChunkDetail(
          globalChunkNum,
          totalUnits,
          intentosChunkActual + 1,
          chunkDurationSec,
          chunkMono
        );

        postProgress({
          phase: "separating",
          percent: maxPercent,
          message: buildWorkingStatusMessage(
            stemIdx,
            stem.label,
            processedSec,
            totalSec
          ),
          chunkDetail: detailText,
          etaSeconds: eta,
          downloadingModel: false,
          paused: false,
        });

        stemChunkRef = await inferChunkAdaptive(
          session,
          chunkBuf,
          inputChunkRef.left,
          inputChunkRef.right,
          validLen,
          stem,
          chunkDurationSec,
          chunkMono
        );

        // Save finished stem chunk to IndexedDB
        await saveStemChunkToDisk(stem.id, c, {
          start: chunkStart,
          validLen,
          left: stemChunkRef.left,
          right: stemChunkRef.right,
        });

        // Release ALL chunk references immediately
        inputChunkRef = null;
        stemChunkRef = null;

        // Chunk succeeded! Reset failure counter and mono fallback for next chunk
        intentosChunkActual = 0;
        ultimoChunkFallido = null;
        chunkMono = false;

        sessionProcessedUnits++;
        const completedAfter = stemIdx * numChunks + (c + 1);
        maxPercent = mapUnitsToPercent(completedAfter);

        await saveCheckpointToDisk({
          filename,
          totalSamples,
          sampleRate,
          numChunks,
          refMean,
          refStd,
          stemIdx,
          chunkIdx: c + 1,
          chunkDurationSec,
          chunkMono: false,
          intentosChunkActual: 0,
          ultimoChunkFallido: null,
          silenceChunks,
          maxPercent,
          updatedAt: Date.now(),
        });

        // Wait 50ms for browser GC
        await sleep(GC_PAUSE_MS);

        const postElapsed = (performance.now() - sepStartMs) / 1000;
        const postRemaining = Math.max(0, totalUnits - completedAfter);
        const postEta =
          postRemaining > 0 && sessionProcessedUnits > 0
            ? Math.max(
                1,
                Math.round((postElapsed / sessionProcessedUnits) * postRemaining)
              )
            : 2;

        postProgress({
          phase: "separating",
          percent: maxPercent,
          message: buildWorkingStatusMessage(
            stemIdx,
            stem.label,
            processedSec,
            totalSec
          ),
          chunkDetail: detailText,
          etaSeconds: postEta,
          downloadingModel: false,
          paused: false,
        });
      }

      // Assemble finished stem WAV sequentially from IndexedDB disk chunks
      currentChunkIdx = numChunks;
      let wavBlob: Blob | null = await assembleStemWavFromDisk(
        stem.id,
        numChunks,
        totalSamples,
        sampleRate,
        refStd
      );
      await saveStemWavBlobToDisk(stem.id, wavBlob);
      wavBlob = null;

      await clearOutputChunksStore();
      const nextStemIdx = stemIdx + 1;
      maxPercent = mapUnitsToPercent(nextStemIdx * numChunks);
      await saveCheckpointToDisk({
        filename,
        totalSamples,
        sampleRate,
        numChunks,
        refMean,
        refStd,
        stemIdx: nextStemIdx,
        chunkIdx: 0,
        chunkDurationSec,
        chunkMono: false,
        intentosChunkActual: 0,
        ultimoChunkFallido: null,
        silenceChunks,
        maxPercent,
        updatedAt: Date.now(),
      });

      currentStemIdx = nextStemIdx;
      currentChunkIdx = 0;
      await sleep(GC_PAUSE_MS);
    }

    chunkBuf = null;
    await releaseSessionSafe();

    self.postMessage({
      type: "done",
      sampleRate,
      maxPercent,
      silenceChunks,
    });
  } catch (err) {
    // Release large local refs BEFORE cleanup
    chunkBuf = null;
    inputChunkRef = null;
    stemChunkRef = null;

    const errMsg = err instanceof Error ? err.message : String(err);
    const chunkKey = `${currentStemIdx}_${currentChunkIdx}`;
    const globalChunkNum = Math.min(
      totalUnits,
      currentStemIdx * numChunks + currentChunkIdx + 1
    );

    if (ultimoChunkFallido === chunkKey) {
      intentosChunkActual += 1;
    } else {
      ultimoChunkFallido = chunkKey;
      intentosChunkActual = 1;
    }

    // REAL MEMORY CLEANUP BEFORE ANY RETRY (1000ms -> dispose -> release -> gc -> 500ms)
    await forceRealMemoryCleanup();

    let nextDurationSec: ChunkDurationSec = chunkDurationSec;
    let nextMono = chunkMono;
    let nextStemIdx = currentStemIdx;
    let nextChunkIdx = currentChunkIdx;
    let nextIntentos = intentosChunkActual;
    let nextUltimo: string | null = ultimoChunkFallido;
    let filledSilence = false;

    if (intentosChunkActual === 1) {
      console.error(
        `FALLÓ chunk ${globalChunkNum}, intento 1, error: ${errMsg}, esperando 3s y liberando memoria`
      );
    } else if (intentosChunkActual === 2) {
      nextDurationSec = chunkDurationSec > 4 ? 4 : chunkDurationSec;
      console.error(
        `FALLÓ chunk ${globalChunkNum}, intento 2, error: ${errMsg}, bajando a ${nextDurationSec}s`
      );
    } else if (intentosChunkActual === 3) {
      nextDurationSec = 2;
      console.error(
        `FALLÓ chunk ${globalChunkNum}, intento 3, error: ${errMsg}, bajando a 2s y recargando modelo limpio`
      );
      await clearCachedModelBuffer(MODEL_CACHE_KEY);
    } else if (intentosChunkActual === 4) {
      nextDurationSec = 1;
      nextMono = true;
      console.error(
        `FALLÓ chunk ${globalChunkNum}, intento 4, error: ${errMsg}, bajando a 1s en modo MONO`
      );
    } else {
      // 5th failure on this chunk -> NEVER loop infinitely! Fill with silence & move on!
      console.error(
        `FALLÓ chunk ${globalChunkNum}, intento ${intentosChunkActual}, error: ${errMsg}, rellenando con silencio y avanzando al siguiente chunk`
      );
      const stemSpec = SEQUENTIAL_STEMS[currentStemIdx];
      if (stemSpec && currentChunkIdx < numChunks) {
        const start = currentChunkIdx * STRIDE_SAMPLES;
        const validLen = Math.min(SEGMENT_SAMPLES, totalSamples - start);
        const silence = new Float32Array(validLen);
        await saveStemChunkToDisk(stemSpec.id, currentChunkIdx, {
          start,
          validLen,
          left: silence,
          right: silence,
          filledWithSilence: true,
          note: "chunk con error, rellenado con silencio",
        });
      }

      silenceChunks += 1;
      filledSilence = true;
      nextChunkIdx = currentChunkIdx + 1;
      nextIntentos = 0;
      nextUltimo = null;
      nextMono = false;
      nextDurationSec = 4; // Resume next chunk conservatively at 4s

      // If that was the last chunk of this stem, assemble WAV right now without needing ONNX!
      if (stemSpec && nextChunkIdx >= numChunks) {
        try {
          let wavBlob: Blob | null = await assembleStemWavFromDisk(
            stemSpec.id,
            numChunks,
            totalSamples,
            sampleRate,
            refStd
          );
          await saveStemWavBlobToDisk(stemSpec.id, wavBlob);
          wavBlob = null;
          await clearOutputChunksStore();
        } catch {
          // ignore
        }
        nextStemIdx = currentStemIdx + 1;
        nextChunkIdx = 0;
        maxPercent = mapUnitsToPercent(nextStemIdx * numChunks);
      } else {
        const completedAfterSilence = currentStemIdx * numChunks + nextChunkIdx;
        maxPercent = mapUnitsToPercent(completedAfterSilence);
      }
    }

    try {
      await saveCheckpointToDisk({
        filename,
        totalSamples,
        sampleRate,
        numChunks,
        refMean,
        refStd,
        stemIdx: nextStemIdx,
        chunkIdx: nextChunkIdx,
        chunkDurationSec: nextDurationSec,
        chunkMono: nextMono,
        intentosChunkActual: nextIntentos,
        ultimoChunkFallido: nextUltimo,
        silenceChunks,
        maxPercent,
        updatedAt: Date.now(),
      });
    } catch {
      // ignore checkpoint save failure
    }

    self.postMessage({
      type: "paused_recover",
      handledByWorker: true,
      stemIdx: nextStemIdx,
      chunkIdx: nextChunkIdx,
      chunkDurationSec: nextDurationSec,
      chunkMono: nextMono,
      intentosChunkActual: nextIntentos,
      ultimoChunkFallido: nextUltimo,
      silenceChunks,
      filledSilence,
      maxPercent,
      errorMessage: errMsg,
    });
  }
};
