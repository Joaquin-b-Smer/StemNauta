/**
 * Dedicated Web Worker running HTDemucs ONNX via onnxruntime-web (WASM)
 * in STRICTLY SEQUENTIAL ULTRA-LOW-RAM MODE with CHECKPOINTING & ADAPTIVE 8s -> 5s -> 3s.
 *
 * - Single-threaded ONNX WASM (`numThreads = 1`, `intraOpNumThreads = 1`,
 *   `interOpNumThreads = 1`, `enableCpuMemArena = false`, `enableMemPattern = false`).
 * - Quantized fp16 model (~130 MB) loaded ONCE from IndexedDB cache; JS ArrayBuffer
 *   is block-scoped and freed immediately after session creation.
 * - Strictly 1 stem at a time (Voz -> Batería -> Bajo -> Guitarra -> Otros),
 *   strictly 1 chunk at a time from IndexedDB (never 2 chunks or 2 stems in RAM).
 * - Immediately disposes input & output tensors, saves chunk & checkpoint to
 *   IndexedDB, clears references, and waits 50ms for browser GC.
 * - On any memory/WASM/transient failure: never aborts with a fatal error; saves
 *   exact checkpoint with stepped-down chunk mode (8s -> 5s -> 3s) and signals
 *   `paused_recover` so the orchestrator terminates this worker (reclaiming 100%
 *   of WASM memory), pauses 3 seconds, and spawns a clean worker right where it stopped.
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
  type ChunkBlockMode,
  clearOutputChunksStore,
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

// Sub-block step-down presets for low-RAM auto-recovery: 8s -> 5s -> 3s
const SUB_5S_SAMPLES = 5 * SAMPLE_RATE; // 220,500 samples
const SUB_5S_OVERLAP = SAMPLE_RATE; // 44,100 samples (1.0s)
const SUB_5S_STRIDE = SUB_5S_SAMPLES - SUB_5S_OVERLAP; // 176,400 samples

const SUB_3S_SAMPLES = 3 * SAMPLE_RATE; // 132,300 samples
const SUB_3S_OVERLAP = Math.round(0.75 * SAMPLE_RATE); // 33,075 samples (0.75s)
const SUB_3S_STRIDE = SUB_3S_SAMPLES - SUB_3S_OVERLAP; // 99,225 samples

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
  chunkMode: ChunkBlockMode;
  initialMaxPercent: number;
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

function stepDownChunkMode(mode: ChunkBlockMode): ChunkBlockMode {
  if (mode === "8s") return "5s";
  return "3s";
}

function buildWorkingStatusMessage(
  stemIdx: number,
  stemLabel: string,
  processedSec: number,
  totalSec: number
): string {
  return `Separando... Pista ${stemIdx + 1}/5 - ${stemLabel} - ${formatClock(processedSec)} / ${formatClock(totalSec)} - Modo Secuencial: de a una pista a la vez para que funcione en cualquier PC. Si se pausa, continúa solo. No cierres esta pestaña.`;
}

function postProgress(payload: {
  phase: "downloading" | "initializing" | "separating";
  percent: number;
  message: string;
  etaSeconds: number | null;
  downloadingModel: boolean;
  paused?: boolean;
}) {
  self.postMessage({ type: "progress", ...payload });
}

/**
 * Single-allocation streaming fetch: pre-allocates one Uint8Array when
 * content-length is known so the 130 MB model is never double-buffered in RAM.
 */
async function fetchWithProgress(
  url: string,
  onProgress: (loaded: number, total: number, etaSec: number | null) => void
): Promise<ArrayBuffer> {
  const res = await fetch(url, { mode: "cors" });
  if (!res.ok) {
    throw new Error(`HTTP ${res.status}`);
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
  floorPercent: number
): Promise<ArrayBuffer> {
  // 1) Load ONCE from IndexedDB cache (100% offline after first download)
  const fromIdb = await loadCachedModelBuffer(MODEL_CACHE_KEY);
  if (fromIdb) {
    postProgress({
      phase: "initializing",
      percent: Math.max(floorPercent, 10),
      message: "Cargando modelo de IA desde caché local (100% offline)...",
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
      const buf = await fetchWithProgress(localUrl, (loaded, total, eta) => {
        const denom = total > 0 ? total : MODEL_APPROX_MB * 1024 * 1024;
        const frac = Math.min(1, loaded / denom);
        const dlPct = Math.min(99, Math.max(1, Math.round(frac * 100)));
        const overallPct = Math.max(floorPercent, Math.round(3 + frac * 15));
        postProgress({
          phase: "downloading",
          percent: overallPct,
          message: `Descargando modelo de IA... ${dlPct}%`,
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
    // Local file absent — use quantized HF CDN model
  }

  // 3) Download quantized fp16 model once from Hugging Face CDN and persist in IndexedDB
  postProgress({
    phase: "downloading",
    percent: Math.max(floorPercent, 3),
    message: "Descargando modelo de IA... 1%",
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
  floorPercent: number
): Promise<ort.InferenceSession> {
  if (cachedSession) return cachedSession;

  // STRICTLY 1-THREAD, LOW-MEMORY WASM CONFIG
  ort.env.wasm.wasmPaths = ortWasmPath;
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  ort.env.wasm.simd = true;

  const sessionOptions: ort.InferenceSession.SessionOptions = {
    executionProviders: ["wasm"],
    intraOpNumThreads: 1,
    interOpNumThreads: 1,
    enableCpuMemArena: false,
    enableMemPattern: false,
    graphOptimizationLevel: "basic",
  };

  // Block-scope model ArrayBuffer so it is eligible for GC immediately after session creation
  {
    const modelBuffer = await loadOrDownloadModel(baseUrl, floorPercent);
    postProgress({
      phase: "initializing",
      percent: Math.max(floorPercent, 19),
      message: "Preparando motor Demucs en Modo Secuencial (1 hilo, bajo consumo)...",
      etaSeconds: 4,
      downloadingModel: false,
    });
    const modelBytes = new Uint8Array(modelBuffer);
    cachedSession = await ort.InferenceSession.create(modelBytes, sessionOptions);
  }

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
  let outputs: Record<string, ort.Tensor> | null = null;

  try {
    outputs = await session.run({ [inputName]: inputTensor });
    const stemTensor = outputs[outputName] ?? Object.values(outputs)[0] ?? null;
    if (!stemTensor) {
      throw new Error("Empty ONNX output tensor.");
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
    }
  }
}

/**
 * Run inference for ONE chunk using the active adaptive mode:
 * - "8s": single ~7.8s pass
 * - "5s": sequential 5-second sub-blocks with 1.0s overlap + 50ms GC pause
 * - "3s": sequential 3-second sub-blocks with 0.75s overlap + 50ms GC pause
 */
async function inferChunkAdaptive(
  session: ort.InferenceSession,
  chunkBuf: Float32Array,
  inLeft: Float32Array,
  inRight: Float32Array,
  validLen: number,
  stem: StemSpec,
  chunkMode: ChunkBlockMode
): Promise<{ left: Float32Array; right: Float32Array }> {
  if (chunkMode === "8s") {
    return inferSingleStemWindow(
      session,
      chunkBuf,
      inLeft,
      inRight,
      0,
      validLen,
      stem
    );
  }

  const subSamples = chunkMode === "5s" ? SUB_5S_SAMPLES : SUB_3S_SAMPLES;
  const subStride = chunkMode === "5s" ? SUB_5S_STRIDE : SUB_3S_STRIDE;

  const outLeft = new Float32Array(validLen);
  const outRight = new Float32Array(validLen);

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
        stem
      );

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
 * Never allocates full-song Float32Arrays in RAM.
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
      throw new Error(`Missing stem chunk ${stemId}_${c}`);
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
    chunkMode,
    initialMaxPercent,
    ortWasmPath,
    baseUrl,
  } = evt.data;

  let currentStemIdx = Math.max(0, startStemIdx);
  let currentChunkIdx = Math.max(0, startChunkIdx);
  let maxPercent = Math.max(2, Math.min(97, initialMaxPercent));
  let didFailDuringInference = false;

  const totalUnits = SEQUENTIAL_STEMS.length * numChunks;
  const mapUnitsToPercent = (units: number): number => {
    const frac = Math.min(1, units / Math.max(1, totalUnits));
    return Math.min(97, Math.max(maxPercent, Math.round(20 + frac * 77)));
  };

  try {
    const session = await createSingleThreadSession(
      ortWasmPath,
      baseUrl,
      maxPercent
    );

    const totalSec = totalSamples / sampleRate;
    const sepStartMs = performance.now();
    const initialCompletedUnits =
      currentStemIdx * numChunks + Math.min(numChunks, currentChunkIdx);
    let sessionProcessedUnits = 0;

    // Single reusable ONNX input buffer (2 * 343,980 floats = 2.75 MB total)
    const chunkBuf = new Float32Array(2 * SEGMENT_SAMPLES);

    // GOLDEN RULE: 1 STEM AT A TIME, 1 CHUNK AT A TIME (NEVER PARALLEL)
    for (
      let stemIdx = currentStemIdx;
      stemIdx < SEQUENTIAL_STEMS.length;
      stemIdx++
    ) {
      currentStemIdx = stemIdx;
      const stem = SEQUENTIAL_STEMS[stemIdx];
      const firstChunk = stemIdx === startStemIdx ? currentChunkIdx : 0;

      // Only clear output_chunks when starting this stem from chunk 0 (preserve checkpoint chunks!)
      if (firstChunk === 0) {
        await clearOutputChunksStore();
      }

      for (let c = firstChunk; c < numChunks; c++) {
        currentChunkIdx = c;
        let inputChunk = await loadInputChunkFromDisk(c);
        if (!inputChunk) {
          throw new Error(`Missing input chunk ${c}`);
        }

        const chunkStart = inputChunk.start;
        const validLen = inputChunk.validLen;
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

        postProgress({
          phase: "separating",
          percent: maxPercent,
          message: buildWorkingStatusMessage(
            stemIdx,
            stem.label,
            processedSec,
            totalSec
          ),
          etaSeconds: eta,
          downloadingModel: false,
          paused: false,
        });

        didFailDuringInference = true;
        let stemChunk = await inferChunkAdaptive(
          session,
          chunkBuf,
          inputChunk.left,
          inputChunk.right,
          validLen,
          stem,
          chunkMode
        );
        didFailDuringInference = false;

        // Save this single stem chunk to IndexedDB disk
        await saveStemChunkToDisk(stem.id, c, {
          start: chunkStart,
          validLen,
          left: stemChunk.left,
          right: stemChunk.right,
        });

        // Release ALL chunk references immediately
        inputChunk = null;
        stemChunk = null as unknown as { left: Float32Array; right: Float32Array };

        sessionProcessedUnits++;
        const completedAfter = stemIdx * numChunks + (c + 1);
        maxPercent = mapUnitsToPercent(completedAfter);

        // Save exact checkpoint to IndexedDB BEFORE GC pause
        await saveCheckpointToDisk({
          filename,
          totalSamples,
          sampleRate,
          numChunks,
          refMean,
          refStd,
          stemIdx,
          chunkIdx: c + 1,
          chunkMode,
          maxPercent,
          updatedAt: Date.now(),
        });

        // Wait 50ms for browser GC to reclaim memory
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

      // Clear temporary chunks for this stem and advance checkpoint to next stem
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
        chunkMode,
        maxPercent,
        updatedAt: Date.now(),
      });

      currentStemIdx = nextStemIdx;
      currentChunkIdx = 0;
      await sleep(GC_PAUSE_MS);
    }

    // Release ONNX session cleanly so WASM memory returns to OS
    if (cachedSession) {
      try {
        await cachedSession.release();
      } catch {
        // ignore
      }
      cachedSession = null;
    }

    void initialCompletedUnits;
    self.postMessage({
      type: "done",
      sampleRate,
      maxPercent,
    });
  } catch {
    // NEVER abort with a fatal error!
    // Step down chunk size (8s -> 5s -> 3s) if inference failed, persist checkpoint,
    // and let the orchestrator terminate this worker, wait 3s, and respawn cleanly.
    const nextMode: ChunkBlockMode = didFailDuringInference
      ? stepDownChunkMode(chunkMode)
      : chunkMode;

    try {
      await saveCheckpointToDisk({
        filename,
        totalSamples,
        sampleRate,
        numChunks,
        refMean,
        refStd,
        stemIdx: currentStemIdx,
        chunkIdx: currentChunkIdx,
        chunkMode: nextMode,
        maxPercent,
        updatedAt: Date.now(),
      });
    } catch {
      // ignore IndexedDB error during recovery
    }

    self.postMessage({
      type: "paused_recover",
      stemIdx: currentStemIdx,
      chunkIdx: currentChunkIdx,
      nextChunkMode: nextMode,
      maxPercent,
    });
  }
};
