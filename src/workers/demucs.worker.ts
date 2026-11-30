/**
 * Dedicated Web Worker running HTDemucs ONNX (quantized fp16, 5 fixed stems)
 * in MEDIUM QUALITY (22,050 Hz -> upsampled to 44,100 Hz on export):
 *
 * 1. WEBGPU FIRST (`executionProviders: ['webgpu']`, FP16 via `shader-f16` GPUDevice,
 *    using self-hosted `onnxruntime-web/jspi` 17.09 MB < 25 MiB Cloudflare limit).
 * 2. AUTOMATIC SILENT FALLBACK TO WASM (`executionProviders: ['wasm']`, 1 thread,
 *    `enableCpuMemArena: false`, `graphOptimizationLevel: "disabled"`, self-hosted
 *    14.16 MB `onnxruntime-web/wasm`) if WebGPU is unavailable or fails.
 * 3. STRICTLY SEQUENTIAL (1 stem at a time, 1 chunk at a time, 1s overlap):
 *    - WebGPU default chunk: 20s
 *    - WASM default chunk:   8s
 *    - IndexedDB checkpoint after every chunk; skips already-saved stems/chunks.
 *    - Anti-loop 5-step ladder per chunk:
 *        Attempt 1 fail -> 3s pause + real memory cleanup -> retry
 *        Attempt 2 fail -> halve chunk (20s -> 10s, or 8s -> 5s) -> retry
 *        Attempt 3 fail -> halve again (10s -> 5s, or 5s -> 2s) + reload clean model
 *        Attempt 4 fail -> 2s MONO mode -> retry
 *        Attempt 5 fail -> fill chunk with silence & advance to NEXT chunk!
 */

/// <reference lib="webworker" />

import type * as OrtTypes from "onnxruntime-web/wasm";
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
  type ComputeBackend,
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
  encodeUpsampled2xInterleavedPcm16Slice,
} from "../lib/wav-codec";

const PROCESS_SAMPLE_RATE = 22050;
const EXPORT_SAMPLE_RATE = 44100;
const MODEL_SEGMENT_44K = 343980; // Exact HTDemucs model tensor length @ 44.1 kHz (~7.8s)
const MODEL_SEGMENT_22K = Math.floor(MODEL_SEGMENT_44K / 2); // 171,990 samples @ 22.05 kHz (~7.8s)
const MODEL_SUB_OVERLAP_22K = Math.round(0.75 * PROCESS_SAMPLE_RATE); // 0.75s overlap between inner model frames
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

interface SeparateWorkerMsg {
  type: "separate";
  filename: string;
  processSampleRate: number;
  exportSampleRate: number;
  totalSamples22k: number;
  outerChunkSamples: number;
  overlapSamples: number;
  numChunks: number;
  refMean: number;
  refStd: number;
  backend: ComputeBackend;
  fellBackToWasm: boolean;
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

type OrtModule = typeof OrtTypes;

let activeOrt: OrtModule | null = null;
let cachedSession: OrtTypes.InferenceSession | null = null;
let cachedBackend: ComputeBackend | null = null;
const activeTensors: OrtTypes.Tensor[] = [];

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function formatClock(seconds: number): string {
  const safe = Math.max(0, Math.round(seconds));
  const mins = Math.floor(safe / 60);
  const secs = safe % 60;
  return `${mins}:${secs.toString().padStart(2, "0")}`;
}

function halveChunkDuration(sec: ChunkDurationSec): ChunkDurationSec {
  if (sec === 20) return 10;
  if (sec === 10 || sec === 8) return 5;
  return 2;
}

function buildWorkingStatusMessage(
  backend: ComputeBackend,
  stemIdx: number,
  stemLabel: string,
  processedSec: number,
  totalSec: number
): string {
  const timeStr = `${formatClock(processedSec)} / ${formatClock(totalSec)}`;
  if (backend === "webgpu") {
    return `Separando con tu GPU (WebGPU) - Calidad Media - Pista ${stemIdx + 1}/5 - ${stemLabel} - ${timeStr} - Si se pausa, continúa solo. No cierres esta pestaña.`;
  }
  return `Modo Compatible (CPU) - Más lento - Calidad Media - Pista ${stemIdx + 1}/5 - ${stemLabel} - ${timeStr} - Si se pausa, continúa solo. No cierres esta pestaña.`;
}

function buildChunkDetail(
  backend: ComputeBackend,
  globalChunk: number,
  totalChunks: number,
  attemptNum: number,
  durationSec: ChunkDurationSec,
  mono: boolean
): string {
  const engineTag = backend === "webgpu" ? "WebGPU FP16" : "Modo Compatible (CPU)";
  const modeSuffix = mono ? " (MONO)" : "";
  return `${engineTag} • Chunk ${globalChunk}/${totalChunks} - Intento ${Math.min(5, Math.max(1, attemptNum))}/5 - Tamaño actual: ${durationSec} seg${modeSuffix} - Si falla 5 veces, se salta ese pedacito y sigue`;
}

function postProgress(payload: {
  phase: "downloading" | "initializing" | "separating";
  percent: number;
  message: string;
  chunkDetail?: string;
  backend: ComputeBackend;
  backendNotice?: string;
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
    cachedBackend = null;
  }
}

/**
 * Mandatory real memory cleanup between retries:
 * 1000ms -> dispose tensors -> session.release() -> globalThis.gc?.() -> 500ms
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
    // ignore
  }
  await sleep(500);
}

/** Single-allocation streaming fetch (avoids doubling the 130 MB model in RAM). */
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
  backend: ComputeBackend,
  chunkDetail: string,
  backendNotice?: string
): Promise<ArrayBuffer> {
  const fromIdb = await loadCachedModelBuffer(MODEL_CACHE_KEY);
  if (fromIdb) {
    postProgress({
      phase: "initializing",
      percent: Math.max(floorPercent, 10),
      message: "Cargando modelo de IA FP16 desde caché local (100% offline)...",
      chunkDetail,
      backend,
      backendNotice,
      etaSeconds: 2,
      downloadingModel: false,
    });
    return fromIdb;
  }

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
          message: `Descargando modelo de IA FP16... ${dlPct}%`,
          chunkDetail,
          backend,
          backendNotice,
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

  postProgress({
    phase: "downloading",
    percent: Math.max(floorPercent, 3),
    message: "Descargando modelo de IA FP16... 1%",
    chunkDetail,
    backend,
    backendNotice,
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
      message: `Descargando modelo de IA FP16... ${dlPct}% (${mbDone} / ${mbTot} MB)`,
      chunkDetail,
      backend,
      backendNotice,
      etaSeconds: eta,
      downloadingModel: true,
    });
  });

  await saveCachedModelBuffer(buf, MODEL_CACHE_KEY);
  return buf;
}

interface NavigatorGpuLike {
  gpu?: {
    requestAdapter(opts?: { powerPreference?: string }): Promise<{
      features?: { has(name: string): boolean };
      requestDevice(desc?: { requiredFeatures?: string[] }): Promise<unknown>;
    } | null>;
  };
}

/**
 * Try WebGPU (FP16) FIRST via self-hosted `onnxruntime-web/jspi`.
 * If WebGPU/JSPI is unavailable or fails for any reason, automatically fall
 * back to `onnxruntime-web/wasm` (CPU 1-thread, low-RAM) with zero fatal error!
 */
async function createWebGpuOrWasmSession(
  preferredBackend: ComputeBackend,
  ortWasmPath: string,
  baseUrl: string,
  floorPercent: number,
  chunkDetail: string,
  initialNotice?: string
): Promise<{
  ort: OrtModule;
  session: OrtTypes.InferenceSession;
  backend: ComputeBackend;
  fellBackToWasm: boolean;
  backendNotice?: string;
}> {
  if (cachedSession && activeOrt && cachedBackend === preferredBackend) {
    return {
      ort: activeOrt,
      session: cachedSession,
      backend: cachedBackend,
      fellBackToWasm: cachedBackend === "wasm" && Boolean(initialNotice),
      backendNotice: initialNotice,
    };
  }

  let modelBuffer: ArrayBuffer | null = await loadOrDownloadModel(
    baseUrl,
    floorPercent,
    preferredBackend,
    chunkDetail,
    initialNotice
  );

  // 1) WEBGPU FIRST (FP16)
  if (preferredBackend === "webgpu") {
    const hasJspi =
      typeof WebAssembly === "object" &&
      typeof (WebAssembly as unknown as { Suspending?: unknown }).Suspending ===
        "function";
    const navGpu = (self.navigator as unknown as NavigatorGpuLike)?.gpu;

    if (navGpu && hasJspi) {
      try {
        const adapter = await navGpu.requestAdapter({
          powerPreference: "high-performance",
        });
        if (adapter) {
          const supportsFp16 = Boolean(adapter.features?.has("shader-f16"));
          const gpuDevice = await adapter.requestDevice(
            supportsFp16 ? { requiredFeatures: ["shader-f16"] } : undefined
          );

          postProgress({
            phase: "initializing",
            percent: Math.max(floorPercent, 19),
            message:
              "Iniciando motor WebGPU (GPU FP16) - Calidad Media...",
            chunkDetail,
            backend: "webgpu",
            etaSeconds: 3,
            downloadingModel: false,
          });

          const ortJspi = (await import(
            "onnxruntime-web/jspi"
          )) as unknown as OrtModule;

          const jspiWasmUrl = new URL(
            "ort-wasm-simd-threaded.jspi.wasm",
            ortWasmPath
          ).href;
          ortJspi.env.wasm.wasmPaths = { wasm: jspiWasmUrl };
          ortJspi.env.wasm.numThreads = 1;
          ortJspi.env.wasm.proxy = false;
          ortJspi.env.wasm.simd = true;

          const webgpuEnv = (
            ortJspi.env as unknown as {
              webgpu?: { device?: unknown; powerPreference?: string };
            }
          ).webgpu;
          if (webgpuEnv) {
            webgpuEnv.device = gpuDevice;
            webgpuEnv.powerPreference = "high-performance";
          }

          let modelBytes: Uint8Array | null = new Uint8Array(modelBuffer);
          const session = await ortJspi.InferenceSession.create(modelBytes, {
            executionProviders: ["webgpu"],
            enableCpuMemArena: false,
            enableMemPattern: false,
            graphOptimizationLevel: "basic",
          });
          modelBytes = null;
          modelBuffer = null;

          activeOrt = ortJspi;
          cachedSession = session;
          cachedBackend = "webgpu";
          await sleep(GC_PAUSE_MS);

          return {
            ort: ortJspi,
            session,
            backend: "webgpu",
            fellBackToWasm: false,
          };
        }
      } catch (gpuErr) {
        console.warn(
          "[StemNauta] WebGPU no disponible o falló al inicializar, cambiando a Modo Compatible (WASM):",
          gpuErr
        );
      }
    } else {
      console.warn(
        "[StemNauta] WebGPU/JSPI no disponible en este navegador, usando Modo Compatible (WASM)."
      );
    }
  }

  // 2) AUTOMATIC SILENT FALLBACK TO CPU WASM (1 hilo, bajo consumo)
  const fallbackNotice = "Tu PC no tiene WebGPU, usando Modo Compatible";
  postProgress({
    phase: "initializing",
    percent: Math.max(floorPercent, 19),
    message:
      "Modo Compatible (CPU) - Más lento - Preparando motor local...",
    chunkDetail,
    backend: "wasm",
    backendNotice: fallbackNotice,
    etaSeconds: 4,
    downloadingModel: false,
  });

  const ortWasm = (await import(
    "onnxruntime-web/wasm"
  )) as unknown as OrtModule;

  const wasmFileUrl = new URL("ort-wasm-simd-threaded.wasm", ortWasmPath).href;
  ortWasm.env.wasm.wasmPaths = { wasm: wasmFileUrl };
  ortWasm.env.wasm.numThreads = 1;
  ortWasm.env.wasm.proxy = false;
  ortWasm.env.wasm.simd = true;

  let modelBytes: Uint8Array | null = new Uint8Array(modelBuffer!);
  modelBuffer = null;
  const session = await ortWasm.InferenceSession.create(modelBytes, {
    executionProviders: ["wasm"],
    intraOpNumThreads: 1,
    interOpNumThreads: 1,
    enableCpuMemArena: false,
    enableMemPattern: false,
    graphOptimizationLevel: "disabled",
  });
  modelBytes = null;

  activeOrt = ortWasm;
  cachedSession = session;
  cachedBackend = "wasm";
  await sleep(GC_PAUSE_MS);

  return {
    ort: ortWasm,
    session,
    backend: "wasm",
    fellBackToWasm: true,
    backendNotice: fallbackNotice,
  };
}

/**
 * Run a single Demucs model pass (`[1, 2, 343980]` @ 44.1 kHz) from a 22,050 Hz
 * input slice (`<= 171,990` samples = ~7.8s):
 * - Upsamples 22k -> 44k directly into the reusable `chunkBuf` (accurate frequencies!).
 * - Runs ONNX on WebGPU FP16 (or WASM fallback).
 * - Anti-alias decimates 44k -> 22k for ONLY the requested stem.
 * - Immediately disposes ALL tensors in `finally`.
 */
async function inferModelFrame22k(
  ortMod: OrtModule,
  session: OrtTypes.InferenceSession,
  chunkBuf44k: Float32Array,
  inLeft22k: Float32Array,
  inRight22k: Float32Array,
  inOffset22k: number,
  frameLen22k: number,
  stem: StemSpec,
  monoMode: boolean
): Promise<{ left: Float32Array; right: Float32Array }> {
  const inputName = session.inputNames[0] || "mix";
  const outputName = session.outputNames[0] || "stems";

  chunkBuf44k.fill(0);
  const copy22k = Math.min(MODEL_SEGMENT_22K, frameLen22k);

  // Fast 2x linear upsample 22,050 Hz -> 44,100 Hz directly into reusable chunkBuf44k
  for (let i = 0; i < copy22k; i++) {
    const idx = inOffset22k + i;
    const nextIdx = i + 1 < copy22k ? idx + 1 : idx;
    const l0 = monoMode
      ? 0.5 * (inLeft22k[idx] + inRight22k[idx])
      : inLeft22k[idx];
    const l1 = monoMode
      ? 0.5 * (inLeft22k[nextIdx] + inRight22k[nextIdx])
      : inLeft22k[nextIdx];
    const r0 = monoMode ? l0 : inRight22k[idx];
    const r1 = monoMode ? l1 : inRight22k[nextIdx];

    const dst = i * 2;
    chunkBuf44k[dst] = l0;
    chunkBuf44k[dst + 1] = 0.5 * (l0 + l1);
    chunkBuf44k[MODEL_SEGMENT_44K + dst] = r0;
    chunkBuf44k[MODEL_SEGMENT_44K + dst + 1] = 0.5 * (r0 + r1);
  }

  const inputTensor = new ortMod.Tensor("float32", chunkBuf44k, [
    1,
    2,
    MODEL_SEGMENT_44K,
  ]);
  activeTensors.push(inputTensor);

  let outputs: Record<string, OrtTypes.Tensor> | null = null;

  try {
    outputs = await session.run({ [inputName]: inputTensor });
    for (const t of Object.values(outputs)) {
      if (t) activeTensors.push(t);
    }

    const stemTensor = outputs[outputName] ?? Object.values(outputs)[0] ?? null;
    if (!stemTensor) {
      throw new Error("Tensor de salida vacío en ONNX");
    }

    const stemData = (await stemTensor.getData()) as Float32Array;
    const dims = stemTensor.dims;
    const numStems = dims.length === 4 ? dims[1] : 4;
    const segStride = 2 * MODEL_SEGMENT_44K;

    const outLeft = new Float32Array(copy22k);
    const outRight = monoMode ? outLeft : new Float32Array(copy22k);

    if (stem.onnxIndex < numStems) {
      const base = stem.onnxIndex * segStride;
      const mergePiano =
        stem.mergePianoIndex !== undefined && stem.mergePianoIndex < numStems
          ? stem.mergePianoIndex * segStride
          : -1;
      const max44 = MODEL_SEGMENT_44K - 1;

      // 3-tap anti-alias decimation 44,100 Hz -> 22,050 Hz: [0.25, 0.5, 0.25]
      for (let i = 0; i < copy22k; i++) {
        const p = i * 2;
        const pm = p > 0 ? p - 1 : 0;
        const pp = p < max44 ? p + 1 : max44;

        let lVal =
          0.25 * stemData[base + pm] +
          0.5 * stemData[base + p] +
          0.25 * stemData[base + pp];
        let rVal =
          0.25 * stemData[base + MODEL_SEGMENT_44K + pm] +
          0.5 * stemData[base + MODEL_SEGMENT_44K + p] +
          0.25 * stemData[base + MODEL_SEGMENT_44K + pp];

        if (mergePiano >= 0) {
          lVal +=
            0.25 * stemData[mergePiano + pm] +
            0.5 * stemData[mergePiano + p] +
            0.25 * stemData[mergePiano + pp];
          rVal +=
            0.25 * stemData[mergePiano + MODEL_SEGMENT_44K + pm] +
            0.5 * stemData[mergePiano + MODEL_SEGMENT_44K + p] +
            0.25 * stemData[mergePiano + MODEL_SEGMENT_44K + pp];
        }

        if (monoMode) {
          outLeft[i] = 0.5 * (lVal + rVal);
        } else {
          outLeft[i] = lVal;
          outRight[i] = rVal;
        }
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
 * Process ONE disk chunk (`validLen` @ 22,050 Hz, e.g. 20s on WebGPU or 8s on WASM)
 * using adaptive sub-windows (`chunkDurationSec`: 20 -> 10 -> 8 -> 5 -> 2s, capped at
 * the model's 7.8s window) with smooth linear overlap crossfade and 50ms GC pauses.
 */
async function inferChunkAdaptive22k(
  ortMod: OrtModule,
  session: OrtTypes.InferenceSession,
  chunkBuf44k: Float32Array,
  inLeft22k: Float32Array,
  inRight22k: Float32Array,
  validLen22k: number,
  stem: StemSpec,
  chunkDurationSec: ChunkDurationSec,
  monoMode: boolean
): Promise<{ left: Float32Array; right: Float32Array }> {
  const maxSubSamples = Math.min(
    MODEL_SEGMENT_22K,
    Math.round(chunkDurationSec * PROCESS_SAMPLE_RATE)
  );

  if (validLen22k <= maxSubSamples) {
    return inferModelFrame22k(
      ortMod,
      session,
      chunkBuf44k,
      inLeft22k,
      inRight22k,
      0,
      validLen22k,
      stem,
      monoMode
    );
  }

  const subOverlap = Math.min(
    MODEL_SUB_OVERLAP_22K,
    Math.floor(maxSubSamples * 0.25)
  );
  const subStride = Math.max(1, maxSubSamples - subOverlap);

  const outLeft = new Float32Array(validLen22k);
  const outRight = monoMode ? outLeft : new Float32Array(validLen22k);

  let subStart = 0;
  let prevEnd = 0;
  let subIndex = 0;

  while (subStart < validLen22k) {
    const subLen = Math.min(maxSubSamples, validLen22k - subStart);
    let subRes: { left: Float32Array; right: Float32Array } | null =
      await inferModelFrame22k(
        ortMod,
        session,
        chunkBuf44k,
        inLeft22k,
        inRight22k,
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
        outLeft[dst] = outLeft[dst] * (1 - alpha) + subRes.left[i] * alpha;
        if (!monoMode) {
          outRight[dst] = outRight[dst] * (1 - alpha) + subRes.right[i] * alpha;
        }
      } else {
        outLeft[dst] = subRes.left[i];
        if (!monoMode) {
          outRight[dst] = subRes.right[i];
        }
      }
    }

    subRes = null;
    prevEnd = subStart + subLen;
    await sleep(GC_PAUSE_MS);

    if (prevEnd >= validLen22k) break;
    subStart += subStride;
    subIndex++;
  }

  return { left: outLeft, right: outRight };
}

/**
 * Assemble ONE finished stem sequentially from 22,050 Hz IndexedDB disk chunks,
 * applying 1s linear crossfade overlap-add and streaming 2x cubic upsample
 * directly into a 44,100 Hz 16-bit Stereo WAV Blob!
 */
async function assembleStemWav44kFrom22kDisk(
  stemId: string,
  numChunks: number,
  totalSamples22k: number,
  outerChunkSamples: number,
  overlapSamples: number,
  refStd: number
): Promise<Blob> {
  const strideSamples = outerChunkSamples - overlapSamples;
  const totalSamples44k = totalSamples22k * 2;
  const header = buildStereoWavHeader(totalSamples44k, EXPORT_SAMPLE_RATE);
  const blobParts: BlobPart[] = [header];

  let prevTailL: Float32Array | null = null;
  let prevTailR: Float32Array | null = null;
  const crossfadeL = new Float32Array(overlapSamples);
  const crossfadeR = new Float32Array(overlapSamples);

  for (let c = 0; c < numChunks; c++) {
    let rec = await loadStemChunkFromDisk(stemId, c);
    if (!rec) {
      const start = c * strideSamples;
      const validLen = Math.min(outerChunkSamples, totalSamples22k - start);
      const zeros = new Float32Array(validLen);
      rec = {
        start,
        validLen,
        left: zeros,
        right: zeros,
        filledWithSilence: true,
      };
    }

    const isFirst = c === 0;
    const isLast = c === numChunks - 1;
    const validLen = rec.validLen;

    if (numChunks === 1) {
      blobParts.push(
        encodeUpsampled2xInterleavedPcm16Slice(
          rec.left,
          rec.right,
          0,
          validLen,
          refStd
        )
      );
    } else if (isFirst) {
      blobParts.push(
        encodeUpsampled2xInterleavedPcm16Slice(
          rec.left,
          rec.right,
          0,
          strideSamples,
          refStd
        )
      );
      prevTailL = rec.left.slice(strideSamples, outerChunkSamples);
      prevTailR = rec.right.slice(strideSamples, outerChunkSamples);
    } else {
      const ovLen = Math.min(
        overlapSamples,
        validLen,
        prevTailL ? prevTailL.length : 0
      );
      if (ovLen > 0 && prevTailL && prevTailR) {
        for (let i = 0; i < ovLen; i++) {
          const alpha = (i + 0.5) / ovLen;
          crossfadeL[i] = prevTailL[i] * (1 - alpha) + rec.left[i] * alpha;
          crossfadeR[i] = prevTailR[i] * (1 - alpha) + rec.right[i] * alpha;
        }
        blobParts.push(
          encodeUpsampled2xInterleavedPcm16Slice(
            crossfadeL,
            crossfadeR,
            0,
            ovLen,
            refStd
          )
        );
      }

      if (isLast) {
        const remLen = validLen - ovLen;
        if (remLen > 0) {
          blobParts.push(
            encodeUpsampled2xInterleavedPcm16Slice(
              rec.left,
              rec.right,
              ovLen,
              remLen,
              refStd
            )
          );
        }
        prevTailL = null;
        prevTailR = null;
      } else {
        const midLen = strideSamples - ovLen;
        if (midLen > 0) {
          blobParts.push(
            encodeUpsampled2xInterleavedPcm16Slice(
              rec.left,
              rec.right,
              ovLen,
              midLen,
              refStd
            )
          );
        }
        prevTailL = rec.left.slice(strideSamples, outerChunkSamples);
        prevTailR = rec.right.slice(strideSamples, outerChunkSamples);
      }
    }

    rec = null;
  }

  const wavBlob = new Blob(blobParts, { type: "audio/wav" });
  blobParts.length = 0;
  return wavBlob;
}

self.onmessage = async (evt: MessageEvent<SeparateWorkerMsg>) => {
  if (evt.data?.type !== "separate") return;

  const {
    filename,
    processSampleRate,
    exportSampleRate,
    totalSamples22k,
    outerChunkSamples,
    overlapSamples,
    numChunks,
    refMean,
    refStd,
    startStemIdx,
    startChunkIdx,
    ortWasmPath,
    baseUrl,
  } = evt.data;

  const strideSamples = outerChunkSamples - overlapSamples;
  let activeBackend: ComputeBackend = evt.data.backend;
  let fellBackToWasm: boolean = Boolean(evt.data.fellBackToWasm);
  let backendNotice: string | undefined = fellBackToWasm
    ? "Tu PC no tiene WebGPU, usando Modo Compatible"
    : undefined;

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

  let chunkBuf44k: Float32Array | null = null;
  let inputChunkRef: Awaited<ReturnType<typeof loadInputChunkFromDisk>> = null;
  let stemChunkRef: { left: Float32Array; right: Float32Array } | null = null;

  try {
    // If resuming right after the last chunk of a stem finished, assemble 44.1k WAV first (no ONNX needed)
    while (
      currentStemIdx < SEQUENTIAL_STEMS.length &&
      currentChunkIdx >= numChunks
    ) {
      const doneStem = SEQUENTIAL_STEMS[currentStemIdx];
      let wavBlob: Blob | null = await assembleStemWav44kFrom22kDisk(
        doneStem.id,
        numChunks,
        totalSamples22k,
        outerChunkSamples,
        overlapSamples,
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
        processSampleRate,
        exportSampleRate,
        totalSamples22k,
        outerChunkSamples,
        overlapSamples,
        numChunks,
        refMean,
        refStd,
        backend: activeBackend,
        fellBackToWasm,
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
        backend: activeBackend,
        fellBackToWasm,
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
      activeBackend,
      firstGlobalChunk,
      totalUnits,
      intentosChunkActual + 1,
      chunkDurationSec,
      chunkMono
    );

    // 1) Initialize WebGPU (FP16) first, with automatic silent fallback to WASM CPU
    const initRes = await createWebGpuOrWasmSession(
      activeBackend,
      ortWasmPath,
      baseUrl,
      maxPercent,
      initialDetail,
      backendNotice
    );
    const ortMod = initRes.ort;
    const session = initRes.session;
    activeBackend = initRes.backend;
    if (initRes.fellBackToWasm) {
      fellBackToWasm = true;
      backendNotice = initRes.backendNotice;
      // When falling back to WASM, cap sub-window to <= 8s
      if (chunkDurationSec > 8) {
        chunkDurationSec = 8;
      }
    }

    const totalSec = totalSamples22k / processSampleRate;
    const sepStartMs = performance.now();
    let sessionProcessedUnits = 0;

    chunkBuf44k = new Float32Array(2 * MODEL_SEGMENT_44K);

    // 2) STRICTLY SEQUENTIAL: 1 stem at a time, 1 chunk at a time
    for (
      let stemIdx = currentStemIdx;
      stemIdx < SEQUENTIAL_STEMS.length;
      stemIdx++
    ) {
      currentStemIdx = stemIdx;
      const stem = SEQUENTIAL_STEMS[stemIdx];

      // Skip entire stem if its finished 44.1k WAV is already saved on disk
      if (await hasStemWavBlobOnDisk(stem.id)) {
        const nextStemIdx = stemIdx + 1;
        maxPercent = mapUnitsToPercent(nextStemIdx * numChunks);
        await saveCheckpointToDisk({
          filename,
          processSampleRate,
          exportSampleRate,
          totalSamples22k,
          outerChunkSamples,
          overlapSamples,
          numChunks,
          refMean,
          refStd,
          backend: activeBackend,
          fellBackToWasm,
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
      if (firstChunk === 0) {
        await clearOutputChunksStore();
      }

      for (let c = firstChunk; c < numChunks; c++) {
        currentChunkIdx = c;
        const chunkKey = `${stemIdx}_${c}`;
        const globalChunkNum = stemIdx * numChunks + c + 1;

        // Skip chunks already saved in IndexedDB
        if (await hasStemChunkOnDisk(stem.id, c)) {
          const completedAfterSkip = stemIdx * numChunks + (c + 1);
          maxPercent = mapUnitsToPercent(completedAfterSkip);
          await saveCheckpointToDisk({
            filename,
            processSampleRate,
            exportSampleRate,
            totalSamples22k,
            outerChunkSamples,
            overlapSamples,
            numChunks,
            refMean,
            refStd,
            backend: activeBackend,
            fellBackToWasm,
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
          (chunkStart + validLen) / processSampleRate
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
            : Math.max(
                5,
                Math.round(remainingUnits * (activeBackend === "webgpu" ? 3 : 10))
              );

        const detailText = buildChunkDetail(
          activeBackend,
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
            activeBackend,
            stemIdx,
            stem.label,
            processedSec,
            totalSec
          ),
          chunkDetail: detailText,
          backend: activeBackend,
          backendNotice,
          etaSeconds: eta,
          downloadingModel: false,
          paused: false,
        });

        stemChunkRef = await inferChunkAdaptive22k(
          ortMod,
          session,
          chunkBuf44k,
          inputChunkRef.left,
          inputChunkRef.right,
          validLen,
          stem,
          chunkDurationSec,
          chunkMono
        );

        await saveStemChunkToDisk(stem.id, c, {
          start: chunkStart,
          validLen,
          left: stemChunkRef.left,
          right: stemChunkRef.right,
        });

        inputChunkRef = null;
        stemChunkRef = null;

        intentosChunkActual = 0;
        ultimoChunkFallido = null;
        chunkMono = false;

        sessionProcessedUnits++;
        const completedAfter = stemIdx * numChunks + (c + 1);
        maxPercent = mapUnitsToPercent(completedAfter);

        await saveCheckpointToDisk({
          filename,
          processSampleRate,
          exportSampleRate,
          totalSamples22k,
          outerChunkSamples,
          overlapSamples,
          numChunks,
          refMean,
          refStd,
          backend: activeBackend,
          fellBackToWasm,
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
            activeBackend,
            stemIdx,
            stem.label,
            processedSec,
            totalSec
          ),
          chunkDetail: detailText,
          backend: activeBackend,
          backendNotice,
          etaSeconds: postEta,
          downloadingModel: false,
          paused: false,
        });
      }

      // Assemble finished 44,100 Hz Stereo WAV from 22,050 Hz disk chunks
      currentChunkIdx = numChunks;
      let wavBlob: Blob | null = await assembleStemWav44kFrom22kDisk(
        stem.id,
        numChunks,
        totalSamples22k,
        outerChunkSamples,
        overlapSamples,
        refStd
      );
      await saveStemWavBlobToDisk(stem.id, wavBlob);
      wavBlob = null;

      await clearOutputChunksStore();
      const nextStemIdx = stemIdx + 1;
      maxPercent = mapUnitsToPercent(nextStemIdx * numChunks);
      await saveCheckpointToDisk({
        filename,
        processSampleRate,
        exportSampleRate,
        totalSamples22k,
        outerChunkSamples,
        overlapSamples,
        numChunks,
        refMean,
        refStd,
        backend: activeBackend,
        fellBackToWasm,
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

    chunkBuf44k = null;
    await releaseSessionSafe();

    self.postMessage({
      type: "done",
      backend: activeBackend,
      fellBackToWasm,
      maxPercent,
      silenceChunks,
    });
  } catch (err) {
    chunkBuf44k = null;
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

    // Real memory cleanup before any retry (1000ms -> dispose -> release -> gc -> 500ms)
    await forceRealMemoryCleanup();

    let nextBackend: ComputeBackend = activeBackend;
    let nextFellBack = fellBackToWasm;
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
      nextDurationSec = halveChunkDuration(chunkDurationSec);
      // If WebGPU failed twice on the same chunk, fall back cleanly to WASM CPU
      if (activeBackend === "webgpu") {
        nextBackend = "wasm";
        nextFellBack = true;
        if (nextDurationSec > 8) nextDurationSec = 8;
      }
      console.error(
        `FALLÓ chunk ${globalChunkNum}, intento 2, error: ${errMsg}, bajando a ${nextDurationSec}s (${nextBackend})`
      );
    } else if (intentosChunkActual === 3) {
      nextDurationSec = halveChunkDuration(chunkDurationSec);
      console.error(
        `FALLÓ chunk ${globalChunkNum}, intento 3, error: ${errMsg}, bajando a ${nextDurationSec}s y recargando modelo limpio`
      );
      await clearCachedModelBuffer(MODEL_CACHE_KEY);
    } else if (intentosChunkActual === 4) {
      nextDurationSec = 2;
      nextMono = true;
      console.error(
        `FALLÓ chunk ${globalChunkNum}, intento 4, error: ${errMsg}, bajando a 2s en modo MONO`
      );
    } else {
      console.error(
        `FALLÓ chunk ${globalChunkNum}, intento ${intentosChunkActual}, error: ${errMsg}, rellenando con silencio y avanzando al siguiente chunk`
      );
      const stemSpec = SEQUENTIAL_STEMS[currentStemIdx];
      if (stemSpec && currentChunkIdx < numChunks) {
        const start = currentChunkIdx * strideSamples;
        const validLen = Math.min(outerChunkSamples, totalSamples22k - start);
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
      nextDurationSec = nextBackend === "webgpu" ? 10 : 5;

      if (stemSpec && nextChunkIdx >= numChunks) {
        try {
          let wavBlob: Blob | null = await assembleStemWav44kFrom22kDisk(
            stemSpec.id,
            numChunks,
            totalSamples22k,
            outerChunkSamples,
            overlapSamples,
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
        maxPercent = mapUnitsToPercent(currentStemIdx * numChunks + nextChunkIdx);
      }
    }

    try {
      await saveCheckpointToDisk({
        filename,
        processSampleRate,
        exportSampleRate,
        totalSamples22k,
        outerChunkSamples,
        overlapSamples,
        numChunks,
        refMean,
        refStd,
        backend: nextBackend,
        fellBackToWasm: nextFellBack,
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
      // ignore
    }

    self.postMessage({
      type: "paused_recover",
      handledByWorker: true,
      backend: nextBackend,
      fellBackToWasm: nextFellBack,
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
