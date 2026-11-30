/**
 * 100% Client-Side Browser Audio Stem Separation Pipeline (`separateInBrowser`):
 * - Pure WebGPU detection:
 *     if (navigator.gpu) { const adapter = await navigator.gpu.requestAdapter(); if (adapter) -> WebGPU }
 * - Forces `executionProviders: ['webgpu']` whenever `adapter != null` (NO JSPI gate,
 *   NO premature timeout, NO fallback to CPU WASM unless `requestAdapter()` returns null).
 * - Quality: Medium (22,050 Hz processing -> 2x cubic upsample to 44,100 Hz WAV export).
 * - Stems: 5 fixed stems sequentially (1 stem x 1 chunk at a time, 1s overlap).
 * - Anti-loop self-healing resume from IndexedDB checkpoints + Wake Lock.
 */

import type {
  DeviceInfo,
  MetronomeData,
  TrackId,
  TrackMeta,
} from "@/types/stemnauta";
import type { StereoAudio } from "@/lib/pitch-stretch";
import { analyzeBeatsAndTempoInBrowser } from "@/lib/browser-metronome";
import {
  decodeWavStereoBlob,
  encodeWavStereoBlob,
  upsampleStereo2x,
} from "@/lib/wav-codec";
import {
  MODEL_APPROX_MB,
  MODEL_CACHE_KEY,
  clearCachedModelBuffer,
  isModelCachedInBrowser,
} from "@/lib/model-cache";
import { acquireScreenWakeLock } from "@/lib/wake-lock";
import {
  type ChunkDurationSec,
  type ComputeBackend,
  type SequentialCheckpoint,
  clearAllSequentialWork,
  loadCheckpointFromDisk,
  loadStemWavBlobFromDisk,
  saveCheckpointToDisk,
  saveInputChunkToDisk,
  saveStemChunkToDisk,
  saveStemWavBlobToDisk,
} from "@/lib/sequential-storage";

export const PROCESS_SAMPLE_RATE = 22050;
export const TARGET_SAMPLE_RATE = 44100;

const OVERLAP_SEC = 1;
const OVERLAP_SAMPLES_22K = OVERLAP_SEC * PROCESS_SAMPLE_RATE; // 22,050 samples (1.0s)

const STEM_IDS: readonly Exclude<TrackId, "click">[] = [
  "vocals",
  "drums",
  "bass",
  "guitar",
  "other",
];

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function halveChunkDuration(sec: ChunkDurationSec): ChunkDurationSec {
  if (sec === 20) return 10;
  if (sec === 10 || sec === 8) return 5;
  return 2;
}

function buildChunkDetail(
  backend: ComputeBackend,
  adapterName: string | null,
  globalChunk: number,
  totalChunks: number,
  attemptNum: number,
  durationSec: ChunkDurationSec,
  mono: boolean
): string {
  const engineTag =
    backend === "webgpu"
      ? adapterName
        ? `WebGPU (${adapterName})`
        : "WebGPU FP16"
      : "Modo Compatible (CPU)";
  const modeSuffix = mono ? " (MONO)" : "";
  return `${engineTag} • Chunk ${globalChunk}/${totalChunks} - Intento ${Math.min(5, Math.max(1, attemptNum))}/5 - Tamaño actual: ${durationSec} seg${modeSuffix} - Si falla 5 veces, se salta ese pedacito y sigue`;
}

interface GPUAdapterInfoLike {
  description?: string;
  device?: string;
  vendor?: string;
  architecture?: string;
}

interface GPUAdapterLike {
  info?: GPUAdapterInfoLike;
  requestAdapterInfo?: () => Promise<GPUAdapterInfoLike>;
}

interface NavigatorGpuLike {
  gpu?: {
    requestAdapter: () => Promise<GPUAdapterLike | null>;
  };
}

async function readAdapterName(adapter: GPUAdapterLike): Promise<string> {
  try {
    const info = adapter.info ?? (await adapter.requestAdapterInfo?.());
    if (info) {
      const desc = typeof info.description === "string" ? info.description.trim() : "";
      if (desc) return desc;
      const dev = typeof info.device === "string" ? info.device.trim() : "";
      const vendor = typeof info.vendor === "string" ? info.vendor.trim() : "";
      const arch = typeof info.architecture === "string" ? info.architecture.trim() : "";
      const combined = [vendor, dev || arch].filter(Boolean).join(" ").trim();
      if (combined) return combined;
    }
  } catch {
    // ignore
  }
  return "GPU WebGPU";
}

/**
 * Pure WebGPU check — NO other check, NO JSPI gate, NO timeout:
 *   if (navigator.gpu) { const adapter = await navigator.gpu.requestAdapter(); if (adapter) ... }
 */
async function detectWebGpuAdapter(): Promise<{
  available: boolean;
  adapterName: string | null;
}> {
  if (typeof navigator !== "undefined") {
    const nav = navigator as unknown as NavigatorGpuLike;
    if (nav.gpu) {
      const adapter = await nav.gpu.requestAdapter();
      if (adapter) {
        const adapterName = await readAdapterName(adapter);
        return { available: true, adapterName };
      }
    }
  }
  return { available: false, adapterName: null };
}

export interface BrowserCapabilities {
  wasmSupported: boolean;
  webgpuSupported: boolean;
  adapterName: string | null;
  multithreadingSupported: boolean;
  isMobile: boolean;
  cpuCores: number;
  modelCached: boolean;
  approxModelMb: number;
  deviceInfo: DeviceInfo;
}

export interface SeparationProgressEvent {
  phase: "decoding" | "downloading" | "initializing" | "separating" | "metronome";
  percent: number;
  message: string;
  chunkDetail?: string;
  backend?: ComputeBackend;
  adapterName?: string | null;
  backendNotice?: string | null;
  errorDetail?: string | null;
  etaSeconds: number | null;
  downloadingModel: boolean;
  paused?: boolean;
}

export interface BrowserSeparationResult {
  filename: string;
  duration: number;
  sampleRate: number;
  waveform: number[];
  tracks: TrackMeta[];
  stems: Record<Exclude<TrackId, "click">, StereoAudio>;
  stemWavBlobs: Record<Exclude<TrackId, "click">, Blob>;
  mixStereo: StereoAudio;
  metronomeStandard: MetronomeData;
  elapsedSeconds: number;
  device: DeviceInfo;
}

export async function checkBrowserCapabilities(): Promise<BrowserCapabilities> {
  const wasmSupported = typeof WebAssembly === "object";
  const gpu = await detectWebGpuAdapter();
  const isMobile =
    typeof navigator !== "undefined" &&
    /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent);
  const cpuCores =
    typeof navigator !== "undefined" ? navigator.hardwareConcurrency || 4 : 4;
  const modelCached = await isModelCachedInBrowser();

  const deviceInfo: DeviceInfo = gpu.available
    ? {
        device: "webgpu",
        label: gpu.adapterName
          ? `WebGPU detectado - Usando tu GPU (${gpu.adapterName})`
          : "WebGPU detectado - Usando tu GPU",
        is_gpu: true,
      }
    : {
        device: "cpu",
        label: "Modo Compatible (CPU)",
        is_gpu: false,
      };

  return {
    wasmSupported,
    webgpuSupported: gpu.available,
    adapterName: gpu.adapterName,
    multithreadingSupported: false,
    isMobile,
    cpuCores,
    modelCached,
    approxModelMb: MODEL_APPROX_MB,
    deviceInfo,
  };
}

/** Decode MP3/WAV/FLAC/M4A directly to 22,050 Hz stereo (Calidad Media). */
export async function decodeAudioFileToStereo22k(
  file: File
): Promise<StereoAudio> {
  const arrayBuffer = await file.arrayBuffer();
  const AudioCtx =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext: typeof AudioContext })
      .webkitAudioContext;

  const ctx = new AudioCtx();
  let decoded: AudioBuffer;
  try {
    decoded = await ctx.decodeAudioData(arrayBuffer);
  } catch {
    await ctx.close().catch(() => {});
    throw new Error(
      "No se pudo decodificar este archivo de audio en el navegador. Probá con MP3, WAV, FLAC o M4A válido."
    );
  } finally {
    await ctx.close().catch(() => {});
  }

  let workingBuffer = decoded;

  if (
    decoded.sampleRate !== PROCESS_SAMPLE_RATE ||
    decoded.numberOfChannels !== 2
  ) {
    const targetFrames = Math.max(
      1,
      Math.round(decoded.duration * PROCESS_SAMPLE_RATE)
    );
    const offline = new OfflineAudioContext(
      2,
      targetFrames,
      PROCESS_SAMPLE_RATE
    );
    const src = offline.createBufferSource();
    src.buffer = decoded;
    src.connect(offline.destination);
    src.start(0);
    workingBuffer = await offline.startRendering();
  }

  const left = new Float32Array(workingBuffer.getChannelData(0));
  const right =
    workingBuffer.numberOfChannels >= 2
      ? new Float32Array(workingBuffer.getChannelData(1))
      : new Float32Array(left);

  return { left, right, sampleRate: PROCESS_SAMPLE_RATE };
}

function computeWaveformPeaks(audio: StereoAudio, numBars = 180): number[] {
  const total = audio.left.length;
  if (total === 0) return new Array(numBars).fill(0);
  const chunk = Math.max(1, Math.floor(total / numBars));
  const peaks: number[] = [];
  let maxPeak = 0;

  for (let i = 0; i < numBars; i++) {
    const start = i * chunk;
    const end = i === numBars - 1 ? total : Math.min(total, (i + 1) * chunk);
    let p = 0;
    for (let j = start; j < end; j += 2) {
      const v = 0.5 * (Math.abs(audio.left[j]) + Math.abs(audio.right[j]));
      if (v > p) p = v;
    }
    peaks.push(p);
    if (p > maxPeak) maxPeak = p;
  }

  if (maxPeak > 1e-6) {
    return peaks.map((p) => Math.round((p / maxPeak) * 10000) / 10000);
  }
  return peaks;
}

type WorkerAttemptOutcome =
  | {
      status: "done";
      backend: ComputeBackend;
      adapterName: string | null;
      fellBackToWasm: boolean;
      maxPercent: number;
    }
  | {
      status: "paused_recover";
      handledByWorker: boolean;
      backend?: ComputeBackend;
      adapterName?: string | null;
      webgpuFailed?: boolean;
      fellBackToWasm?: boolean;
      backendNotice?: string | null;
      errorDetail?: string | null;
      stemIdx?: number;
      chunkIdx?: number;
      chunkDurationSec?: ChunkDurationSec;
      chunkMono?: boolean;
      intentosChunkActual?: number;
      ultimoChunkFallido?: string | null;
      silenceChunks?: number;
      filledSilence?: boolean;
      maxPercent?: number;
      errorMessage?: string;
    };

export async function separateInBrowser(
  file: File,
  options: {
    onProgress?: (evt: SeparationProgressEvent) => void;
    signal?: AbortSignal;
  } = {}
): Promise<BrowserSeparationResult> {
  const { onProgress, signal } = options;

  if (typeof WebAssembly !== "object") {
    throw new Error(
      "Tu navegador no soporta WebAssembly (WASM). Actualizá Chrome, Edge, Firefox o Safari para usar StemNauta."
    );
  }

  if (signal?.aborted) {
    throw new DOMException("Separación cancelada por el usuario.", "AbortError");
  }

  const wakeLock = await acquireScreenWakeLock();

  // EXACT CHECK: navigator.gpu + await navigator.gpu.requestAdapter()
  const gpuCaps = await detectWebGpuAdapter();
  const initialBackend: ComputeBackend = gpuCaps.available ? "webgpu" : "wasm";
  const initialAdapterName: string | null = gpuCaps.adapterName;
  const initialFellBack = !gpuCaps.available;
  const initialNotice = initialFellBack
    ? "Tu PC no tiene WebGPU, usando Modo Compatible"
    : undefined;

  // WebGPU uses 20s chunks; WASM uses 8s chunks (1s overlap in both)
  const initialChunkSec: ChunkDurationSec = initialBackend === "webgpu" ? 20 : 8;
  const outerChunkSamples = initialChunkSec * PROCESS_SAMPLE_RATE;
  const strideSamples = outerChunkSamples - OVERLAP_SAMPLES_22K;

  let monotonicPercent = 2;
  const emitProgress = (evt: SeparationProgressEvent) => {
    monotonicPercent = Math.max(
      monotonicPercent,
      Math.max(1, Math.min(100, Math.round(evt.percent)))
    );
    onProgress?.({
      ...evt,
      percent: monotonicPercent,
    });
  };

  try {
    const totalStartMs = performance.now();

    emitProgress({
      phase: "decoding",
      percent: 2,
      message:
        initialBackend === "webgpu"
          ? `WebGPU detectado - Usando tu GPU (${initialAdapterName ?? "GPU"}) - Preparando audio en Calidad Media (22050Hz)...`
          : "Modo Compatible (CPU) - Más lento - Preparando audio en Calidad Media (22050Hz)...",
      backend: initialBackend,
      adapterName: initialAdapterName,
      backendNotice: initialNotice,
      etaSeconds: null,
      downloadingModel: false,
      paused: false,
    });

    let decodedMix22k: StereoAudio | null = await decodeAudioFileToStereo22k(file);
    const totalSamples22k = decodedMix22k.left.length;
    const duration = totalSamples22k / PROCESS_SAMPLE_RATE;

    if (signal?.aborted) {
      decodedMix22k = null;
      throw new DOMException("Separación cancelada por el usuario.", "AbortError");
    }

    const waveform = computeWaveformPeaks(decodedMix22k, 180);

    let sum = 0;
    for (let i = 0; i < totalSamples22k; i++) {
      sum += 0.5 * (decodedMix22k.left[i] + decodedMix22k.right[i]);
    }
    const refMean = sum / Math.max(1, totalSamples22k);
    let varSum = 0;
    for (let i = 0; i < totalSamples22k; i++) {
      const d = 0.5 * (decodedMix22k.left[i] + decodedMix22k.right[i]) - refMean;
      varSum += d * d;
    }
    const refStd = Math.sqrt(varSum / Math.max(1, totalSamples22k)) + 1e-8;

    await clearAllSequentialWork();

    let mixWavBlob: Blob | null = encodeWavStereoBlob(decodedMix22k);
    await saveStemWavBlobToDisk("mix22k", mixWavBlob);
    mixWavBlob = null;

    const numChunks =
      totalSamples22k <= outerChunkSamples
        ? 1
        : Math.ceil((totalSamples22k - outerChunkSamples) / strideSamples) + 1;

    for (let c = 0; c < numChunks; c++) {
      if (signal?.aborted) {
        decodedMix22k = null;
        await clearAllSequentialWork();
        throw new DOMException(
          "Separación cancelada por el usuario.",
          "AbortError"
        );
      }

      const start = c * strideSamples;
      const validLen = Math.min(outerChunkSamples, totalSamples22k - start);
      const chunkL = new Float32Array(validLen);
      const chunkR = new Float32Array(validLen);
      for (let i = 0; i < validLen; i++) {
        chunkL[i] = (decodedMix22k.left[start + i] - refMean) / refStd;
        chunkR[i] = (decodedMix22k.right[start + i] - refMean) / refStd;
      }

      await saveInputChunkToDisk(c, {
        start,
        validLen,
        left: chunkL,
        right: chunkR,
      });

      if (c % 4 === 3) {
        await sleep(0);
      }
    }

    decodedMix22k = null;

    const totalUnits = STEM_IDS.length * numChunks;
    const mapUnitsToPercent = (units: number): number => {
      const frac = Math.min(1, units / Math.max(1, totalUnits));
      return Math.min(97, Math.max(monotonicPercent, Math.round(20 + frac * 77)));
    };

    const initialCheckpoint: SequentialCheckpoint = {
      filename: file.name,
      processSampleRate: PROCESS_SAMPLE_RATE,
      exportSampleRate: TARGET_SAMPLE_RATE,
      totalSamples22k,
      outerChunkSamples,
      overlapSamples: OVERLAP_SAMPLES_22K,
      numChunks,
      refMean,
      refStd,
      backend: initialBackend,
      adapterName: initialAdapterName,
      webgpuFailed: initialFellBack,
      fellBackToWasm: initialFellBack,
      backendNotice: initialNotice ?? null,
      errorDetail: null,
      stemIdx: 0,
      chunkIdx: 0,
      chunkDurationSec: initialChunkSec,
      chunkMono: false,
      intentosChunkActual: 0,
      ultimoChunkFallido: null,
      silenceChunks: 0,
      maxPercent: monotonicPercent,
      updatedAt: Date.now(),
    };
    await saveCheckpointToDisk(initialCheckpoint);
    await sleep(50);

    const baseUrl = new URL("./", window.location.href).href;
    const ortWasmPath = new URL("./ort/", baseUrl).href;

    let finalBackend: ComputeBackend = initialBackend;
    let finalAdapterName: string | null = initialAdapterName;

    while (true) {
      if (signal?.aborted) {
        await clearAllSequentialWork();
        throw new DOMException(
          "Separación cancelada por el usuario.",
          "AbortError"
        );
      }

      const cp = (await loadCheckpointFromDisk()) ?? initialCheckpoint;
      finalBackend = cp.backend;
      finalAdapterName = cp.adapterName;
      if (cp.stemIdx >= STEM_IDS.length) {
        break;
      }

      const outcome = await new Promise<WorkerAttemptOutcome>((resolve, reject) => {
        const worker = new Worker(
          new URL("../workers/demucs.worker.ts", import.meta.url),
          { type: "module" }
        );
        let settled = false;

        const finish = (cb: () => void) => {
          if (settled) return;
          settled = true;
          signal?.removeEventListener("abort", onAbort);
          worker.terminate();
          cb();
        };

        const onAbort = () => {
          finish(() => {
            void clearAllSequentialWork();
            reject(
              new DOMException(
                "Separación cancelada por el usuario.",
                "AbortError"
              )
            );
          });
        };

        if (signal) {
          if (signal.aborted) {
            onAbort();
            return;
          }
          signal.addEventListener("abort", onAbort, { once: true });
        }

        worker.onmessage = (evt: MessageEvent) => {
          const data = evt.data;
          if (!data) return;

          if (data.type === "progress") {
            if (data.backend) finalBackend = data.backend;
            if (data.adapterName !== undefined) finalAdapterName = data.adapterName;
            emitProgress({
              phase: data.phase,
              percent: data.percent,
              message: data.message,
              chunkDetail: data.chunkDetail,
              backend: data.backend ?? finalBackend,
              adapterName: data.adapterName ?? finalAdapterName,
              backendNotice: data.backendNotice,
              errorDetail: data.errorDetail,
              etaSeconds: data.etaSeconds,
              downloadingModel: Boolean(data.downloadingModel),
              paused: Boolean(data.paused),
            });
          } else if (data.type === "done") {
            finish(() =>
              resolve({
                status: "done",
                backend: data.backend ?? finalBackend,
                adapterName: data.adapterName ?? finalAdapterName,
                fellBackToWasm: Boolean(data.fellBackToWasm),
                maxPercent: data.maxPercent ?? monotonicPercent,
              })
            );
          } else if (data.type === "paused_recover") {
            finish(() =>
              resolve({
                status: "paused_recover",
                handledByWorker: Boolean(data.handledByWorker),
                backend: data.backend,
                adapterName: data.adapterName,
                webgpuFailed: data.webgpuFailed,
                fellBackToWasm: data.fellBackToWasm,
                backendNotice: data.backendNotice,
                errorDetail: data.errorDetail,
                stemIdx: data.stemIdx,
                chunkIdx: data.chunkIdx,
                chunkDurationSec: data.chunkDurationSec,
                chunkMono: data.chunkMono,
                intentosChunkActual: data.intentosChunkActual,
                ultimoChunkFallido: data.ultimoChunkFallido,
                silenceChunks: data.silenceChunks,
                filledSilence: Boolean(data.filledSilence),
                maxPercent: data.maxPercent,
                errorMessage: data.errorMessage,
              })
            );
          }
        };

        worker.onerror = (evt) => {
          evt.preventDefault?.();
          const errMsg = evt.message || "Worker crash / Out of Memory";
          finish(() =>
            resolve({
              status: "paused_recover",
              handledByWorker: false,
              errorMessage: errMsg,
            })
          );
        };

        worker.onmessageerror = () => {
          finish(() =>
            resolve({
              status: "paused_recover",
              handledByWorker: false,
              errorMessage: "Worker messageerror",
            })
          );
        };

        worker.postMessage({
          type: "separate",
          filename: cp.filename,
          processSampleRate: cp.processSampleRate,
          exportSampleRate: cp.exportSampleRate,
          totalSamples22k: cp.totalSamples22k,
          outerChunkSamples: cp.outerChunkSamples,
          overlapSamples: cp.overlapSamples,
          numChunks: cp.numChunks,
          refMean: cp.refMean,
          refStd: cp.refStd,
          backend: cp.backend,
          adapterName: cp.adapterName,
          webgpuFailed: cp.webgpuFailed,
          fellBackToWasm: cp.fellBackToWasm,
          backendNotice: cp.backendNotice,
          errorDetail: cp.errorDetail,
          startStemIdx: cp.stemIdx,
          startChunkIdx: cp.chunkIdx,
          chunkDurationSec: cp.chunkDurationSec,
          chunkMono: cp.chunkMono,
          intentosChunkActual: cp.intentosChunkActual,
          ultimoChunkFallido: cp.ultimoChunkFallido,
          silenceChunks: cp.silenceChunks,
          initialMaxPercent: Math.max(monotonicPercent, cp.maxPercent),
          ortWasmPath,
          baseUrl,
        });
      });

      if (outcome.status === "done") {
        finalBackend = outcome.backend;
        finalAdapterName = outcome.adapterName;
        break;
      }

      let activeCp = (await loadCheckpointFromDisk()) ?? cp;

      if (!outcome.handledByWorker) {
        await sleep(1000);
        try {
          (globalThis as unknown as { gc?: () => void }).gc?.();
        } catch {
          // ignore
        }
        await sleep(500);

        const errMsg = outcome.errorMessage || "Out of Memory";
        const chunkKey = `${activeCp.stemIdx}_${activeCp.chunkIdx}`;
        const globalChunkNum = Math.min(
          totalUnits,
          activeCp.stemIdx * numChunks + activeCp.chunkIdx + 1
        );

        let nextIntentos =
          activeCp.ultimoChunkFallido === chunkKey
            ? activeCp.intentosChunkActual + 1
            : 1;
        let nextUltimo: string | null = chunkKey;
        let nextBackend: ComputeBackend = activeCp.backend;
        let nextAdapterName: string | null = activeCp.adapterName;
        let nextWebgpuFailed = activeCp.webgpuFailed;
        let nextFellBack = activeCp.fellBackToWasm;
        let nextNotice: string | null = activeCp.backendNotice;
        let nextErrorDetail: string | null = errMsg;
        let nextDuration: ChunkDurationSec = activeCp.chunkDurationSec;
        let nextMono = activeCp.chunkMono;
        let nextChunkIdx = activeCp.chunkIdx;
        let nextSilence = activeCp.silenceChunks;
        let nextMaxPct = Math.max(monotonicPercent, activeCp.maxPercent);

        // Max 1 retry with WebGPU -> immediately switch permanently to WASM!
        if (activeCp.backend === "webgpu" && nextIntentos >= 2) {
          nextBackend = "wasm";
          nextAdapterName = null;
          nextWebgpuFailed = true;
          nextFellBack = true;
          nextNotice =
            "WebGPU no soporta este modelo, usando WASM estable (más lento pero funciona)";
          nextDuration = Math.min(8, activeCp.chunkDurationSec) as ChunkDurationSec;
          nextIntentos = 0;
          nextUltimo = null;
          console.error(
            `FALLÓ chunk ${globalChunkNum} en WebGPU (${errMsg}) -> cambiando a WASM estable sin loop`
          );
        } else if (nextIntentos === 1) {
          console.error(
            `FALLÓ chunk ${globalChunkNum}, intento 1, error: ${errMsg}, esperando 3s y liberando memoria`
          );
        } else if (nextIntentos === 2) {
          nextDuration = halveChunkDuration(activeCp.chunkDurationSec);
          console.error(
            `FALLÓ chunk ${globalChunkNum}, intento 2, error: ${errMsg}, bajando a ${nextDuration}s (${nextBackend})`
          );
        } else if (nextIntentos === 3) {
          nextDuration = halveChunkDuration(activeCp.chunkDurationSec);
          console.error(
            `FALLÓ chunk ${globalChunkNum}, intento 3, error: ${errMsg}, bajando a ${nextDuration}s y recargando modelo limpio`
          );
          await clearCachedModelBuffer(MODEL_CACHE_KEY);
        } else if (nextIntentos === 4) {
          nextDuration = 2;
          nextMono = true;
          console.error(
            `FALLÓ chunk ${globalChunkNum}, intento 4, error: ${errMsg}, bajando a 2s en modo MONO`
          );
        } else {
          console.error(
            `FALLÓ chunk ${globalChunkNum}, intento ${nextIntentos}, error: ${errMsg}, rellenando con silencio y avanzando al siguiente chunk`
          );
          const stemId = STEM_IDS[activeCp.stemIdx];
          if (stemId && activeCp.chunkIdx < numChunks) {
            const start = activeCp.chunkIdx * strideSamples;
            const validLen = Math.min(
              outerChunkSamples,
              totalSamples22k - start
            );
            const silence = new Float32Array(validLen);
            await saveStemChunkToDisk(stemId, activeCp.chunkIdx, {
              start,
              validLen,
              left: silence,
              right: silence,
              filledWithSilence: true,
              note: "chunk con error, rellenado con silencio",
            });
          }
          nextSilence += 1;
          nextChunkIdx = activeCp.chunkIdx + 1;
          nextIntentos = 0;
          nextUltimo = null;
          nextMono = false;
          nextDuration = nextBackend === "webgpu" ? 10 : 5;
          nextMaxPct = mapUnitsToPercent(
            activeCp.stemIdx * numChunks + nextChunkIdx
          );
        }

        activeCp = {
          ...activeCp,
          backend: nextBackend,
          adapterName: nextAdapterName,
          webgpuFailed: nextWebgpuFailed,
          fellBackToWasm: nextFellBack,
          backendNotice: nextNotice,
          errorDetail: nextErrorDetail,
          chunkIdx: nextChunkIdx,
          chunkDurationSec: nextDuration,
          chunkMono: nextMono,
          intentosChunkActual: nextIntentos,
          ultimoChunkFallido: nextUltimo,
          silenceChunks: nextSilence,
          maxPercent: nextMaxPct,
          updatedAt: Date.now(),
        };
        await saveCheckpointToDisk(activeCp);
      } else {
        activeCp = {
          ...activeCp,
          backend: outcome.backend ?? activeCp.backend,
          adapterName:
            outcome.adapterName !== undefined
              ? outcome.adapterName
              : activeCp.adapterName,
          webgpuFailed:
            outcome.webgpuFailed !== undefined
              ? outcome.webgpuFailed
              : activeCp.webgpuFailed,
          fellBackToWasm:
            outcome.fellBackToWasm !== undefined
              ? outcome.fellBackToWasm
              : activeCp.fellBackToWasm,
          backendNotice:
            outcome.backendNotice !== undefined
              ? outcome.backendNotice
              : activeCp.backendNotice,
          errorDetail:
            outcome.errorDetail !== undefined
              ? outcome.errorDetail
              : outcome.errorMessage ?? activeCp.errorDetail,
          stemIdx: outcome.stemIdx ?? activeCp.stemIdx,
          chunkIdx: outcome.chunkIdx ?? activeCp.chunkIdx,
          chunkDurationSec:
            outcome.chunkDurationSec ?? activeCp.chunkDurationSec,
          chunkMono: outcome.chunkMono ?? activeCp.chunkMono,
          intentosChunkActual:
            outcome.intentosChunkActual ?? activeCp.intentosChunkActual,
          ultimoChunkFallido:
            outcome.ultimoChunkFallido !== undefined
              ? outcome.ultimoChunkFallido
              : activeCp.ultimoChunkFallido,
          silenceChunks: outcome.silenceChunks ?? activeCp.silenceChunks,
          maxPercent: Math.max(
            monotonicPercent,
            outcome.maxPercent ?? activeCp.maxPercent
          ),
          updatedAt: Date.now(),
        };
        await saveCheckpointToDisk(activeCp);
      }

      finalBackend = activeCp.backend;
      finalAdapterName = activeCp.adapterName;
      monotonicPercent = Math.max(monotonicPercent, activeCp.maxPercent);
      const activeNotice =
        activeCp.backendNotice ??
        (activeCp.fellBackToWasm
          ? "WebGPU no soporta este modelo, usando WASM estable (más lento pero funciona)"
          : null);
      const activeErrorDetail = activeCp.errorDetail ?? outcome.errorMessage ?? null;

      const nextGlobalChunk = Math.min(
        totalUnits,
        activeCp.stemIdx * numChunks + activeCp.chunkIdx + 1
      );
      const nextChunkDetail = buildChunkDetail(
        activeCp.backend,
        activeCp.adapterName,
        nextGlobalChunk,
        totalUnits,
        activeCp.intentosChunkActual + 1,
        activeCp.chunkDurationSec,
        activeCp.chunkMono
      );

      // If we just switched from WebGPU to WASM, jump immediately into WASM without 3s loop delay
      const justSwitchedToWasm = !cp.webgpuFailed && activeCp.webgpuFailed;
      if (justSwitchedToWasm) {
        emitProgress({
          phase: "separating",
          percent: monotonicPercent,
          message:
            activeNotice ??
            "WebGPU no soporta este modelo, usando WASM estable (más lento pero funciona)",
          chunkDetail: nextChunkDetail,
          backend: activeCp.backend,
          adapterName: activeCp.adapterName,
          backendNotice: activeNotice,
          errorDetail: activeErrorDetail,
          etaSeconds: null,
          downloadingModel: false,
          paused: false,
        });
        await sleep(300);
        continue;
      }

      if (
        outcome.filledSilence ||
        (!outcome.handledByWorker && activeCp.intentosChunkActual === 0)
      ) {
        emitProgress({
          phase: "separating",
          percent: monotonicPercent,
          message:
            "Chunk rellenado con silencio para no trabar la canción. Continuando con el siguiente chunk...",
          chunkDetail: nextChunkDetail,
          backend: activeCp.backend,
          adapterName: activeCp.adapterName,
          backendNotice: activeNotice,
          errorDetail: activeErrorDetail,
          etaSeconds: null,
          downloadingModel: false,
          paused: false,
        });
        await sleep(500);
        continue;
      }

      const countdownMessages = [
        "Pausado un momento... Reanudando solo en 3... 2... 1...",
        "Pausado un momento... Reanudando solo en 2... 1...",
        "Pausado un momento... Reanudando solo en 1...",
      ];

      for (let sec = 0; sec < countdownMessages.length; sec++) {
        if (signal?.aborted) {
          await clearAllSequentialWork();
          throw new DOMException(
            "Separación cancelada por el usuario.",
            "AbortError"
          );
        }
        emitProgress({
          phase: "separating",
          percent: monotonicPercent,
          message: countdownMessages[sec],
          chunkDetail: nextChunkDetail,
          backend: activeCp.backend,
          adapterName: activeCp.adapterName,
          backendNotice: activeNotice,
          errorDetail: activeErrorDetail,
          etaSeconds: null,
          downloadingModel: false,
          paused: true,
        });
        await sleep(1000);
      }
    }

    if (signal?.aborted) {
      await clearAllSequentialWork();
      throw new DOMException("Separación cancelada por el usuario.", "AbortError");
    }

    await sleep(50);

    emitProgress({
      phase: "metronome",
      percent: 98,
      message:
        "Finalizando las 5 pistas en 44.1 kHz y analizando metrónomo inteligente...",
      backend: finalBackend,
      adapterName: finalAdapterName,
      etaSeconds: 2,
      downloadingModel: false,
      paused: false,
    });

    const stems = {} as Record<Exclude<TrackId, "click">, StereoAudio>;
    const stemWavBlobs = {} as Record<Exclude<TrackId, "click">, Blob>;

    for (const id of STEM_IDS) {
      const wavBlob = await loadStemWavBlobFromDisk(id);
      if (!wavBlob) {
        throw new Error(`No se encontró la pista WAV final para ${id}.`);
      }
      stemWavBlobs[id] = wavBlob;
      stems[id] = await decodeWavStereoBlob(wavBlob);
      await sleep(15);
    }

    const savedMixBlob = await loadStemWavBlobFromDisk("mix22k");
    if (!savedMixBlob) {
      throw new Error("No se encontró la mezcla original en disco.");
    }
    const mix22k = await decodeWavStereoBlob(savedMixBlob);
    const mixStereo = upsampleStereo2x(mix22k);

    const metronomeStandard = analyzeBeatsAndTempoInBrowser(
      mixStereo,
      stems.drums,
      stems.bass,
      false
    );

    await clearAllSequentialWork();

    emitProgress({
      phase: "metronome",
      percent: 100,
      message: "¡Listo! Descargar ZIP con las 5 pistas.",
      backend: finalBackend,
      adapterName: finalAdapterName,
      etaSeconds: 0,
      downloadingModel: false,
      paused: false,
    });

    const tracks: TrackMeta[] = [
      { id: "vocals", label: "Voz", subtitle: "voz.wav", export_name: "voz", is_click: false },
      { id: "drums", label: "Batería", subtitle: "bateria.wav", export_name: "bateria", is_click: false },
      { id: "bass", label: "Bajo", subtitle: "bajo.wav", export_name: "bajo", is_click: false },
      { id: "guitar", label: "Guitarra", subtitle: "guitarra.wav", export_name: "guitarra", is_click: false },
      { id: "other", label: "Otros", subtitle: "Piano, sintes, FX", export_name: "otros", is_click: false },
      { id: "click", label: "Click", subtitle: "Metrónomo", export_name: "click_metronomo", is_click: true },
    ];

    const totalElapsed =
      Math.round(((performance.now() - totalStartMs) / 1000) * 10) / 10;

    return {
      filename: file.name,
      duration,
      sampleRate: TARGET_SAMPLE_RATE,
      waveform,
      tracks,
      stems,
      stemWavBlobs,
      mixStereo,
      metronomeStandard,
      elapsedSeconds: totalElapsed,
      device:
        finalBackend === "webgpu"
          ? {
              device: "webgpu",
              label: finalAdapterName
                ? `WebGPU detectado - Usando tu GPU (${finalAdapterName})`
                : "WebGPU detectado - Usando tu GPU",
              is_gpu: true,
              elapsed_seconds: totalElapsed,
            }
          : {
              device: "cpu",
              label: "Modo Compatible (CPU)",
              is_gpu: false,
              elapsed_seconds: totalElapsed,
            },
    };
  } finally {
    await wakeLock.release();
  }
}
