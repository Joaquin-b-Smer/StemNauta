/**
 * 100% Client-Side Browser Audio Stem Separation Pipeline (`separateInBrowser`)
 * running in STRICTLY SEQUENTIAL ULTRA-LOW-RAM MODE ("TODO DE A UNO").
 *
 * - Decodes MP3, WAV, FLAC, M4A using Web Audio API -> 44,100 Hz stereo Float32.
 * - Writes normalized ~7.8s chunks (1s overlap) sequentially to IndexedDB and
 *   releases full-song PCM from main-thread RAM BEFORE starting the ONNX Worker.
 * - Executes Demucs ONNX in a single-threaded Web Worker (1 stem at a time,
 *   1 chunk at a time, IndexedDB-backed, 50ms GC pause per chunk, 5s auto-retry).
 * - After the Worker finishes and releases its WASM heap, loads each finished
 *   WAV Blob sequentially from IndexedDB and runs the browser Smart Metronome.
 */

import type {
  DeviceInfo,
  MetronomeData,
  TrackId,
  TrackMeta,
} from "@/types/stemnauta";
import type { StereoAudio } from "@/lib/pitch-stretch";
import { analyzeBeatsAndTempoInBrowser } from "@/lib/browser-metronome";
import { decodeWavStereoBlob, encodeWavStereoBlob } from "@/lib/wav-codec";
import { isModelCachedInBrowser, MODEL_APPROX_MB } from "@/lib/model-cache";
import {
  clearAllSequentialWork,
  clearInputChunksStore,
  clearOutputChunksStore,
  loadStemWavBlobFromDisk,
  saveInputChunkToDisk,
  saveStemWavBlobToDisk,
} from "@/lib/sequential-storage";

export const TARGET_SAMPLE_RATE = 44100;
const SEGMENT_SAMPLES = 343980; // Exact HTDemucs ~7.8s segment @ 44.1 kHz
const OVERLAP_SAMPLES = 44100; // 1.0s overlap
const STRIDE_SAMPLES = SEGMENT_SAMPLES - OVERLAP_SAMPLES; // 299,880 samples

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

export interface BrowserCapabilities {
  wasmSupported: boolean;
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
  etaSeconds: number | null;
  downloadingModel: boolean;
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
  const multithreadingSupported = false; // Intentionally 1-thread sequential mode for low RAM
  const isMobile =
    typeof navigator !== "undefined" &&
    /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent);
  const cpuCores =
    typeof navigator !== "undefined" ? navigator.hardwareConcurrency || 4 : 4;
  const modelCached = await isModelCachedInBrowser();

  const deviceInfo: DeviceInfo = {
    device: "cpu",
    label: "Modo Secuencial WASM (1 hilo)",
    is_gpu: false,
  };

  return {
    wasmSupported,
    multithreadingSupported,
    isMobile,
    cpuCores,
    modelCached,
    approxModelMb: MODEL_APPROX_MB,
    deviceInfo,
  };
}

/** Decode MP3/WAV/FLAC/M4A in the browser and resample to exact 44,100 Hz stereo. */
export async function decodeAudioFileToStereo44k(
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

  // Resample cleanly to 44,100 Hz stereo if source sample rate or channels differ
  if (decoded.sampleRate !== TARGET_SAMPLE_RATE || decoded.numberOfChannels !== 2) {
    const targetFrames = Math.max(
      1,
      Math.round(decoded.duration * TARGET_SAMPLE_RATE)
    );
    const offline = new OfflineAudioContext(2, targetFrames, TARGET_SAMPLE_RATE);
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

  return { left, right, sampleRate: TARGET_SAMPLE_RATE };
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
    for (let j = start; j < end; j += 4) {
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

  const totalStartMs = performance.now();

  onProgress?.({
    phase: "decoding",
    percent: 2,
    message: "Decodificando audio y preparando chunks secuenciales en disco...",
    etaSeconds: null,
    downloadingModel: false,
  });

  let decodedMix: StereoAudio | null = await decodeAudioFileToStereo44k(file);
  const totalSamples = decodedMix.left.length;
  const duration = totalSamples / TARGET_SAMPLE_RATE;

  if (signal?.aborted) {
    decodedMix = null;
    throw new DOMException("Separación cancelada por el usuario.", "AbortError");
  }

  const waveform = computeWaveformPeaks(decodedMix, 180);

  // Compute PyTorch Demucs global normalization stats (ref = wav.mean(0))
  let sum = 0;
  for (let i = 0; i < totalSamples; i++) {
    sum += 0.5 * (decodedMix.left[i] + decodedMix.right[i]);
  }
  const refMean = sum / Math.max(1, totalSamples);
  let varSum = 0;
  for (let i = 0; i < totalSamples; i++) {
    const d = 0.5 * (decodedMix.left[i] + decodedMix.right[i]) - refMean;
    varSum += d * d;
  }
  const refStd = Math.sqrt(varSum / Math.max(1, totalSamples)) + 1e-8;

  // Clear any leftover IndexedDB chunks from previous runs
  await clearAllSequentialWork();

  // Persist mix WAV to IndexedDB so we can free full-song PCM from RAM before ONNX runs
  let mixWavBlob: Blob | null = encodeWavStereoBlob(decodedMix);
  await saveStemWavBlobToDisk("mix", mixWavBlob);
  mixWavBlob = null;

  // Slice normalized audio into ~7.8s chunks (1s overlap) and save sequentially to IndexedDB
  const numChunks =
    totalSamples <= SEGMENT_SAMPLES
      ? 1
      : Math.ceil((totalSamples - SEGMENT_SAMPLES) / STRIDE_SAMPLES) + 1;

  for (let c = 0; c < numChunks; c++) {
    if (signal?.aborted) {
      decodedMix = null;
      await clearAllSequentialWork();
      throw new DOMException("Separación cancelada por el usuario.", "AbortError");
    }

    const start = c * STRIDE_SAMPLES;
    const validLen = Math.min(SEGMENT_SAMPLES, totalSamples - start);
    const chunkL = new Float32Array(validLen);
    const chunkR = new Float32Array(validLen);
    for (let i = 0; i < validLen; i++) {
      chunkL[i] = (decodedMix.left[start + i] - refMean) / refStd;
      chunkR[i] = (decodedMix.right[start + i] - refMean) / refStd;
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

  // Release full-song decoded PCM from main-thread RAM BEFORE starting ONNX Worker
  decodedMix = null;
  await sleep(50);

  // Resolve public/ort/ WASM directory cleanly for Cloudflare Pages, Vite dev & Electron
  const baseUrl = new URL("./", window.location.href).href;
  const ortWasmPath = new URL("./ort/", baseUrl).href;

  // Run strictly sequential Demucs ONNX inside a dedicated single-thread Web Worker
  await new Promise<{ elapsedSeconds: number }>((resolve, reject) => {
    const worker = new Worker(
      new URL("../workers/demucs.worker.ts", import.meta.url),
      { type: "module" }
    );

    const cleanup = () => {
      signal?.removeEventListener("abort", onAbort);
    };

    const onAbort = () => {
      cleanup();
      worker.terminate();
      void clearAllSequentialWork();
      reject(
        new DOMException("Separación cancelada por el usuario.", "AbortError")
      );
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
      if (data.type === "progress") {
        onProgress?.({
          phase: data.phase,
          percent: data.percent,
          message: data.message,
          etaSeconds: data.etaSeconds,
          downloadingModel: Boolean(data.downloadingModel),
        });
      } else if (data.type === "done") {
        cleanup();
        worker.terminate();
        resolve({ elapsedSeconds: data.elapsedSeconds });
      } else if (data.type === "error") {
        cleanup();
        worker.terminate();
        reject(new Error(data.error || "Error durante la separación en el navegador."));
      }
    };

    worker.onerror = (err) => {
      cleanup();
      worker.terminate();
      reject(
        new Error(
          err.message ||
            "El motor secuencial encontró un inconveniente inesperado. Intentá nuevamente."
        )
      );
    };

    // Pass ONLY scalar metadata — zero full-song buffers transferred to worker RAM
    worker.postMessage({
      type: "separate",
      totalSamples,
      sampleRate: TARGET_SAMPLE_RATE,
      numChunks,
      refMean,
      refStd,
      ortWasmPath,
      baseUrl,
    });
  });

  if (signal?.aborted) {
    await clearAllSequentialWork();
    throw new DOMException("Separación cancelada por el usuario.", "AbortError");
  }

  // Wait 50ms after worker termination so WASM heap is reclaimed before loading WAVs
  await sleep(50);

  onProgress?.({
    phase: "metronome",
    percent: 98,
    message: "Cargando las 5 pistas desde disco y analizando metrónomo inteligente...",
    etaSeconds: 2,
    downloadingModel: false,
  });

  // Delete temporary input/output chunks from IndexedDB first
  await clearInputChunksStore();
  await clearOutputChunksStore();

  // Read each finished WAV Blob sequentially (1 by 1, NO Promise.all)
  const stems = {} as Record<Exclude<TrackId, "click">, StereoAudio>;
  const stemWavBlobs = {} as Record<Exclude<TrackId, "click">, Blob>;

  for (const id of STEM_IDS) {
    const wavBlob = await loadStemWavBlobFromDisk(id);
    if (!wavBlob) {
      throw new Error(`No se encontró el archivo WAV guardado para la pista ${id}.`);
    }
    stemWavBlobs[id] = wavBlob;
    stems[id] = await decodeWavStereoBlob(wavBlob);
    await sleep(15);
  }

  const savedMixBlob = await loadStemWavBlobFromDisk("mix");
  if (!savedMixBlob) {
    throw new Error("No se encontró la mezcla original en disco para analizar el tempo.");
  }
  const mixStereo = await decodeWavStereoBlob(savedMixBlob);

  // Run browser-native smart metronome (dynamic tempo + compás + AI subdivisions)
  const metronomeStandard = analyzeBeatsAndTempoInBrowser(
    mixStereo,
    stems.drums,
    stems.bass,
    false
  );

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
    device: {
      device: "cpu",
      label: "Modo Secuencial WASM (1 hilo)",
      is_gpu: false,
      elapsed_seconds: totalElapsed,
    },
  };
}
