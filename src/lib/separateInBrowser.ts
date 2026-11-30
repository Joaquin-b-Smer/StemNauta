/**
 * 100% Client-Side Browser Audio Stem Separation Pipeline (`separateInBrowser`).
 * - Decodes MP3, WAV, FLAC, M4A using Web Audio API -> 44,100 Hz stereo Float32.
 * - Executes Demucs ONNX inside a dedicated Web Worker (zero UI freeze).
 * - Streams real 2-phase progress (Phase 1: AI Model Download -> Phase 2: Separation)
 *   with live ETA and clean Cancellation via AbortSignal.
 * - Generates stereo WAV Blobs for all 5 stems, waveform peaks, and runs
 *   the browser-native Smart Metronome.
 */

import type {
  DeviceInfo,
  MetronomeData,
  TrackId,
  TrackMeta,
} from "@/types/stemnauta";
import type { StereoAudio } from "@/lib/pitch-stretch";
import { analyzeBeatsAndTempoInBrowser } from "@/lib/browser-metronome";
import { encodeWavStereoBlob } from "@/lib/browser-export";
import { isModelCachedInBrowser, MODEL_APPROX_MB } from "@/lib/model-cache";

export const TARGET_SAMPLE_RATE = 44100;
const MAX_RECOMMENDED_MINUTES = 12;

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
  const multithreadingSupported =
    typeof window !== "undefined" &&
    Boolean(window.crossOriginIsolated) &&
    typeof SharedArrayBuffer !== "undefined";
  const isMobile =
    typeof navigator !== "undefined" &&
    /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent);
  const cpuCores =
    typeof navigator !== "undefined" ? navigator.hardwareConcurrency || 4 : 4;
  const modelCached = await isModelCachedInBrowser();
  const activeThreads = multithreadingSupported
    ? Math.min(4, Math.max(2, cpuCores - 1))
    : 1;

  const deviceInfo: DeviceInfo = {
    device: "cpu",
    label: multithreadingSupported
      ? `WASM local (${activeThreads} hilos)`
      : "WASM local (1 hilo)",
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

  // Resample cleanly to 44,100 Hz stereo if source sample rate differs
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
    percent: 3,
    message: "Decodificando audio en tu navegador (44.1 kHz estéreo)...",
    etaSeconds: null,
    downloadingModel: false,
  });

  const mixStereo = await decodeAudioFileToStereo44k(file);
  const duration = mixStereo.left.length / TARGET_SAMPLE_RATE;

  if (duration > MAX_RECOMMENDED_MINUTES * 60) {
    throw new Error(
      `El archivo dura ${Math.round(duration / 60)} minutos y puede superar la memoria RAM del navegador. Probá con un archivo más corto (hasta ${MAX_RECOMMENDED_MINUTES} minutos) o dividilo antes.`
    );
  }

  if (signal?.aborted) {
    throw new DOMException("Separación cancelada por el usuario.", "AbortError");
  }

  const waveform = computeWaveformPeaks(mixStereo, 180);

  // Resolve public/ort/ WASM directory cleanly for Cloudflare Pages, Vite dev & Electron
  const baseUrl = new URL("./", window.location.href).href;
  const ortWasmPath = new URL("./ort/", baseUrl).href;

  // Run Demucs ONNX in a dedicated Web Worker
  const workerResult = await new Promise<{
    stems: Record<Exclude<TrackId, "click">, { left: Float32Array; right: Float32Array }>;
    elapsedSeconds: number;
    numThreads: number;
  }>((resolve, reject) => {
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
        resolve({
          stems: data.stems,
          elapsedSeconds: data.elapsedSeconds,
          numThreads: data.numThreads,
        });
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
            "El motor de IA se detuvo por falta de memoria RAM. Probá con un archivo más corto o usá una PC."
        )
      );
    };

    // Clone copies for worker transfer so mixStereo stays intact for beat tracking
    const leftCopy = new Float32Array(mixStereo.left);
    const rightCopy = new Float32Array(mixStereo.right);

    worker.postMessage(
      {
        type: "separate",
        left: leftCopy,
        right: rightCopy,
        ortWasmPath,
        baseUrl,
      },
      [leftCopy.buffer, rightCopy.buffer]
    );
  });

  if (signal?.aborted) {
    throw new DOMException("Separación cancelada por el usuario.", "AbortError");
  }

  onProgress?.({
    phase: "metronome",
    percent: 96,
    message: "Analizando tempo dinámico, compás y generando las 5 pistas WAV...",
    etaSeconds: 1,
    downloadingModel: false,
  });

  // Yield briefly so UI updates
  await new Promise((r) => setTimeout(r, 15));

  const stems: Record<Exclude<TrackId, "click">, StereoAudio> = {
    vocals: { ...workerResult.stems.vocals, sampleRate: TARGET_SAMPLE_RATE },
    drums: { ...workerResult.stems.drums, sampleRate: TARGET_SAMPLE_RATE },
    bass: { ...workerResult.stems.bass, sampleRate: TARGET_SAMPLE_RATE },
    guitar: { ...workerResult.stems.guitar, sampleRate: TARGET_SAMPLE_RATE },
    other: { ...workerResult.stems.other, sampleRate: TARGET_SAMPLE_RATE },
  };

  // Run browser-native smart metronome (dynamic tempo + compás + AI subdivisions)
  const metronomeStandard = analyzeBeatsAndTempoInBrowser(
    mixStereo,
    stems.drums,
    stems.bass,
    false
  );

  // Build stereo WAV Blobs for each separated stem
  const stemWavBlobs: Record<Exclude<TrackId, "click">, Blob> = {
    vocals: encodeWavStereoBlob(stems.vocals),
    drums: encodeWavStereoBlob(stems.drums),
    bass: encodeWavStereoBlob(stems.bass),
    guitar: encodeWavStereoBlob(stems.guitar),
    other: encodeWavStereoBlob(stems.other),
  };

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
      label: `WASM local (${workerResult.numThreads} ${workerResult.numThreads === 1 ? "hilo" : "hilos"})`,
      is_gpu: false,
      elapsed_seconds: totalElapsed,
    },
  };
}
