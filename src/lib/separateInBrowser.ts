/**
 * 100% Client-Side Local Stem Separation Pipeline (`separateInBrowser`)
 * utilizing BOTH the user's GPU (WebGPU) and CPU (Multithreaded WASM SIMD + Workers).
 *
 * - Audio NEVER leaves the user's device. Zero servers, zero uploads, works offline
 *   after the one-time ~109 MB model download to IndexedDB.
 * - Uses WebGPU-verified 6-stem HTDemucs ONNX (`aruiki/stemstudio-htdemucs-onnx`, MIT)
 *   to separate all 5 fixed stems (`Voz, Batería, Bajo, Guitarra, Otros`) in ONE pass!
 * - Acquires Screen Wake Lock while processing and runs the browser-native Smart Metronome.
 */

import type {
  DeviceInfo,
  MetronomeData,
  TrackId,
  TrackMeta,
} from "@/types/stemnauta";
import type { StereoAudio } from "@/lib/pitch-stretch";
import { analyzeBeatsAndTempoInBrowser } from "@/lib/browser-metronome";
import { decodeWavStereoBlob } from "@/lib/wav-codec";
import {
  MODEL_PROFILES,
  type ModelProfile,
  isModelProfileCachedInBrowser,
} from "@/lib/model-cache";
import { acquireScreenWakeLock } from "@/lib/wake-lock";

export const TARGET_SAMPLE_RATE = 44100;

export type ComputeModePreference = "auto" | "cpu";
export type ComputeBackend = "webgpu" | "wasm";

interface GPUAdapterInfoLike {
  description?: string;
  device?: string;
  vendor?: string;
  architecture?: string;
}

interface GPUAdapterLike {
  info?: GPUAdapterInfoLike;
  features?: {
    has: (feature: string) => boolean;
  };
  requestAdapterInfo?: () => Promise<GPUAdapterInfoLike>;
}

interface NavigatorGpuLike {
  gpu?: {
    requestAdapter: () => Promise<GPUAdapterLike | null>;
  };
}

function formatGpuDeviceLabel(adapterName: string | null): string {
  if (adapterName && adapterName !== "GPU WebGPU") {
    return `GPU WebGPU (${adapterName}) + CPU`;
  }
  return "GPU WebGPU + CPU";
}

async function readAdapterName(adapter: GPUAdapterLike): Promise<string> {
  try {
    const info = adapter.info ?? (await adapter.requestAdapterInfo?.());
    if (info) {
      const desc =
        typeof info.description === "string" ? info.description.trim() : "";
      if (desc) return desc;
      const dev = typeof info.device === "string" ? info.device.trim() : "";
      const vendor =
        typeof info.vendor === "string" ? info.vendor.trim() : "";
      const arch =
        typeof info.architecture === "string" ? info.architecture.trim() : "";
      const combined = [vendor, dev || arch].filter(Boolean).join(" ").trim();
      if (combined) return combined;
    }
  } catch {
    // ignore
  }
  return "GPU WebGPU";
}

async function detectWebGpuAdapter(): Promise<{
  available: boolean;
  adapterName: string | null;
  shaderF16: boolean;
}> {
  if (typeof navigator !== "undefined") {
    const nav = navigator as unknown as NavigatorGpuLike;
    if (nav.gpu) {
      try {
        const adapter = await nav.gpu.requestAdapter();
        if (adapter) {
          const adapterName = await readAdapterName(adapter);
          const shaderF16 = Boolean(adapter.features?.has?.("shader-f16"));
          return { available: true, adapterName, shaderF16 };
        }
      } catch {
        // ignore
      }
    }
  }
  return { available: false, adapterName: null, shaderF16: false };
}

export interface BrowserCapabilities {
  wasmSupported: boolean;
  webgpuSupported: boolean;
  shaderF16Supported: boolean;
  adapterName: string | null;
  multithreadingSupported: boolean;
  isMobile: boolean;
  cpuCores: number;
  activeCpuThreads: number;
  expectedModelProfile: ModelProfile;
  modelCached: boolean;
  approxModelMb: number;
  deviceInfo: DeviceInfo;
}

export interface SeparationProgressEvent {
  phase: "decoding" | "downloading" | "initializing" | "separating" | "metronome";
  percent: number;
  message: string;
  detail?: string;
  backend?: ComputeBackend;
  modelProfile?: ModelProfile;
  modelApproxMb?: number;
  adapterName?: string | null;
  cpuThreads?: number;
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
  const gpu = await detectWebGpuAdapter();
  const multithreadingSupported =
    typeof window !== "undefined" &&
    Boolean(window.crossOriginIsolated) &&
    typeof SharedArrayBuffer !== "undefined";
  const isMobile =
    typeof navigator !== "undefined" &&
    /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent);
  const cpuCores =
    typeof navigator !== "undefined" ? navigator.hardwareConcurrency || 4 : 4;
  const activeCpuThreads = multithreadingSupported
    ? Math.min(4, Math.max(2, cpuCores - 1))
    : 1;

  const expectedModelProfile: ModelProfile = gpu.available
    ? gpu.shaderF16
      ? "webgpu-fp16"
      : "webgpu-fp32"
    : "wasm";
  const modelSpec = MODEL_PROFILES[expectedModelProfile];
  const modelCached = await isModelProfileCachedInBrowser(expectedModelProfile);

  const deviceInfo: DeviceInfo = gpu.available
    ? {
        device: "webgpu",
        label: formatGpuDeviceLabel(gpu.adapterName),
        is_gpu: true,
      }
    : {
        device: "cpu",
        label: `CPU Multihilo (${activeCpuThreads} ${activeCpuThreads === 1 ? "hilo" : "hilos"})`,
        is_gpu: false,
      };

  return {
    wasmSupported,
    webgpuSupported: gpu.available,
    shaderF16Supported: gpu.shaderF16,
    adapterName: gpu.adapterName,
    multithreadingSupported,
    isMobile,
    cpuCores,
    activeCpuThreads,
    expectedModelProfile,
    modelCached,
    approxModelMb: modelSpec.approxMb,
    deviceInfo,
  };
}

/** Decode MP3/WAV/FLAC/M4A in the browser to exact 44,100 Hz stereo Float32. */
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
  if (
    decoded.sampleRate !== TARGET_SAMPLE_RATE ||
    decoded.numberOfChannels !== 2
  ) {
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
    preferredMode?: ComputeModePreference;
    onProgress?: (evt: SeparationProgressEvent) => void;
    signal?: AbortSignal;
  } = {}
): Promise<BrowserSeparationResult> {
  const { preferredMode = "auto", onProgress, signal } = options;

  if (typeof WebAssembly !== "object") {
    throw new Error(
      "Tu navegador no soporta WebAssembly (WASM). Actualizá Chrome, Edge, Firefox o Safari."
    );
  }

  if (signal?.aborted) {
    throw new DOMException("Separación cancelada por el usuario.", "AbortError");
  }

  const wakeLock = await acquireScreenWakeLock();

  try {
    const totalStartMs = performance.now();

    onProgress?.({
      phase: "decoding",
      percent: 2,
      message: "Decodificando audio en tu CPU (44.1 kHz estéreo)...",
      etaSeconds: null,
      downloadingModel: false,
    });

    const mixStereo = await decodeAudioFileToStereo44k(file);
    const duration = mixStereo.left.length / TARGET_SAMPLE_RATE;

    if (signal?.aborted) {
      throw new DOMException("Separación cancelada por el usuario.", "AbortError");
    }

    const waveform = computeWaveformPeaks(mixStereo, 180);

    const baseUrl = new URL("./", window.location.href).href;
    const ortWasmPath = new URL("./ort/", baseUrl).href;

    const workerResult = await new Promise<{
      stemWavBlobs: Record<Exclude<TrackId, "click">, Blob>;
      elapsedSeconds: number;
      backend: ComputeBackend;
      adapterName: string | null;
      cpuThreads: number;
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
        if (!data) return;
        if (data.type === "progress") {
          onProgress?.({
            phase: data.phase,
            percent: data.percent,
            message: data.message,
            detail: data.detail,
            backend: data.backend,
            modelProfile: data.modelProfile,
            modelApproxMb: data.modelApproxMb,
            adapterName: data.adapterName,
            cpuThreads: data.cpuThreads,
            etaSeconds: data.etaSeconds,
            downloadingModel: Boolean(data.downloadingModel),
          });
        } else if (data.type === "done") {
          cleanup();
          worker.terminate();
          resolve({
            stemWavBlobs: data.stemWavBlobs,
            elapsedSeconds: data.elapsedSeconds,
            backend: data.backend,
            adapterName: data.adapterName,
            cpuThreads: data.cpuThreads,
          });
        } else if (data.type === "error") {
          cleanup();
          worker.terminate();
          reject(
            new Error(data.error || "Error durante la separación en tu navegador.")
          );
        }
      };

      worker.onerror = (err) => {
        cleanup();
        worker.terminate();
        reject(
          new Error(
            err.message ||
              "El worker local de separación encontró un error inesperado."
          )
        );
      };

      const leftCopy = new Float32Array(mixStereo.left);
      const rightCopy = new Float32Array(mixStereo.right);

      worker.postMessage(
        {
          type: "separate",
          left: leftCopy,
          right: rightCopy,
          preferredMode,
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
      percent: 98,
      message: "Analizando tempo dinámico, compás y preparando el mezclador...",
      backend: workerResult.backend,
      adapterName: workerResult.adapterName,
      cpuThreads: workerResult.cpuThreads,
      etaSeconds: 1,
      downloadingModel: false,
    });

    // Decode the 5 WAV Blobs sequentially (zero AudioContext overhead)
    const stems = {} as Record<Exclude<TrackId, "click">, StereoAudio>;
    for (const id of ["vocals", "drums", "bass", "guitar", "other"] as const) {
      stems[id] = await decodeWavStereoBlob(workerResult.stemWavBlobs[id]);
    }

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
      stemWavBlobs: workerResult.stemWavBlobs,
      mixStereo,
      metronomeStandard,
      elapsedSeconds: totalElapsed,
      device:
        workerResult.backend === "webgpu"
          ? {
              device: "webgpu",
              label: formatGpuDeviceLabel(workerResult.adapterName),
              is_gpu: true,
              elapsed_seconds: totalElapsed,
            }
          : {
              device: "cpu",
              label: `CPU Multihilo (${workerResult.cpuThreads} ${workerResult.cpuThreads === 1 ? "hilo" : "hilos"})`,
              is_gpu: false,
              elapsed_seconds: totalElapsed,
            },
    };
  } finally {
    await wakeLock.release();
  }
}
