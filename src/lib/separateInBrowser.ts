/**
 * 100% Client-Side Browser Audio Stem Separation Pipeline (`separateInBrowser`)
 * in STRICTLY SEQUENTIAL ULTRA-LOW-RAM MODE with ANTI-LOOP 5-STEP AUTO-RESUME.
 *
 * - Acquires `navigator.wakeLock` so the PC stays awake until finished.
 * - Writes normalized ~7.8s chunks (1s overlap) sequentially to IndexedDB and
 *   frees full-song PCM from main-thread RAM BEFORE spawning the ONNX Worker.
 * - Mirrors the exact 5-step per-chunk retry ladder (`8s -> 4s -> 2s (+ clean
 *   model reload) -> 1s MONO -> fill silence & advance`) even if the Worker
 *   hard-crashes with a WASM OOM abort, guaranteeing ZERO infinite loops!
 * - Real memory cleanup between retries (terminate Worker -> 1000ms -> gc -> 500ms -> 3s countdown).
 * - Monotonic progress bar that NEVER resets to 0 or stays stuck in a loop.
 * - Clears IndexedDB checkpoints ONLY when all 5 WAVs are complete.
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
import {
  MODEL_APPROX_MB,
  MODEL_CACHE_KEY,
  clearCachedModelBuffer,
  isModelCachedInBrowser,
} from "@/lib/model-cache";
import { acquireScreenWakeLock } from "@/lib/wake-lock";
import {
  type ChunkDurationSec,
  type SequentialCheckpoint,
  clearAllSequentialWork,
  loadCheckpointFromDisk,
  loadStemWavBlobFromDisk,
  saveCheckpointToDisk,
  saveInputChunkToDisk,
  saveStemChunkToDisk,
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
  chunkDetail?: string;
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
  const multithreadingSupported = false; // Intentionally 1-thread sequential mode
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

type WorkerAttemptOutcome =
  | { status: "done"; maxPercent: number }
  | {
      status: "paused_recover";
      handledByWorker: boolean;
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

  // Acquire Screen Wake Lock so PC does not sleep while processing
  const wakeLock = await acquireScreenWakeLock();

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
        "Preparando audio en disco (chunks de 8s)... Modo Secuencial: de a una pista a la vez para que funcione en cualquier PC. Si se pausa, continúa solo. No cierres esta pestaña.",
      etaSeconds: null,
      downloadingModel: false,
      paused: false,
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

    // Clear previous IndexedDB work before starting a fresh song
    await clearAllSequentialWork();

    // Save original mix WAV to IndexedDB so we can release full-song PCM from RAM
    let mixWavBlob: Blob | null = encodeWavStereoBlob(decodedMix);
    await saveStemWavBlobToDisk("mix", mixWavBlob);
    mixWavBlob = null;

    // Slice normalized audio into ~7.8s chunks (1s overlap) sequentially into IndexedDB
    const numChunks =
      totalSamples <= SEGMENT_SAMPLES
        ? 1
        : Math.ceil((totalSamples - SEGMENT_SAMPLES) / STRIDE_SAMPLES) + 1;

    for (let c = 0; c < numChunks; c++) {
      if (signal?.aborted) {
        decodedMix = null;
        await clearAllSequentialWork();
        throw new DOMException(
          "Separación cancelada por el usuario.",
          "AbortError"
        );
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

    // Release full-song decoded PCM from main-thread RAM BEFORE spawning ONNX Worker
    decodedMix = null;

    const totalUnits = STEM_IDS.length * numChunks;
    const mapUnitsToPercent = (units: number): number => {
      const frac = Math.min(1, units / Math.max(1, totalUnits));
      return Math.min(97, Math.max(monotonicPercent, Math.round(20 + frac * 77)));
    };

    const initialCheckpoint: SequentialCheckpoint = {
      filename: file.name,
      totalSamples,
      sampleRate: TARGET_SAMPLE_RATE,
      numChunks,
      refMean,
      refStd,
      stemIdx: 0,
      chunkIdx: 0,
      chunkDurationSec: 8,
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

    // ANTI-LOOP SELF-HEALING RESUME LOOP:
    // Every chunk is guaranteed to finish or fall back to silence within at most 5 attempts!
    while (true) {
      if (signal?.aborted) {
        await clearAllSequentialWork();
        throw new DOMException(
          "Separación cancelada por el usuario.",
          "AbortError"
        );
      }

      const cp = (await loadCheckpointFromDisk()) ?? initialCheckpoint;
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
            emitProgress({
              phase: data.phase,
              percent: data.percent,
              message: data.message,
              chunkDetail: data.chunkDetail,
              etaSeconds: data.etaSeconds,
              downloadingModel: Boolean(data.downloadingModel),
              paused: Boolean(data.paused),
            });
          } else if (data.type === "done") {
            finish(() =>
              resolve({
                status: "done",
                maxPercent: data.maxPercent ?? monotonicPercent,
              })
            );
          } else if (data.type === "paused_recover") {
            finish(() =>
              resolve({
                status: "paused_recover",
                handledByWorker: Boolean(data.handledByWorker),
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

        // Hard WASM crash / Worker OOM -> NEVER loop infinitely! Handle via same 5-step ladder below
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
              errorMessage: "Worker messageerror / Out of Memory",
            })
          );
        };

        worker.postMessage({
          type: "separate",
          filename: cp.filename,
          totalSamples: cp.totalSamples,
          sampleRate: cp.sampleRate,
          numChunks: cp.numChunks,
          refMean: cp.refMean,
          refStd: cp.refStd,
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
        break;
      }

      // Worker was ALREADY terminated above (reclaiming 100% of WASM linear memory).
      // Enforce real main-thread GC settle pause (1000ms + gc + 500ms) when worker crashed unexpectedly!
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
        let nextDuration: ChunkDurationSec = activeCp.chunkDurationSec;
        let nextMono = activeCp.chunkMono;
        let nextStemIdx = activeCp.stemIdx;
        let nextChunkIdx = activeCp.chunkIdx;
        let nextSilence = activeCp.silenceChunks;
        let nextMaxPct = Math.max(monotonicPercent, activeCp.maxPercent);

        if (nextIntentos === 1) {
          console.error(
            `FALLÓ chunk ${globalChunkNum}, intento 1, error: ${errMsg}, esperando 3s y liberando memoria`
          );
        } else if (nextIntentos === 2) {
          nextDuration = activeCp.chunkDurationSec > 4 ? 4 : activeCp.chunkDurationSec;
          console.error(
            `FALLÓ chunk ${globalChunkNum}, intento 2, error: ${errMsg}, bajando a ${nextDuration}s`
          );
        } else if (nextIntentos === 3) {
          nextDuration = 2;
          console.error(
            `FALLÓ chunk ${globalChunkNum}, intento 3, error: ${errMsg}, bajando a 2s y recargando modelo limpio`
          );
          await clearCachedModelBuffer(MODEL_CACHE_KEY);
        } else if (nextIntentos === 4) {
          nextDuration = 1;
          nextMono = true;
          console.error(
            `FALLÓ chunk ${globalChunkNum}, intento 4, error: ${errMsg}, bajando a 1s en modo MONO`
          );
        } else {
          console.error(
            `FALLÓ chunk ${globalChunkNum}, intento ${nextIntentos}, error: ${errMsg}, rellenando con silencio y avanzando al siguiente chunk`
          );
          const stemId = STEM_IDS[activeCp.stemIdx];
          if (stemId && activeCp.chunkIdx < numChunks) {
            const start = activeCp.chunkIdx * STRIDE_SAMPLES;
            const validLen = Math.min(SEGMENT_SAMPLES, totalSamples - start);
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
          nextDuration = 4;
          nextMaxPct = mapUnitsToPercent(
            activeCp.stemIdx * numChunks + nextChunkIdx
          );
        }

        activeCp = {
          ...activeCp,
          stemIdx: nextStemIdx,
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
          stemIdx: outcome.stemIdx ?? activeCp.stemIdx,
          chunkIdx: outcome.chunkIdx ?? activeCp.chunkIdx,
          chunkDurationSec: outcome.chunkDurationSec ?? activeCp.chunkDurationSec,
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

      // Sync monotonic percent upward if silence fallback advanced past a chunk!
      monotonicPercent = Math.max(monotonicPercent, activeCp.maxPercent);

      const nextGlobalChunk = Math.min(
        totalUnits,
        activeCp.stemIdx * numChunks + activeCp.chunkIdx + 1
      );
      const nextChunkDetail = buildChunkDetail(
        nextGlobalChunk,
        totalUnits,
        activeCp.intentosChunkActual + 1,
        activeCp.chunkDurationSec,
        activeCp.chunkMono
      );

      // If we just skipped a 5x-failed chunk with silence, proceed immediately after brief 500ms settle
      if (outcome.filledSilence || (!outcome.handledByWorker && activeCp.intentosChunkActual === 0)) {
        emitProgress({
          phase: "separating",
          percent: monotonicPercent,
          message:
            "Chunk rellenado con silencio para no trabar la canción. Continuando con el siguiente chunk...",
          chunkDetail: nextChunkDetail,
          etaSeconds: null,
          downloadingModel: false,
          paused: false,
        });
        await sleep(500);
        continue;
      }

      // Standard 3-second automatic countdown before respawning clean Worker
      const countdownMessages = [
        "Pausado un momento por falta de memoria... Reanudando solo en 3... 2... 1...",
        "Pausado un momento por falta de memoria... Reanudando solo en 2... 1...",
        "Pausado un momento por falta de memoria... Reanudando solo en 1...",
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
        "Uniendo las 5 pistas finales desde disco y preparando metrónomo inteligente...",
      etaSeconds: 2,
      downloadingModel: false,
      paused: false,
    });

    // Load each finished WAV Blob sequentially (1 by 1, ZERO Promise.all)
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

    const savedMixBlob = await loadStemWavBlobFromDisk("mix");
    if (!savedMixBlob) {
      throw new Error("No se encontró la mezcla original en disco.");
    }
    const mixStereo = await decodeWavStereoBlob(savedMixBlob);

    const metronomeStandard = analyzeBeatsAndTempoInBrowser(
      mixStereo,
      stems.drums,
      stems.bass,
      false
    );

    // Clear all IndexedDB checkpoints ONLY when all 5 WAVs are finished and loaded!
    await clearAllSequentialWork();

    emitProgress({
      phase: "metronome",
      percent: 100,
      message: "¡Listo! 5 pistas separadas en tu computadora.",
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
      device: {
        device: "cpu",
        label: "Modo Secuencial WASM (1 hilo)",
        is_gpu: false,
        elapsed_seconds: totalElapsed,
      },
    };
  } finally {
    await wakeLock.release();
  }
}
