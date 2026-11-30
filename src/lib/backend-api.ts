/**
 * StemNauta Backend API Client — connects directly to the live Render FastAPI + Demucs service:
 *   https://stemnauta-backend.onrender.com
 *
 * Endpoints:
 *   GET  /health   -> { "status": "ok" }
 *   POST /separate -> multipart/form-data (`file`) -> returns ZIP with 4 WAVs:
 *                     vocals.wav, drums.wav, bass.wav, other.wav
 */

import JSZip from "jszip";
import type { MetronomeData, TrackId, TrackMeta } from "@/types/stemnauta";
import type { StereoAudio } from "@/lib/pitch-stretch";
import { analyzeBeatsAndTempoInBrowser } from "@/lib/browser-metronome";
import { sanitizeExportBaseName } from "@/lib/browser-export";

export const BACKEND_URL = (
  import.meta.env.VITE_BACKEND_URL || "https://stemnauta-backend.onrender.com"
).replace(/\/+$/, "");

export type BackendStemId = "vocals" | "drums" | "bass" | "other";

export interface BackendStemInfo {
  id: BackendStemId;
  wavFile: string;
  label: string;
  subtitle: string;
  exportName: string;
}

export const BACKEND_STEM_LIST: readonly BackendStemInfo[] = [
  {
    id: "vocals",
    wavFile: "vocals.wav",
    label: "Voz",
    subtitle: "vocals.wav",
    exportName: "voz",
  },
  {
    id: "drums",
    wavFile: "drums.wav",
    label: "Batería",
    subtitle: "drums.wav",
    exportName: "bateria",
  },
  {
    id: "bass",
    wavFile: "bass.wav",
    label: "Bajo",
    subtitle: "bass.wav",
    exportName: "bajo",
  },
  {
    id: "other",
    wavFile: "other.wav",
    label: "Otros",
    subtitle: "other.wav (Guitarras, piano, sintes)",
    exportName: "otros",
  },
];

export interface BackendProgressEvent {
  phase: "waking" | "uploading" | "separating" | "unpacking" | "done";
  percent: number;
  headline: string;
  message: string;
  elapsedSeconds: number;
  wakingServer: boolean;
}

export interface BackendSeparationResult {
  filename: string;
  duration: number;
  elapsedSeconds: number;
  waveform: number[];
  tracks: TrackMeta[];
  stems: Record<BackendStemId, StereoAudio>;
  stemBlobs: Record<BackendStemId, Blob>;
  stemDownloadUrls: Record<BackendStemId, string>;
  zipBlob: Blob;
  zipDownloadUrl: string;
  zipFilename: string;
  mixStereo: StereoAudio;
  metronomeStandard: MetronomeData;
}

function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException("Cancelado por el usuario.", "AbortError"));
      return;
    }
    const timer = window.setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      window.clearTimeout(timer);
      reject(new DOMException("Cancelado por el usuario.", "AbortError"));
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

function formatClock(sec: number): string {
  const safe = Math.max(0, Math.floor(sec));
  const m = Math.floor(safe / 60);
  const s = safe % 60;
  return `${m}:${s.toString().padStart(2, "0")}`;
}

async function parseErrorDetail(res: Response, fallback: string): Promise<string> {
  try {
    const data = (await res.json()) as { detail?: string; message?: string };
    return data.detail || data.message || fallback;
  } catch {
    try {
      const txt = await res.text();
      return txt.slice(0, 240) || fallback;
    } catch {
      return fallback;
    }
  }
}

/** Check if https://stemnauta-backend.onrender.com/health responds { status: "ok" }. */
export async function checkBackendHealth(signal?: AbortSignal): Promise<boolean> {
  try {
    const res = await fetch(`${BACKEND_URL}/health`, {
      method: "GET",
      signal,
    });
    if (!res.ok) return false;
    const data = (await res.json()) as { status?: string };
    return data?.status === "ok";
  } catch {
    return false;
  }
}

async function decodeArrayBufferToStereo44k(
  arrayBuffer: ArrayBuffer
): Promise<StereoAudio> {
  const TARGET_SR = 44100;
  const AudioCtx =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext: typeof AudioContext })
      .webkitAudioContext;

  const ctx = new AudioCtx();
  let decoded: AudioBuffer;
  try {
    decoded = await ctx.decodeAudioData(arrayBuffer);
  } finally {
    await ctx.close().catch(() => {});
  }

  let working = decoded;
  if (decoded.sampleRate !== TARGET_SR || decoded.numberOfChannels !== 2) {
    const frames = Math.max(1, Math.round(decoded.duration * TARGET_SR));
    const offline = new OfflineAudioContext(2, frames, TARGET_SR);
    const src = offline.createBufferSource();
    src.buffer = decoded;
    src.connect(offline.destination);
    src.start(0);
    working = await offline.startRendering();
  }

  const left = new Float32Array(working.getChannelData(0));
  const right =
    working.numberOfChannels >= 2
      ? new Float32Array(working.getChannelData(1))
      : new Float32Array(left);

  return { left, right, sampleRate: TARGET_SR };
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

/**
 * Full end-to-end separation against https://stemnauta-backend.onrender.com:
 * 1) Wakes Render server cleanly via GET /health if asleep.
 * 2) Uploads audio via POST /separate -> receives ZIP with 4 WAV stems.
 * 3) Extracts vocals.wav, drums.wav, bass.wav, other.wav in the browser with JSZip,
 *    creates instant download links + loads tracks & Smart Metronome for the mixer.
 */
export async function separateWithBackend(
  file: File,
  options: {
    onProgress?: (evt: BackendProgressEvent) => void;
    signal?: AbortSignal;
  } = {}
): Promise<BackendSeparationResult> {
  const { onProgress, signal } = options;

  if (signal?.aborted) {
    throw new DOMException("Cancelado por el usuario.", "AbortError");
  }

  const startMs = performance.now();
  const elapsedNow = () => Math.round((performance.now() - startMs) / 1000);

  // Step 1: Ensure Render backend is awake (handles Render cold start cleanly)
  onProgress?.({
    phase: "waking",
    percent: 5,
    headline: "Conectando con el servidor...",
    message: `Verificando estado de ${BACKEND_URL}...`,
    elapsedSeconds: elapsedNow(),
    wakingServer: false,
  });

  let awake = false;
  for (let attempt = 0; attempt < 16; attempt++) {
    if (signal?.aborted) {
      throw new DOMException("Cancelado por el usuario.", "AbortError");
    }

    const slowTimer = window.setTimeout(() => {
      onProgress?.({
        phase: "waking",
        percent: 8,
        headline: "Despertando servidor en Render...",
        message:
          "El servidor gratuito estaba en reposo, tarda 30-50 seg en despertar la primera vez. No cierres esta pestaña.",
        elapsedSeconds: elapsedNow(),
        wakingServer: true,
      });
    }, 3000);

    try {
      const ok = await checkBackendHealth(signal);
      window.clearTimeout(slowTimer);
      if (ok) {
        awake = true;
        break;
      }
    } catch (err) {
      window.clearTimeout(slowTimer);
      if (err instanceof DOMException && err.name === "AbortError") throw err;
    }

    onProgress?.({
      phase: "waking",
      percent: 8,
      headline: "Despertando servidor en Render...",
      message:
        "El servidor gratuito estaba en reposo, tarda 30-50 seg en despertar la primera vez. No cierres esta pestaña.",
      elapsedSeconds: elapsedNow(),
      wakingServer: true,
    });
    await sleep(4000, signal);
  }

  if (!awake) {
    throw new Error(
      `No se pudo conectar con el servidor (${BACKEND_URL}). Verificá que el servicio esté activo e intentá nuevamente.`
    );
  }

  // Step 2: Upload file & wait for Demucs ZIP response from POST /separate
  onProgress?.({
    phase: "uploading",
    percent: 14,
    headline: "Subiendo canción al servidor...",
    message: `Enviando ${file.name} al motor Demucs...`,
    elapsedSeconds: elapsedNow(),
    wakingServer: false,
  });

  const sepStartMs = performance.now();
  const ticker = window.setInterval(() => {
    const sepSec = (performance.now() - sepStartMs) / 1000;
    // Smooth asymptotic curve 16% -> 88% while Demucs processes on server
    const simulated = Math.min(88, Math.round(16 + 72 * (1 - Math.exp(-sepSec / 75))));
    onProgress?.({
      phase: "separating",
      percent: simulated,
      headline: `Separando pistas con Demucs... ${simulated}%`,
      message: `Procesando "${file.name}" en el servidor (tiempo transcurrido: ${formatClock(sepSec)}). No cierres esta pestaña.`,
      elapsedSeconds: elapsedNow(),
      wakingServer: false,
    });
  }, 1500);

  let zipBlob: Blob;
  let zipFilename = `${sanitizeExportBaseName(file.name)}_stems.zip`;

  try {
    const form = new FormData();
    form.append("file", file, file.name);

    const res = await fetch(`${BACKEND_URL}/separate`, {
      method: "POST",
      body: form,
      signal,
    });

    window.clearInterval(ticker);

    if (!res.ok) {
      const detail = await parseErrorDetail(
        res,
        `El servidor respondió con error ${res.status} al separar el archivo.`
      );
      throw new Error(detail);
    }

    const disp = res.headers.get("content-disposition") || "";
    const fnMatch = disp.match(/filename="?([^";]+)"?/i);
    if (fnMatch?.[1]) {
      zipFilename = fnMatch[1];
    }

    zipBlob = await res.blob();
  } catch (err) {
    window.clearInterval(ticker);
    if (err instanceof DOMException && err.name === "AbortError") throw err;
    throw err;
  }

  if (signal?.aborted) {
    throw new DOMException("Cancelado por el usuario.", "AbortError");
  }

  // Step 3: Unpack the 4 WAV stems from ZIP & initialize Studio Mixer + Smart Metronome
  onProgress?.({
    phase: "unpacking",
    percent: 92,
    headline: "Extrayendo las 4 pistas WAV...",
    message: "Descomprimiendo vocals, drums, bass y other y analizando metrónomo...",
    elapsedSeconds: elapsedNow(),
    wakingServer: false,
  });

  const zip = await JSZip.loadAsync(zipBlob);
  const stemBlobs = {} as Record<BackendStemId, Blob>;
  const stemDownloadUrls = {} as Record<BackendStemId, string>;
  const stems = {} as Record<BackendStemId, StereoAudio>;

  for (const item of BACKEND_STEM_LIST) {
    const entry = zip.file(item.wavFile);
    if (!entry) {
      throw new Error(
        `El ZIP devuelto por el servidor no contiene ${item.wavFile}.`
      );
    }
    const wavArrayBuf = await entry.async("arraybuffer");
    const wavBlob = new Blob([wavArrayBuf], { type: "audio/wav" });
    stemBlobs[item.id] = wavBlob;
    stemDownloadUrls[item.id] = URL.createObjectURL(wavBlob);
    stems[item.id] = await decodeArrayBufferToStereo44k(wavArrayBuf.slice(0));
  }

  const origBuf = await file.arrayBuffer();
  const mixStereo = await decodeArrayBufferToStereo44k(origBuf);
  const duration = Math.max(
    mixStereo.left.length / mixStereo.sampleRate,
    stems.vocals.left.length / stems.vocals.sampleRate
  );
  const waveform = computeWaveformPeaks(mixStereo, 180);

  const metronomeStandard = analyzeBeatsAndTempoInBrowser(
    mixStereo,
    stems.drums,
    stems.bass,
    false
  );

  const tracks: TrackMeta[] = [
    { id: "vocals", label: "Voz", subtitle: "vocals.wav", export_name: "voz", is_click: false },
    { id: "drums", label: "Batería", subtitle: "drums.wav", export_name: "bateria", is_click: false },
    { id: "bass", label: "Bajo", subtitle: "bass.wav", export_name: "bajo", is_click: false },
    { id: "other", label: "Otros", subtitle: "other.wav", export_name: "otros", is_click: false },
    { id: "click", label: "Click", subtitle: "Metrónomo", export_name: "click_metronomo", is_click: true },
  ];

  const zipDownloadUrl = URL.createObjectURL(zipBlob);
  const elapsedSeconds =
    Math.round(((performance.now() - startMs) / 1000) * 10) / 10;

  onProgress?.({
    phase: "done",
    percent: 100,
    headline: "¡Listo!",
    message: "Tus 4 pistas WAV están listas para escuchar y descargar.",
    elapsedSeconds: Math.round(elapsedSeconds),
    wakingServer: false,
  });

  return {
    filename: file.name,
    duration,
    elapsedSeconds,
    waveform,
    tracks,
    stems,
    stemBlobs,
    stemDownloadUrls,
    zipBlob,
    zipDownloadUrl,
    zipFilename,
    mixStereo,
    metronomeStandard,
  };
}
