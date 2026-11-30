/**
 * Dedicated Web Worker running HTDemucs ONNX via onnxruntime-web (WASM).
 * - Keeps the main UI thread 100% responsive during download & neural inference.
 * - Phase 1: Loads model from IndexedDB cache -> local ./models/demucs.onnx ->
 *            Hugging Face CDN (StemSplitio/htdemucs-6s-onnx, ~130 MB) with live % & ETA.
 * - Phase 2: Runs overlapping 7.8s chunks (343,980 samples, 25% overlap-add) with
 *            exact PyTorch Demucs mean/std normalization and reports real % & ETA.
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

const SAMPLE_RATE = 44100;
const SEGMENT_SAMPLES = 343980; // Exact HTDemucs 7.8s segment length @ 44.1 kHz
const OVERLAP_RATIO = 0.25;

interface SeparateRequestMsg {
  type: "separate";
  left: Float32Array;
  right: Float32Array;
  ortWasmPath: string;
  baseUrl: string;
}

let cachedSession: ort.InferenceSession | null = null;
let cachedSessionThreads = 1;

function postProgress(payload: {
  phase: "downloading" | "initializing" | "separating";
  percent: number;
  message: string;
  etaSeconds: number | null;
  downloadingModel: boolean;
}) {
  self.postMessage({ type: "progress", ...payload });
}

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
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  const startMs = performance.now();
  let lastEmit = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value) {
      chunks.push(value);
      loaded += value.byteLength;
      const now = performance.now();
      if (now - lastEmit >= 250 || (contentLength > 0 && loaded >= contentLength)) {
        lastEmit = now;
        const elapsedSec = Math.max(0.1, (now - startMs) / 1000);
        const speedBps = loaded / elapsedSec;
        const eta =
          contentLength > 0 && speedBps > 0
            ? Math.max(1, Math.round((contentLength - loaded) / speedBps))
            : null;
        onProgress(loaded, contentLength, eta);
      }
    }
  }

  const totalSize = chunks.reduce((acc, c) => acc + c.byteLength, 0);
  const merged = new Uint8Array(totalSize);
  let offset = 0;
  for (const c of chunks) {
    merged.set(c, offset);
    offset += c.byteLength;
  }
  return merged.buffer;
}

async function loadOrDownloadModel(baseUrl: string): Promise<ArrayBuffer> {
  // 1) Try IndexedDB cache first (100% offline after first run!)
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
    // Avoid Cloudflare Pages SPA HTML fallback being mistaken for an ONNX file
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
    // Local file not present — fall back cleanly to Hugging Face CDN
  }

  // 3) Download once from Hugging Face CDN and persist in IndexedDB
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

async function getOrCreateSession(
  ortWasmPath: string,
  baseUrl: string
): Promise<{ session: ort.InferenceSession; numThreads: number }> {
  if (cachedSession) {
    return { session: cachedSession, numThreads: cachedSessionThreads };
  }

  if (typeof WebAssembly !== "object") {
    throw new Error(
      "Tu navegador no soporta WebAssembly (WASM). Probá con Chrome, Edge, Firefox o Safari actualizado."
    );
  }

  ort.env.wasm.wasmPaths = ortWasmPath;
  ort.env.wasm.simd = true;

  const canMultithread =
    Boolean(self.crossOriginIsolated) && typeof SharedArrayBuffer !== "undefined";
  const cores = navigator.hardwareConcurrency || 4;
  // Cap at 4 threads to keep RAM footprint safe on mid-range PCs
  const numThreads = canMultithread ? Math.min(4, Math.max(2, cores - 1)) : 1;
  ort.env.wasm.numThreads = numThreads;

  const modelBuffer = await loadOrDownloadModel(baseUrl);

  postProgress({
    phase: "initializing",
    percent: 100,
    message: "Preparando motor neuronal Demucs en tu computadora...",
    etaSeconds: 4,
    downloadingModel: false,
  });

  try {
    cachedSession = await ort.InferenceSession.create(
      new Uint8Array(modelBuffer),
      {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      }
    );
    cachedSessionThreads = numThreads;
    return { session: cachedSession, numThreads };
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    if (/memory|alloc|oom|rangeerror/i.test(msg)) {
      throw new Error(
        "No hay suficiente memoria RAM disponible en el navegador para cargar el modelo de IA. Cerrá otras pestañas o probá en una PC con al menos 4 GB libres."
      );
    }
    throw new Error(`No se pudo inicializar el modelo ONNX de Demucs: ${msg}`);
  }
}

/** Build smooth triangular crossfade window matching Demucs overlap-add. */
function makeOverlapWindow(length: number): Float32Array {
  const w = new Float32Array(length);
  const half = length / 2;
  for (let i = 0; i < length; i++) {
    const ramp = i < half ? (i + 1) / half : (length - i) / half;
    w[i] = Math.max(1e-4, ramp);
  }
  return w;
}

self.onmessage = async (evt: MessageEvent<SeparateRequestMsg>) => {
  if (evt.data?.type !== "separate") return;

  try {
    const { left, right, ortWasmPath, baseUrl } = evt.data;
    const totalSamples = left.length;

    const { session, numThreads } = await getOrCreateSession(
      ortWasmPath,
      baseUrl
    );

    // 1) Normalize audio identically to PyTorch Demucs (`ref = wav.mean(0)`)
    let sum = 0;
    for (let i = 0; i < totalSamples; i++) {
      sum += 0.5 * (left[i] + right[i]);
    }
    const refMean = sum / Math.max(1, totalSamples);
    let varSum = 0;
    for (let i = 0; i < totalSamples; i++) {
      const d = 0.5 * (left[i] + right[i]) - refMean;
      varSum += d * d;
    }
    const refStd = Math.sqrt(varSum / Math.max(1, totalSamples)) + 1e-8;

    const normL = new Float32Array(totalSamples);
    const normR = new Float32Array(totalSamples);
    for (let i = 0; i < totalSamples; i++) {
      normL[i] = (left[i] - refMean) / refStd;
      normR[i] = (right[i] - refMean) / refStd;
    }

    // 2) Prepare overlapping 7.8s segments (343,980 samples, 25% overlap)
    const stride = Math.floor(SEGMENT_SAMPLES * (1 - OVERLAP_RATIO));
    const starts: number[] = [0];
    while (starts[starts.length - 1] + SEGMENT_SAMPLES < totalSamples) {
      starts.push(starts[starts.length - 1] + stride);
    }

    const numChunks = starts.length;
    const window = makeOverlapWindow(SEGMENT_SAMPLES);

    // Allocate 5 fixed output stems: vocals, drums, bass, guitar, other (other + piano)
    const outVocalsL = new Float32Array(totalSamples);
    const outVocalsR = new Float32Array(totalSamples);
    const outDrumsL = new Float32Array(totalSamples);
    const outDrumsR = new Float32Array(totalSamples);
    const outBassL = new Float32Array(totalSamples);
    const outBassR = new Float32Array(totalSamples);
    const outGuitarL = new Float32Array(totalSamples);
    const outGuitarR = new Float32Array(totalSamples);
    const outOtherL = new Float32Array(totalSamples);
    const outOtherR = new Float32Array(totalSamples);
    const weightSum = new Float32Array(totalSamples);

    const inputName = session.inputNames[0] || "mix";
    const outputName = session.outputNames[0] || "stems";
    const chunkBuf = new Float32Array(2 * SEGMENT_SAMPLES);
    const sepStartMs = performance.now();

    postProgress({
      phase: "separating",
      percent: 1,
      message: "Separando tu canción... 1% - usando tu computadora",
      etaSeconds: Math.max(5, Math.round(numChunks * (numThreads > 1 ? 6 : 14))),
      downloadingModel: false,
    });

    for (let c = 0; c < numChunks; c++) {
      const start = starts[c];
      const validLen = Math.min(SEGMENT_SAMPLES, totalSamples - start);

      // Fill chunk buffer [channel 0: L, channel 1: R], reflect/zero-pad tail
      chunkBuf.fill(0);
      for (let i = 0; i < validLen; i++) {
        chunkBuf[i] = normL[start + i];
        chunkBuf[SEGMENT_SAMPLES + i] = normR[start + i];
      }

      const inputTensor = new ort.Tensor("float32", chunkBuf, [
        1,
        2,
        SEGMENT_SAMPLES,
      ]);

      const outputs = await session.run({ [inputName]: inputTensor });
      const stemTensor = outputs[outputName] ?? Object.values(outputs)[0];
      const stemData = stemTensor.data as Float32Array;
      const dims = stemTensor.dims;
      // Expected shape: [1, numStems, 2, SEGMENT_SAMPLES] (6 stems or 4 stems)
      const numStems = dims.length === 4 ? dims[1] : 4;
      const segStride = 2 * SEGMENT_SAMPLES;

      // HTDemucs stem order:
      // 6-stem: [0:drums, 1:bass, 2:other, 3:vocals, 4:guitar, 5:piano]
      // 4-stem: [0:drums, 1:bass, 2:other, 3:vocals]
      const drumsBase = 0 * segStride;
      const bassBase = 1 * segStride;
      const otherBase = 2 * segStride;
      const vocalsBase = 3 * segStride;
      const guitarBase = numStems >= 5 ? 4 * segStride : -1;
      const pianoBase = numStems >= 6 ? 5 * segStride : -1;

      for (let i = 0; i < validLen; i++) {
        const w = window[i];
        const dstIdx = start + i;
        const rOff = SEGMENT_SAMPLES + i;

        outDrumsL[dstIdx] += stemData[drumsBase + i] * w;
        outDrumsR[dstIdx] += stemData[drumsBase + rOff] * w;

        outBassL[dstIdx] += stemData[bassBase + i] * w;
        outBassR[dstIdx] += stemData[bassBase + rOff] * w;

        outVocalsL[dstIdx] += stemData[vocalsBase + i] * w;
        outVocalsR[dstIdx] += stemData[vocalsBase + rOff] * w;

        if (guitarBase >= 0) {
          outGuitarL[dstIdx] += stemData[guitarBase + i] * w;
          outGuitarR[dstIdx] += stemData[guitarBase + rOff] * w;
        }

        // Merge piano into Otros so Otros contains Piano, Synths, FX & rest
        const pL = pianoBase >= 0 ? stemData[pianoBase + i] : 0;
        const pR = pianoBase >= 0 ? stemData[pianoBase + rOff] : 0;
        outOtherL[dstIdx] += (stemData[otherBase + i] + pL) * w;
        outOtherR[dstIdx] += (stemData[otherBase + rOff] + pR) * w;

        weightSum[dstIdx] += w;
      }

      // Free intermediate tensors promptly
      inputTensor.dispose?.();
      stemTensor.dispose?.();

      const doneChunks = c + 1;
      const frac = doneChunks / numChunks;
      const pct = Math.min(99, Math.max(1, Math.round(frac * 100)));
      const elapsedSec = (performance.now() - sepStartMs) / 1000;
      const eta =
        doneChunks < numChunks
          ? Math.max(1, Math.round((elapsedSec / doneChunks) * (numChunks - doneChunks)))
          : 1;

      postProgress({
        phase: "separating",
        percent: pct,
        message: `Separando tu canción... ${pct}% - usando tu computadora`,
        etaSeconds: eta,
        downloadingModel: false,
      });
    }

    // 3) Normalize overlap weights & restore original PyTorch Demucs gain scale
    const rescale = (arr: Float32Array) => {
      for (let i = 0; i < totalSamples; i++) {
        const w = weightSum[i] > 1e-6 ? weightSum[i] : 1;
        arr[i] = (arr[i] / w) * refStd + refMean * 0.2;
      }
    };

    // Note: restore refStd exactly (refMean for music audio is ~0; applying refStd preserves exact loudness)
    const restoreScale = (arr: Float32Array) => {
      for (let i = 0; i < totalSamples; i++) {
        const w = weightSum[i] > 1e-6 ? weightSum[i] : 1;
        arr[i] = Math.max(-1, Math.min(1, (arr[i] / w) * refStd));
      }
    };
    void rescale;

    restoreScale(outVocalsL);
    restoreScale(outVocalsR);
    restoreScale(outDrumsL);
    restoreScale(outDrumsR);
    restoreScale(outBassL);
    restoreScale(outBassR);
    restoreScale(outGuitarL);
    restoreScale(outGuitarR);
    restoreScale(outOtherL);
    restoreScale(outOtherR);

    const elapsedSeconds = Math.round(((performance.now() - sepStartMs) / 1000) * 10) / 10;

    self.postMessage(
      {
        type: "done",
        sampleRate: SAMPLE_RATE,
        elapsedSeconds,
        numThreads,
        stems: {
          vocals: { left: outVocalsL, right: outVocalsR },
          drums: { left: outDrumsL, right: outDrumsR },
          bass: { left: outBassL, right: outBassR },
          guitar: { left: outGuitarL, right: outGuitarR },
          other: { left: outOtherL, right: outOtherR },
        },
      },
      [
        outVocalsL.buffer,
        outVocalsR.buffer,
        outDrumsL.buffer,
        outDrumsR.buffer,
        outBassL.buffer,
        outBassR.buffer,
        outGuitarL.buffer,
        outGuitarR.buffer,
        outOtherL.buffer,
        outOtherR.buffer,
      ]
    );
  } catch (err) {
    const rawMsg = err instanceof Error ? err.message : String(err);
    let friendly = rawMsg;
    if (/memory|oom|out of memory|allocation failed|rangeerror/i.test(rawMsg)) {
      friendly =
        "El navegador se quedó sin memoria RAM para procesar este archivo. Probá con un archivo más corto, cerrá otras pestañas o usá una PC con más memoria.";
    } else if (/failed to fetch|networkerror/i.test(rawMsg)) {
      friendly =
        "No se pudo descargar el modelo de IA (~130 MB). Verificá tu conexión a internet la primera vez (luego funciona 100% offline).";
    }
    self.postMessage({ type: "error", error: friendly });
  }
};
