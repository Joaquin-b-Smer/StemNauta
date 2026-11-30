/**
 * Hybrid GPU (WebGPU) + CPU (Multithreaded WASM SIMD + Worker) Demucs Engine.
 *
 * Uses `aruiki/stemstudio-htdemucs-onnx` (MIT) 6-stem FP16 ONNX graphs built
 * specifically for `onnxruntime-web`:
 * - GPU (WebGPU): `htdemucs_6s.opt.fp16.istft.s2s.onnx.gzbin` (108.6 MB)
 *     Pre-optimized BEFORE FP16 + inverse-STFT statically folded -> ZERO
 *     `ConstantOfShape` crash, ZERO `NaN`, ~1.4s session build, ~30-60s for 4 min song!
 * - CPU (WASM Multithreaded fallback): `htdemucs_6s.opt.fp16w.onnx.gzbin` (108.8 MB)
 *     Low-heap WASM graph running across multiple CPU cores via `SharedArrayBuffer`!
 *
 * Single-pass 5 fixed stems (`Voz, Batería, Bajo, Guitarra, Otros [other+piano]`):
 * - Extracts all 5 stems from ONE neural forward pass per 7.8s segment (5x faster!).
 * - CPU handles normalization, overlap-add crossfade (1.0s) & streaming 16-bit Stereo
 *   WAV encoding (zero full-song Float32Arrays kept in worker RAM!).
 * - GPU (WebGPU) handles 100% of the neural inference (with automatic 1-shot fallback
 *   to CPU Multithreaded WASM if WebGPU is absent or fails).
 */

/// <reference lib="webworker" />

import type * as OrtTypes from "onnxruntime-web/wasm";
import {
  LOCAL_MODEL_URL,
  MODEL_APPROX_MB,
  WASM_MODEL_CACHE_KEY,
  WASM_MODEL_URL,
  WEBGPU_MODEL_CACHE_KEY,
  WEBGPU_MODEL_URL,
  inflateModelIfGzipped,
  loadCachedModelBuffer,
  saveCachedModelBuffer,
} from "../lib/model-cache";
import {
  buildStereoWavHeader,
  encodeInterleavedPcm16Slice,
} from "../lib/wav-codec";

const SAMPLE_RATE = 44100;
const SEGMENT_SAMPLES = 343980; // Exact HTDemucs ~7.8s segment @ 44.1 kHz
const OVERLAP_SAMPLES = 44100; // 1.0s smooth linear crossfade overlap
const STRIDE_SAMPLES = SEGMENT_SAMPLES - OVERLAP_SAMPLES; // 299,880 samples (~6.8s)

const ORT_WEBGPU_CDN_BASE =
  "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
const ORT_WEBGPU_CDN_MJS = `${ORT_WEBGPU_CDN_BASE}ort.webgpu.min.mjs`;

type ComputeBackend = "webgpu" | "wasm";
type StemKey = "vocals" | "drums" | "bass" | "guitar" | "other";

const STEM_KEYS: readonly StemKey[] = [
  "vocals",
  "drums",
  "bass",
  "guitar",
  "other",
];

interface SeparateMsg {
  type: "separate";
  left: Float32Array;
  right: Float32Array;
  preferredMode: "auto" | "cpu";
  ortWasmPath: string;
  baseUrl: string;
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

type OrtModule = typeof OrtTypes;

let cachedOrt: OrtModule | null = null;
let cachedSession: OrtTypes.InferenceSession | null = null;
let cachedBackend: ComputeBackend | null = null;
let cachedAdapterName: string | null = null;
let cachedThreads = 1;

function formatClock(seconds: number): string {
  const safe = Math.max(0, Math.round(seconds));
  const mins = Math.floor(safe / 60);
  const secs = safe % 60;
  return `${mins}:${secs.toString().padStart(2, "0")}`;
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

function postProgress(payload: {
  phase: "downloading" | "initializing" | "separating";
  percent: number;
  message: string;
  detail?: string;
  backend: ComputeBackend;
  adapterName?: string | null;
  cpuThreads?: number;
  etaSeconds: number | null;
  downloadingModel: boolean;
}) {
  self.postMessage({ type: "progress", ...payload });
}

/** Single-allocation streaming fetch (never doubles model memory in JS heap). */
async function fetchWithProgress(
  url: string,
  onProgress: (loaded: number, total: number, etaSec: number | null) => void
): Promise<ArrayBuffer> {
  const res = await fetch(url, { mode: "cors" });
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} al descargar el modelo de IA`);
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
        if (now - lastEmit >= 200 || loaded >= contentLength) {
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
    return offset === target.byteLength
      ? target.buffer
      : target.slice(0, offset).buffer;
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
  const merged = await new Blob(parts).arrayBuffer();
  parts.length = 0;
  return merged;
}

async function loadOrDownloadModelBytes(
  targetBackend: ComputeBackend,
  baseUrl: string,
  adapterName: string | null,
  cpuThreads: number
): Promise<Uint8Array> {
  const cacheKey =
    targetBackend === "webgpu" ? WEBGPU_MODEL_CACHE_KEY : WASM_MODEL_CACHE_KEY;
  const cdnUrl =
    targetBackend === "webgpu" ? WEBGPU_MODEL_URL : WASM_MODEL_URL;

  // 1) Try IndexedDB cache first (100% offline after first run!)
  const cached = await loadCachedModelBuffer(cacheKey);
  if (cached) {
    postProgress({
      phase: "initializing",
      percent: 12,
      message: "Cargando modelo Demucs desde caché local (100% offline)...",
      backend: targetBackend,
      adapterName,
      cpuThreads,
      etaSeconds: 2,
      downloadingModel: false,
    });
    return inflateModelIfGzipped(cached);
  }

  // 2) Try optional self-hosted ./models/demucs.onnx
  const localUrl = new URL(LOCAL_MODEL_URL, baseUrl).href;
  try {
    const head = await fetch(localUrl, { method: "HEAD" });
    const ct = head.headers.get("content-type") || "";
    const len = Number(head.headers.get("content-length") || 0);
    if (head.ok && !ct.includes("text/html") && (len === 0 || len > 20_000_000)) {
      const localBuf = await fetchWithProgress(localUrl, (loaded, total, eta) => {
        const denom = total > 0 ? total : MODEL_APPROX_MB * 1024 * 1024;
        const dlPct = Math.min(99, Math.max(1, Math.round((loaded / denom) * 100)));
        postProgress({
          phase: "downloading",
          percent: Math.round(2 + (dlPct / 100) * 16),
          message: `Descargando modelo Demucs local... ${dlPct}%`,
          backend: targetBackend,
          adapterName,
          cpuThreads,
          etaSeconds: eta,
          downloadingModel: true,
        });
      });
      if (localBuf.byteLength > 20_000_000) {
        await saveCachedModelBuffer(localBuf, cacheKey);
        return inflateModelIfGzipped(localBuf);
      }
    }
  } catch {
    // No local self-hosted model — download verified WebGPU/WASM model once
  }

  // 3) Download verified 6-stem FP16 model (~109 MB gzipped) ONCE and cache in IndexedDB
  postProgress({
    phase: "downloading",
    percent: 2,
    message: `Descargando modelo Demucs (${targetBackend === "webgpu" ? "WebGPU FP16" : "CPU WASM"})... 1%`,
    backend: targetBackend,
    adapterName,
    cpuThreads,
    etaSeconds: null,
    downloadingModel: true,
  });

  const downloaded = await fetchWithProgress(cdnUrl, (loaded, total, eta) => {
    const denom = total > 0 ? total : MODEL_APPROX_MB * 1024 * 1024;
    const dlPct = Math.min(99, Math.max(1, Math.round((loaded / denom) * 100)));
    const mbDone = (loaded / (1024 * 1024)).toFixed(1);
    const mbTot = (denom / (1024 * 1024)).toFixed(0);
    postProgress({
      phase: "downloading",
      percent: Math.round(2 + (dlPct / 100) * 16),
      message: `Descargando modelo Demucs... ${dlPct}% (${mbDone} / ${mbTot} MB)`,
      backend: targetBackend,
      adapterName,
      cpuThreads,
      etaSeconds: eta,
      downloadingModel: true,
    });
  });

  await saveCachedModelBuffer(downloaded, cacheKey);
  postProgress({
    phase: "initializing",
    percent: 18,
    message: "Descomprimiendo modelo Demucs en tu equipo...",
    backend: targetBackend,
    adapterName,
    cpuThreads,
    etaSeconds: 3,
    downloadingModel: false,
  });
  return inflateModelIfGzipped(downloaded);
}

async function loadWebGpuOrt(ortWasmPath: string): Promise<OrtModule> {
  const hasJspi =
    typeof WebAssembly === "object" &&
    typeof (WebAssembly as unknown as { Suspending?: unknown }).Suspending ===
      "function";

  if (hasJspi) {
    const ortJspi = (await import(
      "onnxruntime-web/jspi"
    )) as unknown as OrtModule;
    ortJspi.env.wasm.wasmPaths = {
      wasm: new URL("ort-wasm-simd-threaded.jspi.wasm", ortWasmPath).href,
    };
    ortJspi.env.wasm.numThreads = 1;
    ortJspi.env.wasm.proxy = false;
    ortJspi.env.wasm.simd = true;
    (ortJspi.env.wasm as unknown as { initTimeout?: number }).initTimeout = 0;
    return ortJspi;
  }

  // Non-JSPI Chrome with working WebGPU -> official asyncify WebGPU build from jsDelivr
  const ortGpu = (await import(
    /* @vite-ignore */ ORT_WEBGPU_CDN_MJS
  )) as unknown as OrtModule;
  ortGpu.env.wasm.wasmPaths = ORT_WEBGPU_CDN_BASE;
  ortGpu.env.wasm.numThreads = 1;
  ortGpu.env.wasm.proxy = false;
  ortGpu.env.wasm.simd = true;
  (ortGpu.env.wasm as unknown as { initTimeout?: number }).initTimeout = 0;
  return ortGpu;
}

async function createWasmMultithreadSession(
  ortWasmPath: string,
  baseUrl: string
): Promise<{
  ort: OrtModule;
  session: OrtTypes.InferenceSession;
  backend: ComputeBackend;
  adapterName: null;
  cpuThreads: number;
}> {
  const canMultithread =
    Boolean(self.crossOriginIsolated) && typeof SharedArrayBuffer !== "undefined";
  const cores = navigator.hardwareConcurrency || 4;
  const numThreads = canMultithread ? Math.min(4, Math.max(2, cores - 1)) : 1;

  let modelBytes: Uint8Array | null = await loadOrDownloadModelBytes(
    "wasm",
    baseUrl,
    null,
    numThreads
  );

  postProgress({
    phase: "initializing",
    percent: 19,
    message: `Preparando Demucs en CPU (${numThreads} ${numThreads === 1 ? "hilo" : "hilos"} WASM SIMD)...`,
    backend: "wasm",
    adapterName: null,
    cpuThreads: numThreads,
    etaSeconds: 4,
    downloadingModel: false,
  });

  const ortWasm = (await import(
    "onnxruntime-web/wasm"
  )) as unknown as OrtModule;

  // When multithreaded, ORT needs the directory prefix so pthread workers locate .mjs + .wasm
  if (numThreads > 1) {
    ortWasm.env.wasm.wasmPaths = ortWasmPath;
  } else {
    ortWasm.env.wasm.wasmPaths = {
      wasm: new URL("ort-wasm-simd-threaded.wasm", ortWasmPath).href,
    };
  }
  ortWasm.env.wasm.numThreads = numThreads;
  ortWasm.env.wasm.proxy = false;
  ortWasm.env.wasm.simd = true;
  (ortWasm.env.wasm as unknown as { initTimeout?: number }).initTimeout = 0;

  // `graphOptimizationLevel: "disabled"` keeps WASM heap lean (~1.2 GB) & avoids FP16 NaN
  const session = await ortWasm.InferenceSession.create(modelBytes, {
    executionProviders: ["wasm"],
    intraOpNumThreads: numThreads,
    interOpNumThreads: 1,
    enableCpuMemArena: false,
    enableMemPattern: false,
    graphOptimizationLevel: "disabled",
  });
  modelBytes = null;

  cachedOrt = ortWasm;
  cachedSession = session;
  cachedBackend = "wasm";
  cachedAdapterName = null;
  cachedThreads = numThreads;

  return {
    ort: ortWasm,
    session,
    backend: "wasm",
    adapterName: null,
    cpuThreads: numThreads,
  };
}

async function getOrCreateHybridSession(
  preferredMode: "auto" | "cpu",
  ortWasmPath: string,
  baseUrl: string
): Promise<{
  ort: OrtModule;
  session: OrtTypes.InferenceSession;
  backend: ComputeBackend;
  adapterName: string | null;
  cpuThreads: number;
}> {
  if (cachedSession && cachedOrt && cachedBackend) {
    if (preferredMode === "auto" || cachedBackend === "wasm") {
      return {
        ort: cachedOrt,
        session: cachedSession,
        backend: cachedBackend,
        adapterName: cachedAdapterName,
        cpuThreads: cachedThreads,
      };
    }
    try {
      await cachedSession.release();
    } catch {
      // ignore
    }
    cachedSession = null;
    cachedBackend = null;
  }

  // 1) Try GPU (WebGPU) FIRST whenever preferredMode === "auto" and adapter != null
  if (preferredMode === "auto") {
    let adapter: GPUAdapterLike | null = null;
    const navGpu = (self.navigator as unknown as NavigatorGpuLike)?.gpu;
    if (navGpu) {
      adapter = await navGpu.requestAdapter();
    }

    if (adapter) {
      const adapterName = await readAdapterName(adapter);
      try {
        let modelBytes: Uint8Array | null = await loadOrDownloadModelBytes(
          "webgpu",
          baseUrl,
          adapterName,
          navigator.hardwareConcurrency || 4
        );

        postProgress({
          phase: "initializing",
          percent: 19,
          message: `Compilando Demucs en tu GPU (${adapterName})...`,
          backend: "webgpu",
          adapterName,
          cpuThreads: navigator.hardwareConcurrency || 4,
          etaSeconds: 3,
          downloadingModel: false,
        });

        const ortGpu = await loadWebGpuOrt(ortWasmPath);
        // CRITICAL: model is ALREADY optimized before FP16 -> use graphOptimizationLevel: "disabled"
        // (gives ~1.4s WebGPU session build and prevents FP16 constant-folding NaN!)
        const session = await ortGpu.InferenceSession.create(modelBytes, {
          executionProviders: ["webgpu"],
          graphOptimizationLevel: "disabled",
        });
        modelBytes = null;

        cachedOrt = ortGpu;
        cachedSession = session;
        cachedBackend = "webgpu";
        cachedAdapterName = adapterName;
        cachedThreads = navigator.hardwareConcurrency || 4;

        return {
          ort: ortGpu,
          session,
          backend: "webgpu",
          adapterName,
          cpuThreads: cachedThreads,
        };
      } catch (gpuErr) {
        console.warn(
          "[StemNauta] WebGPU falló al inicializar, cambiando automáticamente a CPU Multihilo WASM:",
          gpuErr
        );
      }
    }
  }

  // 2) Multithreaded CPU WASM fallback (or explicit CPU mode)
  return createWasmMultithreadSession(ortWasmPath, baseUrl);
}

/**
 * Streaming 1-pass overlap-add writer for 1 stem directly into 16-bit Stereo PCM BlobParts.
 * Holds ONLY 1.0s of `prevTail` (~350 KB) in Float32 RAM per stem!
 */
class StreamingStemWavBuilder {
  private parts: BlobPart[];
  private prevTailL: Float32Array | null = null;
  private prevTailR: Float32Array | null = null;
  private crossL = new Float32Array(OVERLAP_SAMPLES);
  private crossR = new Float32Array(OVERLAP_SAMPLES);

  constructor(totalSamples: number, sampleRate: number) {
    this.parts = [buildStereoWavHeader(totalSamples, sampleRate)];
  }

  appendChunk(
    chunkIndex: number,
    numChunks: number,
    left: Float32Array,
    right: Float32Array,
    validLen: number,
    refStd: number
  ): void {
    const isFirst = chunkIndex === 0;
    const isLast = chunkIndex === numChunks - 1;

    if (numChunks === 1) {
      this.parts.push(
        encodeInterleavedPcm16Slice(left, right, 0, validLen, refStd)
      );
      return;
    }

    if (isFirst) {
      this.parts.push(
        encodeInterleavedPcm16Slice(left, right, 0, STRIDE_SAMPLES, refStd)
      );
      this.prevTailL = left.slice(STRIDE_SAMPLES, SEGMENT_SAMPLES);
      this.prevTailR = right.slice(STRIDE_SAMPLES, SEGMENT_SAMPLES);
      return;
    }

    const ovLen = Math.min(
      OVERLAP_SAMPLES,
      validLen,
      this.prevTailL ? this.prevTailL.length : 0
    );
    if (ovLen > 0 && this.prevTailL && this.prevTailR) {
      for (let i = 0; i < ovLen; i++) {
        const alpha = (i + 0.5) / ovLen;
        this.crossL[i] = this.prevTailL[i] * (1 - alpha) + left[i] * alpha;
        this.crossR[i] = this.prevTailR[i] * (1 - alpha) + right[i] * alpha;
      }
      this.parts.push(
        encodeInterleavedPcm16Slice(
          this.crossL,
          this.crossR,
          0,
          ovLen,
          refStd
        )
      );
    }

    if (isLast) {
      const rem = validLen - ovLen;
      if (rem > 0) {
        this.parts.push(
          encodeInterleavedPcm16Slice(left, right, ovLen, rem, refStd)
        );
      }
      this.prevTailL = null;
      this.prevTailR = null;
    } else {
      const mid = STRIDE_SAMPLES - ovLen;
      if (mid > 0) {
        this.parts.push(
          encodeInterleavedPcm16Slice(left, right, ovLen, mid, refStd)
        );
      }
      this.prevTailL = left.slice(STRIDE_SAMPLES, SEGMENT_SAMPLES);
      this.prevTailR = right.slice(STRIDE_SAMPLES, SEGMENT_SAMPLES);
    }
  }

  finalize(): Blob {
    const blob = new Blob(this.parts, { type: "audio/wav" });
    this.parts.length = 0;
    this.prevTailL = null;
    this.prevTailR = null;
    return blob;
  }
}

async function runFullSeparationPass(
  ortMod: OrtModule,
  session: OrtTypes.InferenceSession,
  backend: ComputeBackend,
  adapterName: string | null,
  cpuThreads: number,
  left: Float32Array,
  right: Float32Array,
  refMean: number,
  refStd: number
): Promise<Record<StemKey, Blob>> {
  const totalSamples = left.length;
  const totalSec = totalSamples / SAMPLE_RATE;

  const numChunks =
    totalSamples <= SEGMENT_SAMPLES
      ? 1
      : Math.ceil((totalSamples - SEGMENT_SAMPLES) / STRIDE_SAMPLES) + 1;

  const builders: Record<StemKey, StreamingStemWavBuilder> = {
    vocals: new StreamingStemWavBuilder(totalSamples, SAMPLE_RATE),
    drums: new StreamingStemWavBuilder(totalSamples, SAMPLE_RATE),
    bass: new StreamingStemWavBuilder(totalSamples, SAMPLE_RATE),
    guitar: new StreamingStemWavBuilder(totalSamples, SAMPLE_RATE),
    other: new StreamingStemWavBuilder(totalSamples, SAMPLE_RATE),
  };

  // Single reusable buffers (CPU prepares chunk -> GPU infers -> CPU extracts & encodes)
  const chunkBuf = new Float32Array(2 * SEGMENT_SAMPLES);
  const tmpL = new Float32Array(SEGMENT_SAMPLES);
  const tmpR = new Float32Array(SEGMENT_SAMPLES);

  const inputName = session.inputNames[0] || "mix";
  const outputName = session.outputNames[0] || "stems";
  const sepStartMs = performance.now();

  const engineTag =
    backend === "webgpu"
      ? `GPU WebGPU (${adapterName ?? "GPU"}) + CPU`
      : `CPU Multihilo (${cpuThreads} ${cpuThreads === 1 ? "hilo" : "hilos"})`;

  postProgress({
    phase: "separating",
    percent: 20,
    message: `Separando 5 pistas con ${engineTag}...`,
    detail: `Bloque 1/${numChunks} • 0:00 / ${formatClock(totalSec)}`,
    backend,
    adapterName,
    cpuThreads,
    etaSeconds: Math.max(
      3,
      Math.round(numChunks * (backend === "webgpu" ? 1.4 : 6))
    ),
    downloadingModel: false,
  });

  for (let c = 0; c < numChunks; c++) {
    const start = c * STRIDE_SAMPLES;
    const validLen = Math.min(SEGMENT_SAMPLES, totalSamples - start);

    // CPU: fill normalized [1, 2, 343980] segment
    chunkBuf.fill(0);
    for (let i = 0; i < validLen; i++) {
      chunkBuf[i] = (left[start + i] - refMean) / refStd;
      chunkBuf[SEGMENT_SAMPLES + i] = (right[start + i] - refMean) / refStd;
    }

    const inputTensor = new ortMod.Tensor("float32", chunkBuf, [
      1,
      2,
      SEGMENT_SAMPLES,
    ]);
    let outputs: Record<string, OrtTypes.Tensor> | null = null;

    try {
      outputs = await session.run({ [inputName]: inputTensor });
      const stemTensor = outputs[outputName] ?? Object.values(outputs)[0];
      if (!stemTensor) {
        throw new Error("Tensor de salida vacío en ONNX");
      }

      const stemData = (await stemTensor.getData()) as Float32Array;
      const dims = stemTensor.dims;
      const numStems = dims.length === 4 ? dims[1] : 4;
      const segStride = 2 * SEGMENT_SAMPLES;

      // Sanity check first chunk for NaN (guards against broken GPU drivers)
      if (c === 0) {
        const probe = stemData[0] + stemData[Math.min(1000, stemData.length - 1)];
        if (!Number.isFinite(probe)) {
          throw new Error("NaN_OUTPUT_DETECTED");
        }
      }

      // HTDemucs 6-stem order: [0:drums, 1:bass, 2:other, 3:vocals, 4:guitar, 5:piano]
      const extractAndAppend = (
        key: StemKey,
        idxA: number,
        idxB: number = -1
      ) => {
        if (idxA >= numStems) {
          tmpL.fill(0, 0, validLen);
          tmpR.fill(0, 0, validLen);
        } else {
          const baseA = idxA * segStride;
          const baseB = idxB >= 0 && idxB < numStems ? idxB * segStride : -1;
          for (let i = 0; i < validLen; i++) {
            const rOff = SEGMENT_SAMPLES + i;
            let lVal = stemData[baseA + i];
            let rVal = stemData[baseA + rOff];
            if (baseB >= 0) {
              lVal += stemData[baseB + i];
              rVal += stemData[baseB + rOff];
            }
            tmpL[i] = lVal;
            tmpR[i] = rVal;
          }
        }
        builders[key].appendChunk(c, numChunks, tmpL, tmpR, validLen, refStd);
      };

      extractAndAppend("vocals", 3);
      extractAndAppend("drums", 0);
      extractAndAppend("bass", 1);
      extractAndAppend("guitar", 4);
      // Merge piano (5) into Otros (2) so Otros contains Piano, Synths, FX & rest
      extractAndAppend("other", 2, 5);
    } finally {
      inputTensor.dispose?.();
      if (outputs) {
        for (const t of Object.values(outputs)) {
          t?.dispose?.();
        }
      }
    }

    const done = c + 1;
    const processedSec = Math.min(totalSec, (start + validLen) / SAMPLE_RATE);
    const pct = Math.min(96, Math.max(20, Math.round(20 + (done / numChunks) * 76)));
    const elapsedSec = (performance.now() - sepStartMs) / 1000;
    const eta =
      done < numChunks
        ? Math.max(1, Math.round((elapsedSec / done) * (numChunks - done)))
        : 1;

    postProgress({
      phase: "separating",
      percent: pct,
      message: `Separando 5 pistas con ${engineTag}... ${pct}%`,
      detail: `Bloque ${done}/${numChunks} • ${formatClock(processedSec)} / ${formatClock(totalSec)}`,
      backend,
      adapterName,
      cpuThreads,
      etaSeconds: eta,
      downloadingModel: false,
    });
  }

  const blobs = {} as Record<StemKey, Blob>;
  for (const k of STEM_KEYS) {
    blobs[k] = builders[k].finalize();
  }
  return blobs;
}

self.onmessage = async (evt: MessageEvent<SeparateMsg>) => {
  if (evt.data?.type !== "separate") return;

  try {
    const { left, right, preferredMode, ortWasmPath, baseUrl } = evt.data;
    const totalSamples = left.length;

    // CPU: compute PyTorch Demucs global normalization stats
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

    const sepStartMs = performance.now();
    let sessionInfo = await getOrCreateHybridSession(
      preferredMode,
      ortWasmPath,
      baseUrl
    );

    let stemWavBlobs: Record<StemKey, Blob>;
    try {
      stemWavBlobs = await runFullSeparationPass(
        sessionInfo.ort,
        sessionInfo.session,
        sessionInfo.backend,
        sessionInfo.adapterName,
        sessionInfo.cpuThreads,
        left,
        right,
        refMean,
        refStd
      );
    } catch (runErr) {
      // Automatic 1-shot fallback to CPU Multithreaded WASM if WebGPU failed mid-run
      if (sessionInfo.backend === "webgpu") {
        console.warn(
          "[StemNauta] WebGPU encontró un error durante la inferencia, cambiando a CPU Multihilo WASM:",
          runErr
        );
        try {
          await sessionInfo.session.release();
        } catch {
          // ignore
        }
        cachedSession = null;
        cachedBackend = null;

        sessionInfo = await createWasmMultithreadSession(ortWasmPath, baseUrl);
        stemWavBlobs = await runFullSeparationPass(
          sessionInfo.ort,
          sessionInfo.session,
          sessionInfo.backend,
          sessionInfo.adapterName,
          sessionInfo.cpuThreads,
          left,
          right,
          refMean,
          refStd
        );
      } else {
        throw runErr;
      }
    }

    const elapsedSeconds =
      Math.round(((performance.now() - sepStartMs) / 1000) * 10) / 10;

    self.postMessage({
      type: "done",
      sampleRate: SAMPLE_RATE,
      elapsedSeconds,
      backend: sessionInfo.backend,
      adapterName: sessionInfo.adapterName,
      cpuThreads: sessionInfo.cpuThreads,
      stemWavBlobs,
    });
  } catch (err) {
    const rawMsg = err instanceof Error ? err.message : String(err);
    let friendly = rawMsg;
    if (/failed to fetch|networkerror/i.test(rawMsg)) {
      friendly =
        "No se pudo descargar el modelo de IA (~109 MB). Verificá tu conexión a internet la primera vez (luego queda guardado en caché y funciona 100% offline).";
    }
    self.postMessage({ type: "error", error: friendly });
  }
};
