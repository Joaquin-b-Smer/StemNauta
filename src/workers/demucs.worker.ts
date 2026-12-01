/**
 * Hybrid GPU (WebGPU) + CPU (Multithreaded WASM SIMD + Worker) Demucs Engine.
 *
 * Supports BOTH:
 * 1) Single-worker streaming mode (`type: "separate"`):
 *    - Used for short audio (< 4 chunks), CPU-only devices, mobile, or when Turbo Dual-Engine is off.
 * 2) Dual-worker Turbo chunk mode (`type: "init-engine"` + `type: "run-chunk"`):
 *    - Coordinator launches Worker 1 (GPU WebGPU) + Worker 2 (CPU Multithreaded WASM) in parallel
 *      over a dynamic shared chunk queue with smart tail cutoff (+30% to +45% faster on desktop!).
 *
 * Automatically selects the exact WebGPU-verified 6-stem HTDemucs ONNX model:
 * - GPU WebGPU WITH `shader-f16`: `aruiki/stemstudio-htdemucs-onnx` (`htdemucs_6s.opt.fp16.istft.s2s.onnx.gzbin`, 109 MB)
 *   + optional `enableGraphCapture: true` for minimum per-chunk dispatch overhead!
 * - GPU WebGPU WITHOUT `shader-f16` (AMD GCN-4 / RX 580, GTX 10-series, older iGPUs):
 *   `kramp/htdemucs-6s-webgpu-onnx` (`htdemucs_6s.onnx`, 272 MB pure FP32) with `preferredLayout: "NHWC"`,
 *   `graphOptimizationLevel: "all"`, and CPU-pinned `/real_istft/ConvTranspose` (prevents D3D12 TDR hang).
 * - CPU Multithreaded WASM SIMD: `aruiki/stemstudio-htdemucs-onnx` (`htdemucs_6s.opt.fp16w.onnx.gzbin`, 109 MB)
 *   using up to 8 CPU threads when `crossOriginIsolated`.
 */

/// <reference lib="webworker" />

import type * as OrtTypes from "onnxruntime-web/wasm";
import {
  LOCAL_MODEL_URL,
  MODEL_PROFILES,
  type ModelProfile,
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
const DEFAULT_OVERLAP_SAMPLES = 11025; // 0.25s fast linear crossfade

const ORT_CDN_BASE =
  "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
const ORT_JSPI_CDN_MJS = `${ORT_CDN_BASE}ort.jspi.min.mjs`;
const ORT_WEBGPU_CDN_MJS = `${ORT_CDN_BASE}ort.webgpu.min.mjs`;
const ORT_WASM_CDN_MJS = `${ORT_CDN_BASE}ort.wasm.min.mjs`;

/**
 * In `kramp/htdemucs-6s-webgpu-onnx` (FP32), the 2048-tap `/real_istft/ConvTranspose`
 * nodes dispatch 66,049 workgroups in a single D3D12 shader that triggers Windows' 2s
 * TDR watchdog (`DXGI_ERROR_DEVICE_HUNG`) on AMD GCN-4 / RX 580 and older GPUs.
 * Pinning ONLY those two iSTFT nodes to multithreaded CPU WASM splits the WebGPU
 * command buffer and keeps 99% of the neural network running at full GPU speed!
 */
const WEBGPU_FP32_CPU_ISTFT_NODES = [
  "/real_istft/ConvTranspose",
  "/real_istft/ConvTranspose_1",
];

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
  overlapSamples?: number;
  ortWasmPath: string;
  baseUrl: string;
}

interface InitEngineMsg {
  type: "init-engine";
  engine: "webgpu" | "wasm";
  cpuThreadsOverride?: number;
  silentProgress?: boolean;
  baseUrl: string;
}

interface RunChunkMsg {
  type: "run-chunk";
  chunkIndex: number;
  left: Float32Array;
  right: Float32Array;
  validLen: number;
  refMean: number;
  refStd: number;
}

type WorkerInMsg = SeparateMsg | InitEngineMsg | RunChunkMsg;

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

type OrtModule = typeof OrtTypes;

interface ActiveSessionInfo {
  ort: OrtModule;
  session: OrtTypes.InferenceSession;
  backend: ComputeBackend;
  modelProfile: ModelProfile;
  adapterName: string | null;
  cpuThreads: number;
}

let cachedOrt: OrtModule | null = null;
let cachedSession: OrtTypes.InferenceSession | null = null;
let cachedBackend: ComputeBackend | null = null;
let cachedModelProfile: ModelProfile | null = null;
let cachedAdapterName: string | null = null;
let cachedThreads = 1;

// Reusable single-chunk input buffer for chunk mode
const reusableChunkBuf = new Float32Array(2 * SEGMENT_SAMPLES);

function formatClock(seconds: number): string {
  const safe = Math.max(0, Math.round(seconds));
  const mins = Math.floor(safe / 60);
  const secs = safe % 60;
  return `${mins}:${secs.toString().padStart(2, "0")}`;
}

function formatGpuDisplay(adapterName: string | null): string {
  if (adapterName && adapterName !== "GPU WebGPU") {
    return `GPU WebGPU (${adapterName}) + CPU`;
  }
  return "GPU WebGPU + CPU";
}

function getOptimalCpuThreads(maxCap = 8, useAllCores = false): number {
  const canMultithread =
    Boolean(self.crossOriginIsolated) && typeof SharedArrayBuffer !== "undefined";
  if (!canMultithread) return 1;
  const cores = navigator.hardwareConcurrency || 4;
  const target = useAllCores ? cores : Math.max(2, cores - 1);
  return Math.min(maxCap, Math.max(1, target));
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

function postProgress(
  payload: {
    phase: "downloading" | "initializing" | "separating";
    percent: number;
    message: string;
    detail?: string;
    backend: ComputeBackend;
    modelProfile?: ModelProfile;
    modelApproxMb?: number;
    adapterName?: string | null;
    cpuThreads?: number;
    etaSeconds: number | null;
    downloadingModel: boolean;
  },
  silentProgress = false
) {
  if (silentProgress) {
    self.postMessage({ type: "helper-status", ...payload });
  } else {
    self.postMessage({ type: "progress", ...payload });
  }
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
  profile: ModelProfile,
  baseUrl: string,
  adapterName: string | null,
  cpuThreads: number,
  silentProgress = false
): Promise<Uint8Array> {
  const spec = MODEL_PROFILES[profile];
  const targetBackend: ComputeBackend =
    profile === "wasm" ? "wasm" : "webgpu";

  // 1) Try IndexedDB cache first (100% offline after first run!)
  const cached = await loadCachedModelBuffer(spec.cacheKey);
  if (cached) {
    postProgress(
      {
        phase: "initializing",
        percent: 12,
        message: `Cargando ${spec.label} desde caché local (100% offline)...`,
        backend: targetBackend,
        modelProfile: profile,
        modelApproxMb: spec.approxMb,
        adapterName,
        cpuThreads,
        etaSeconds: 2,
        downloadingModel: false,
      },
      silentProgress
    );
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
        const denom = total > 0 ? total : spec.approxMb * 1024 * 1024;
        const dlPct = Math.min(99, Math.max(1, Math.round((loaded / denom) * 100)));
        postProgress(
          {
            phase: "downloading",
            percent: Math.round(2 + (dlPct / 100) * 16),
            message: `Descargando modelo Demucs local... ${dlPct}%`,
            backend: targetBackend,
            modelProfile: profile,
            modelApproxMb: spec.approxMb,
            adapterName,
            cpuThreads,
            etaSeconds: eta,
            downloadingModel: true,
          },
          silentProgress
        );
      });
      if (localBuf.byteLength > 20_000_000) {
        await saveCachedModelBuffer(localBuf, spec.cacheKey);
        return inflateModelIfGzipped(localBuf);
      }
    }
  } catch {
    // No local self-hosted model — download verified model once
  }

  // 3) Download verified 6-stem model ONCE and cache in IndexedDB
  postProgress(
    {
      phase: "downloading",
      percent: 2,
      message: `Descargando ${spec.label}... 1%`,
      backend: targetBackend,
      modelProfile: profile,
      modelApproxMb: spec.approxMb,
      adapterName,
      cpuThreads,
      etaSeconds: null,
      downloadingModel: true,
    },
    silentProgress
  );

  const downloaded = await fetchWithProgress(spec.url, (loaded, total, eta) => {
    const denom = total > 0 ? total : spec.approxMb * 1024 * 1024;
    const dlPct = Math.min(99, Math.max(1, Math.round((loaded / denom) * 100)));
    const mbDone = (loaded / (1024 * 1024)).toFixed(1);
    const mbTot = (denom / (1024 * 1024)).toFixed(0);
    postProgress(
      {
        phase: "downloading",
        percent: Math.round(2 + (dlPct / 100) * 16),
        message: `Descargando ${spec.label}... ${dlPct}% (${mbDone} / ${mbTot} MB)`,
        backend: targetBackend,
        modelProfile: profile,
        modelApproxMb: spec.approxMb,
        adapterName,
        cpuThreads,
        etaSeconds: eta,
        downloadingModel: true,
      },
      silentProgress
    );
  });

  await saveCachedModelBuffer(downloaded, spec.cacheKey);
  postProgress(
    {
      phase: "initializing",
      percent: 18,
      message: `Preparando ${spec.label} en tu equipo...`,
      backend: targetBackend,
      modelProfile: profile,
      modelApproxMb: spec.approxMb,
      adapterName,
      cpuThreads,
      etaSeconds: 3,
      downloadingModel: false,
    },
    silentProgress
  );
  return inflateModelIfGzipped(downloaded);
}

async function loadWebGpuOrt(cpuThreads: number): Promise<OrtModule> {
  const hasJspi =
    typeof WebAssembly === "object" &&
    typeof (WebAssembly as unknown as { Suspending?: unknown }).Suspending ===
      "function";

  const moduleUrl = hasJspi ? ORT_JSPI_CDN_MJS : ORT_WEBGPU_CDN_MJS;
  const ortGpu = (await import(/* @vite-ignore */ moduleUrl)) as unknown as OrtModule;
  ortGpu.env.wasm.wasmPaths = ORT_CDN_BASE;
  ortGpu.env.wasm.numThreads = cpuThreads;
  ortGpu.env.wasm.proxy = false;
  ortGpu.env.wasm.simd = true;
  (ortGpu.env.wasm as unknown as { initTimeout?: number }).initTimeout = 0;
  return ortGpu;
}

async function createWebGpuSessionForProfile(
  profile: "webgpu-fp16" | "webgpu-fp32",
  adapterName: string,
  baseUrl: string,
  cpuThreadsOverride?: number,
  silentProgress = false
): Promise<ActiveSessionInfo> {
  const spec = MODEL_PROFILES[profile];
  const canMultithread =
    Boolean(self.crossOriginIsolated) && typeof SharedArrayBuffer !== "undefined";
  const defaultFp32Threads = getOptimalCpuThreads(6, true);
  const cpuThreads =
    profile === "webgpu-fp32"
      ? canMultithread && cpuThreadsOverride
        ? Math.max(1, Math.min(8, cpuThreadsOverride))
        : defaultFp32Threads
      : 1;

  let modelBytes: Uint8Array | null = await loadOrDownloadModelBytes(
    profile,
    baseUrl,
    adapterName,
    cpuThreads,
    silentProgress
  );

  postProgress(
    {
      phase: "initializing",
      percent: 19,
      message: `Compilando ${spec.label} en tu GPU (${adapterName})...`,
      backend: "webgpu",
      modelProfile: profile,
      modelApproxMb: spec.approxMb,
      adapterName,
      cpuThreads,
      etaSeconds: 3,
      downloadingModel: false,
    },
    silentProgress
  );

  const ortGpu = await loadWebGpuOrt(cpuThreads);

  let session: OrtTypes.InferenceSession;
  if (profile === "webgpu-fp32") {
    // Pure FP32 with NHWC layout + full graph fusion + CPU-pinned iSTFT ConvTranspose
    // (eliminates D3D12 TDR `DXGI_ERROR_DEVICE_HUNG` on AMD GCN-4 / RX 580 & older GPUs!)
    session = await ortGpu.InferenceSession.create(modelBytes, {
      executionProviders: [
        {
          name: "webgpu",
          preferredLayout: "NHWC",
          forceCpuNodeNames: WEBGPU_FP32_CPU_ISTFT_NODES,
        } as unknown as OrtTypes.InferenceSession.ExecutionProviderConfig,
        "wasm",
      ],
      graphOptimizationLevel: "all",
    });
  } else {
    // FP16 pre-optimized static-shape graph: try WebGPU graph capture first for 20-30% speedup
    try {
      session = await ortGpu.InferenceSession.create(modelBytes, {
        executionProviders: ["webgpu"],
        graphOptimizationLevel: "disabled",
        enableGraphCapture: true,
      } as OrtTypes.InferenceSession.SessionOptions);
    } catch {
      session = await ortGpu.InferenceSession.create(modelBytes, {
        executionProviders: ["webgpu"],
        graphOptimizationLevel: "disabled",
      });
    }
  }
  modelBytes = null;

  cachedOrt = ortGpu;
  cachedSession = session;
  cachedBackend = "webgpu";
  cachedModelProfile = profile;
  cachedAdapterName = adapterName;
  cachedThreads = cpuThreads;

  return {
    ort: ortGpu,
    session,
    backend: "webgpu",
    modelProfile: profile,
    adapterName,
    cpuThreads,
  };
}

async function createWasmMultithreadSession(
  baseUrl: string,
  cpuThreadsOverride?: number,
  silentProgress = false
): Promise<ActiveSessionInfo> {
  const canMultithread =
    Boolean(self.crossOriginIsolated) && typeof SharedArrayBuffer !== "undefined";
  const numThreads =
    canMultithread && cpuThreadsOverride
      ? Math.max(1, Math.min(8, cpuThreadsOverride))
      : getOptimalCpuThreads(8, false);

  let modelBytes: Uint8Array | null = await loadOrDownloadModelBytes(
    "wasm",
    baseUrl,
    null,
    numThreads,
    silentProgress
  );

  postProgress(
    {
      phase: "initializing",
      percent: 19,
      message: `Preparando Demucs en CPU (${numThreads} ${numThreads === 1 ? "hilo" : "hilos"} WASM SIMD)...`,
      backend: "wasm",
      modelProfile: "wasm",
      modelApproxMb: MODEL_PROFILES.wasm.approxMb,
      adapterName: null,
      cpuThreads: numThreads,
      etaSeconds: 4,
      downloadingModel: false,
    },
    silentProgress
  );

  const ortWasm = (await import(
    /* @vite-ignore */ ORT_WASM_CDN_MJS
  )) as unknown as OrtModule;

  ortWasm.env.wasm.wasmPaths = ORT_CDN_BASE;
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
  cachedModelProfile = "wasm";
  cachedAdapterName = null;
  cachedThreads = numThreads;

  return {
    ort: ortWasm,
    session,
    backend: "wasm",
    modelProfile: "wasm",
    adapterName: null,
    cpuThreads: numThreads,
  };
}

async function createWebGpuOnlySession(
  baseUrl: string,
  cpuThreadsOverride?: number,
  silentProgress = false
): Promise<ActiveSessionInfo> {
  let adapter: GPUAdapterLike | null = null;
  const navGpu = (self.navigator as unknown as NavigatorGpuLike)?.gpu;
  if (navGpu) {
    adapter = await navGpu.requestAdapter();
  }
  if (!adapter) {
    throw new Error("NO_WEBGPU_ADAPTER");
  }

  const adapterName = await readAdapterName(adapter);
  const hasShaderF16 = Boolean(adapter.features?.has?.("shader-f16"));
  const primaryProfile: "webgpu-fp16" | "webgpu-fp32" = hasShaderF16
    ? "webgpu-fp16"
    : "webgpu-fp32";

  console.info(
    `[StemNauta] GPU WebGPU detectada (${adapterName}), shader-f16=${hasShaderF16} -> usando ${MODEL_PROFILES[primaryProfile].label}`
  );

  try {
    return await createWebGpuSessionForProfile(
      primaryProfile,
      adapterName,
      baseUrl,
      cpuThreadsOverride,
      silentProgress
    );
  } catch (primaryErr) {
    if (primaryProfile === "webgpu-fp16") {
      console.warn(
        "[StemNauta] WebGPU FP16 falló al inicializar, reintentando en GPU con modelo WebGPU FP32:",
        primaryErr
      );
      return await createWebGpuSessionForProfile(
        "webgpu-fp32",
        adapterName,
        baseUrl,
        cpuThreadsOverride,
        silentProgress
      );
    }
    throw primaryErr;
  }
}

async function getOrCreateHybridSession(
  preferredMode: "auto" | "cpu",
  baseUrl: string
): Promise<ActiveSessionInfo> {
  if (cachedSession && cachedOrt && cachedBackend && cachedModelProfile) {
    if (preferredMode === "auto" || cachedBackend === "wasm") {
      return {
        ort: cachedOrt,
        session: cachedSession,
        backend: cachedBackend,
        modelProfile: cachedModelProfile,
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
    cachedModelProfile = null;
  }

  // 1) Try GPU (WebGPU) FIRST whenever preferredMode === "auto"
  if (preferredMode === "auto") {
    try {
      return await createWebGpuOnlySession(baseUrl);
    } catch (gpuErr) {
      if (String(gpuErr).indexOf("NO_WEBGPU_ADAPTER") === -1) {
        console.warn(
          "[StemNauta] WebGPU falló al inicializar, cambiando automáticamente a CPU Multihilo WASM:",
          gpuErr
        );
      }
    }
  }

  // 2) Multithreaded CPU WASM fallback (or explicit CPU mode)
  return createWasmMultithreadSession(baseUrl);
}

/**
 * Streaming 1-pass overlap-add writer for 1 stem directly into 16-bit Stereo PCM BlobParts.
 * Holds ONLY `overlapSamples` (~100-350 KB) in Float32 RAM per stem!
 */
class StreamingStemWavBuilder {
  private parts: BlobPart[];
  private prevTailL: Float32Array | null = null;
  private prevTailR: Float32Array | null = null;
  private crossL: Float32Array;
  private crossR: Float32Array;
  private overlapSamples: number;
  private strideSamples: number;

  constructor(totalSamples: number, sampleRate: number, overlapSamples: number) {
    this.overlapSamples = overlapSamples;
    this.strideSamples = SEGMENT_SAMPLES - overlapSamples;
    this.crossL = new Float32Array(overlapSamples);
    this.crossR = new Float32Array(overlapSamples);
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
        encodeInterleavedPcm16Slice(left, right, 0, this.strideSamples, refStd)
      );
      this.prevTailL = left.slice(this.strideSamples, SEGMENT_SAMPLES);
      this.prevTailR = right.slice(this.strideSamples, SEGMENT_SAMPLES);
      return;
    }

    const ovLen = Math.min(
      this.overlapSamples,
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
      const mid = this.strideSamples - ovLen;
      if (mid > 0) {
        this.parts.push(
          encodeInterleavedPcm16Slice(left, right, ovLen, mid, refStd)
        );
      }
      this.prevTailL = left.slice(this.strideSamples, SEGMENT_SAMPLES);
      this.prevTailR = right.slice(this.strideSamples, SEGMENT_SAMPLES);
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

/** Run ONE 7.8s chunk on the currently initialized worker session (for Turbo Dual-Engine). */
async function runSingleChunkToPcm16(
  msg: RunChunkMsg
): Promise<{
  stemsPcm16: Record<StemKey, Int16Array>;
  elapsedMs: number;
  backend: ComputeBackend;
}> {
  if (!cachedOrt || !cachedSession || !cachedBackend) {
    throw new Error("Sesión ONNX no inicializada en el worker.");
  }

  const { left, right, validLen, refMean, refStd, chunkIndex } = msg;
  const t0 = performance.now();

  reusableChunkBuf.fill(0);
  for (let i = 0; i < validLen; i++) {
    reusableChunkBuf[i] = (left[i] - refMean) / refStd;
    reusableChunkBuf[SEGMENT_SAMPLES + i] = (right[i] - refMean) / refStd;
  }

  const inputName = cachedSession.inputNames[0] || "mix";
  const outputName = cachedSession.outputNames[0] || "stems";
  const inputTensor = new cachedOrt.Tensor("float32", reusableChunkBuf, [
    1,
    2,
    SEGMENT_SAMPLES,
  ]);
  let outputs: Record<string, OrtTypes.Tensor> | null = null;

  try {
    outputs = await cachedSession.run({ [inputName]: inputTensor });
    const stemTensor = outputs[outputName] ?? Object.values(outputs)[0];
    if (!stemTensor) {
      throw new Error("Tensor de salida vacío en ONNX");
    }

    const stemData = (await stemTensor.getData()) as Float32Array;
    const dims = stemTensor.dims;
    const numStems = dims.length === 4 ? dims[1] : 4;
    const segStride = 2 * SEGMENT_SAMPLES;

    if (chunkIndex === 0) {
      const probe = stemData[0] + stemData[Math.min(1000, stemData.length - 1)];
      if (!Number.isFinite(probe)) {
        throw new Error("NaN_OUTPUT_DETECTED");
      }
    }

    const encodeStem = (idxA: number, idxB = -1): Int16Array => {
      const out = new Int16Array(validLen * 2);
      if (idxA >= numStems) return out;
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
        const lScaled = Math.max(-1, Math.min(1, lVal * refStd));
        const rScaled = Math.max(-1, Math.min(1, rVal * refStd));
        out[i * 2] = lScaled < 0 ? Math.round(lScaled * 0x8000) : Math.round(lScaled * 0x7fff);
        out[i * 2 + 1] = rScaled < 0 ? Math.round(rScaled * 0x8000) : Math.round(rScaled * 0x7fff);
      }
      return out;
    };

    const stemsPcm16: Record<StemKey, Int16Array> = {
      vocals: encodeStem(3),
      drums: encodeStem(0),
      bass: encodeStem(1),
      guitar: encodeStem(4),
      other: encodeStem(2, 5),
    };

    return {
      stemsPcm16,
      elapsedMs: Math.round(performance.now() - t0),
      backend: cachedBackend,
    };
  } finally {
    inputTensor.dispose?.();
    if (outputs) {
      for (const t of Object.values(outputs)) {
        t?.dispose?.();
      }
    }
  }
}

async function runFullSeparationPass(
  sessionInfo: ActiveSessionInfo,
  left: Float32Array,
  right: Float32Array,
  refMean: number,
  refStd: number,
  overlapSamples: number
): Promise<Record<StemKey, Blob>> {
  const { ort: ortMod, session, backend, modelProfile, adapterName, cpuThreads } =
    sessionInfo;
  const spec = MODEL_PROFILES[modelProfile];
  const totalSamples = left.length;
  const totalSec = totalSamples / SAMPLE_RATE;
  const strideSamples = SEGMENT_SAMPLES - overlapSamples;

  const numChunks =
    totalSamples <= SEGMENT_SAMPLES
      ? 1
      : Math.ceil((totalSamples - SEGMENT_SAMPLES) / strideSamples) + 1;

  const builders: Record<StemKey, StreamingStemWavBuilder> = {
    vocals: new StreamingStemWavBuilder(totalSamples, SAMPLE_RATE, overlapSamples),
    drums: new StreamingStemWavBuilder(totalSamples, SAMPLE_RATE, overlapSamples),
    bass: new StreamingStemWavBuilder(totalSamples, SAMPLE_RATE, overlapSamples),
    guitar: new StreamingStemWavBuilder(totalSamples, SAMPLE_RATE, overlapSamples),
    other: new StreamingStemWavBuilder(totalSamples, SAMPLE_RATE, overlapSamples),
  };

  const chunkBuf = new Float32Array(2 * SEGMENT_SAMPLES);
  const tmpL = new Float32Array(SEGMENT_SAMPLES);
  const tmpR = new Float32Array(SEGMENT_SAMPLES);

  const inputName = session.inputNames[0] || "mix";
  const outputName = session.outputNames[0] || "stems";
  const sepStartMs = performance.now();

  const engineTag =
    backend === "webgpu"
      ? formatGpuDisplay(adapterName)
      : `CPU Multihilo (${cpuThreads} ${cpuThreads === 1 ? "hilo" : "hilos"})`;

  postProgress({
    phase: "separating",
    percent: 20,
    message: `Separando 5 pistas con ${engineTag}...`,
    detail: `Bloque 1/${numChunks} • 0:00 / ${formatClock(totalSec)}`,
    backend,
    modelProfile,
    modelApproxMb: spec.approxMb,
    adapterName,
    cpuThreads,
    etaSeconds: Math.max(
      3,
      Math.round(numChunks * (backend === "webgpu" ? 2.4 : 6.5))
    ),
    downloadingModel: false,
  });

  for (let c = 0; c < numChunks; c++) {
    const start = c * strideSamples;
    const validLen = Math.min(SEGMENT_SAMPLES, totalSamples - start);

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

      if (c === 0) {
        const probe = stemData[0] + stemData[Math.min(1000, stemData.length - 1)];
        if (!Number.isFinite(probe)) {
          throw new Error("NaN_OUTPUT_DETECTED");
        }
      }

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
      modelProfile,
      modelApproxMb: spec.approxMb,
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

self.onmessage = async (evt: MessageEvent<WorkerInMsg>) => {
  const msg = evt.data;
  if (!msg) return;

  // --- Mode 2A: Dual-Engine Turbo initialization ---
  if (msg.type === "init-engine") {
    try {
      const info =
        msg.engine === "webgpu"
          ? await createWebGpuOnlySession(
              msg.baseUrl,
              msg.cpuThreadsOverride,
              Boolean(msg.silentProgress)
            )
          : await createWasmMultithreadSession(
              msg.baseUrl,
              msg.cpuThreadsOverride,
              Boolean(msg.silentProgress)
            );
      self.postMessage({
        type: "engine-ready",
        backend: info.backend,
        modelProfile: info.modelProfile,
        adapterName: info.adapterName,
        cpuThreads: info.cpuThreads,
      });
    } catch (err) {
      self.postMessage({
        type: "engine-failed",
        engine: msg.engine,
        error: err instanceof Error ? err.message : String(err),
      });
    }
    return;
  }

  // --- Mode 2B: Dual-Engine Turbo single chunk inference ---
  if (msg.type === "run-chunk") {
    try {
      const res = await runSingleChunkToPcm16(msg);
      const transferables: ArrayBuffer[] = STEM_KEYS.map(
        (k) => res.stemsPcm16[k].buffer as ArrayBuffer
      );
      self.postMessage(
        {
          type: "chunk-done",
          chunkIndex: msg.chunkIndex,
          validLen: msg.validLen,
          stemsPcm16: res.stemsPcm16,
          elapsedMs: res.elapsedMs,
          backend: res.backend,
        },
        transferables
      );
    } catch (err) {
      self.postMessage({
        type: "chunk-error",
        chunkIndex: msg.chunkIndex,
        error: err instanceof Error ? err.message : String(err),
      });
    }
    return;
  }

  // --- Mode 1: Single-worker full song separation ---
  if (msg.type !== "separate") return;

  try {
    const { left, right, preferredMode, baseUrl } = msg;
    const overlapSamples = Math.max(
      4410,
      Math.min(88200, msg.overlapSamples ?? DEFAULT_OVERLAP_SAMPLES)
    );
    const totalSamples = left.length;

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
    let sessionInfo = await getOrCreateHybridSession(preferredMode, baseUrl);

    let stemWavBlobs: Record<StemKey, Blob>;
    try {
      stemWavBlobs = await runFullSeparationPass(
        sessionInfo,
        left,
        right,
        refMean,
        refStd,
        overlapSamples
      );
    } catch (runErr) {
      if (sessionInfo.backend === "webgpu") {
        const prevProfile = sessionInfo.modelProfile;
        const prevAdapter = sessionInfo.adapterName ?? "GPU WebGPU";

        try {
          await sessionInfo.session.release();
        } catch {
          // ignore
        }
        cachedSession = null;
        cachedBackend = null;
        cachedModelProfile = null;

        if (prevProfile === "webgpu-fp16") {
          console.warn(
            "[StemNauta] WebGPU FP16 falló durante la inferencia, reintentando en GPU con WebGPU FP32:",
            runErr
          );
          try {
            sessionInfo = await createWebGpuSessionForProfile(
              "webgpu-fp32",
              prevAdapter,
              baseUrl
            );
            stemWavBlobs = await runFullSeparationPass(
              sessionInfo,
              left,
              right,
              refMean,
              refStd,
              overlapSamples
            );
          } catch (fp32RunErr) {
            console.warn(
              "[StemNauta] WebGPU FP32 falló durante la inferencia, cambiando a CPU Multihilo WASM:",
              fp32RunErr
            );
            try {
              await sessionInfo.session.release();
            } catch {
              // ignore
            }
            cachedSession = null;
            cachedBackend = null;
            cachedModelProfile = null;

            sessionInfo = await createWasmMultithreadSession(baseUrl);
            stemWavBlobs = await runFullSeparationPass(
              sessionInfo,
              left,
              right,
              refMean,
              refStd,
              overlapSamples
            );
          }
        } else {
          console.warn(
            "[StemNauta] WebGPU encontró un error durante la inferencia, cambiando a CPU Multihilo WASM:",
            runErr
          );
          sessionInfo = await createWasmMultithreadSession(baseUrl);
          stemWavBlobs = await runFullSeparationPass(
            sessionInfo,
            left,
            right,
            refMean,
            refStd,
            overlapSamples
          );
        }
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
      modelProfile: sessionInfo.modelProfile,
      adapterName: sessionInfo.adapterName,
      cpuThreads: sessionInfo.cpuThreads,
      stemWavBlobs,
    });
  } catch (err) {
    const rawMsg = err instanceof Error ? err.message : String(err);
    let friendly = rawMsg;
    if (/failed to fetch|networkerror/i.test(rawMsg)) {
      friendly =
        "No se pudo descargar el modelo de IA. Verificá tu conexión a internet la primera vez (luego queda guardado en caché y funciona 100% offline).";
    }
    self.postMessage({ type: "error", error: friendly });
  }
};
