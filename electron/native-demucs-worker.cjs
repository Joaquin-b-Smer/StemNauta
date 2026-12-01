/**
 * Native C++ ONNX Runtime (`onnxruntime-node`) Worker Thread for StemNauta Desktop.
 *
 * Runs inside Node `worker_threads` spawned by `electron/main.cjs` so the UI stays 60fps
 * and cancellation terminates immediately.
 *
 * 3-tier automatic native hardware acceleration (zero Python, zero CUDA install required):
 * 1. GPU WITH `shader-f16` (RTX/GTX 16+, AMD RX 6000+, Intel Xe, Apple Silicon):
 *    Native C++ Dawn WebGPU + `htdemucs_6s.opt.fp16.istft.s2s.onnx` (109 MB).
 * 2. GPU WITHOUT `shader-f16` (AMD RX 400/500, GTX 10-series, older iGPUs):
 *    Native C++ Dawn WebGPU (`preferredLayout: "NHWC"`) + Native C++ AVX2 CPU for
 *    `/real_istft/ConvTranspose` (`htdemucs_6s_fp32.onnx`, 272 MB) -> 1.75s/chunk on RX 580!
 * 3. CPU-only (generic laptops / PCs without WebGPU):
 *    Native C++ AVX2 multithreaded CPU (all cores up to 8 threads) + `htdemucs_6s_fp16w.onnx`
 *    (109 MB) -> 2x-3x faster than browser WASM, 0.33s startup!
 */

const fs = require("fs");
const os = require("os");
const path = require("path");
const zlib = require("zlib");
const { parentPort, workerData } = require("worker_threads");
const ort = require("onnxruntime-node");

const SAMPLE_RATE = 44100;
const SEGMENT_SAMPLES = 343980;
const STEM_KEYS = ["vocals", "drums", "bass", "guitar", "other"];

const WEBGPU_FP32_CPU_ISTFT_NODES = [
  "/real_istft/ConvTranspose",
  "/real_istft/ConvTranspose_1",
];

const NATIVE_PROFILES = {
  "webgpu-fp16": {
    id: "webgpu-fp16",
    filename: "htdemucs_6s_webgpu_fp16.onnx",
    url: "https://huggingface.co/aruiki/stemstudio-htdemucs-onnx/resolve/main/htdemucs_6s.opt.fp16.istft.s2s.onnx.gzbin",
    approxMb: 109,
    label: "Demucs 6s Nativo GPU FP16",
  },
  "webgpu-fp32": {
    id: "webgpu-fp32",
    filename: "htdemucs_6s_webgpu_fp32.onnx",
    url: "https://huggingface.co/kramp/htdemucs-6s-webgpu-onnx/resolve/main/htdemucs_6s.onnx",
    approxMb: 272,
    label: "Demucs 6s Nativo GPU FP32",
  },
  cpu: {
    id: "cpu",
    filename: "htdemucs_6s_cpu_fp16w.onnx",
    url: "https://huggingface.co/aruiki/stemstudio-htdemucs-onnx/resolve/main/htdemucs_6s.opt.fp16w.onnx.gzbin",
    approxMb: 109,
    label: "Demucs 6s Nativo CPU AVX2",
  },
};

function formatClock(seconds) {
  const safe = Math.max(0, Math.round(seconds));
  const mins = Math.floor(safe / 60);
  const secs = safe % 60;
  return `${mins}:${secs.toString().padStart(2, "0")}`;
}

function buildStereoWavHeader(numSamples, sampleRate) {
  const blockAlign = 4;
  const dataBytes = numSamples * blockAlign;
  const buf = Buffer.alloc(44);
  buf.write("RIFF", 0, "ascii");
  buf.writeUInt32LE(36 + dataBytes, 4);
  buf.write("WAVE", 8, "ascii");
  buf.write("fmt ", 12, "ascii");
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(2, 22);
  buf.writeUInt32LE(sampleRate, 24);
  buf.writeUInt32LE(sampleRate * blockAlign, 28);
  buf.writeUInt16LE(blockAlign, 32);
  buf.writeUInt16LE(16, 34);
  buf.write("data", 36, "ascii");
  buf.writeUInt32LE(dataBytes, 40);
  return buf;
}

function encodeInterleavedPcm16(left, right, startIdx, length, scale) {
  const buf = Buffer.allocUnsafe(length * 4);
  let pos = 0;
  for (let i = 0; i < length; i++) {
    const idx = startIdx + i;
    const l = Math.max(-1, Math.min(1, left[idx] * scale));
    const r = Math.max(-1, Math.min(1, right[idx] * scale));
    buf.writeInt16LE(l < 0 ? Math.round(l * 0x8000) : Math.round(l * 0x7fff), pos);
    pos += 2;
    buf.writeInt16LE(r < 0 ? Math.round(r * 0x8000) : Math.round(r * 0x7fff), pos);
    pos += 2;
  }
  return buf;
}

class NativeStemWavBuilder {
  constructor(totalSamples, sampleRate, overlapSamples) {
    this.overlapSamples = overlapSamples;
    this.strideSamples = SEGMENT_SAMPLES - overlapSamples;
    this.crossL = new Float32Array(overlapSamples);
    this.crossR = new Float32Array(overlapSamples);
    this.prevTailL = null;
    this.prevTailR = null;
    this.parts = [buildStereoWavHeader(totalSamples, sampleRate)];
  }

  appendChunk(chunkIndex, numChunks, left, right, validLen, refStd) {
    const isFirst = chunkIndex === 0;
    const isLast = chunkIndex === numChunks - 1;

    if (numChunks === 1) {
      this.parts.push(encodeInterleavedPcm16(left, right, 0, validLen, refStd));
      return;
    }

    if (isFirst) {
      this.parts.push(encodeInterleavedPcm16(left, right, 0, this.strideSamples, refStd));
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
      this.parts.push(encodeInterleavedPcm16(this.crossL, this.crossR, 0, ovLen, refStd));
    }

    if (isLast) {
      const rem = validLen - ovLen;
      if (rem > 0) {
        this.parts.push(encodeInterleavedPcm16(left, right, ovLen, rem, refStd));
      }
      this.prevTailL = null;
      this.prevTailR = null;
    } else {
      const mid = this.strideSamples - ovLen;
      if (mid > 0) {
        this.parts.push(encodeInterleavedPcm16(left, right, ovLen, mid, refStd));
      }
      this.prevTailL = left.slice(this.strideSamples, SEGMENT_SAMPLES);
      this.prevTailR = right.slice(this.strideSamples, SEGMENT_SAMPLES);
    }
  }

  finalize() {
    const merged = Buffer.concat(this.parts);
    this.parts.length = 0;
    this.prevTailL = null;
    this.prevTailR = null;
    return new Uint8Array(merged.buffer, merged.byteOffset, merged.byteLength);
  }
}

function sendProgress(payload) {
  parentPort.postMessage({ type: "progress", ...payload });
}

async function ensureModelOnDisk(profileId, modelsDir, backend, adapterName, cpuThreads) {
  const spec = NATIVE_PROFILES[profileId];
  fs.mkdirSync(modelsDir, { recursive: true });
  const targetPath = path.join(modelsDir, spec.filename);

  if (fs.existsSync(targetPath) && fs.statSync(targetPath).size > 20_000_000) {
    sendProgress({
      phase: "initializing",
      percent: 12,
      message: `Cargando ${spec.label} desde tu disco SSD (100% offline)...`,
      backend,
      modelProfile: profileId === "cpu" ? "wasm" : profileId,
      modelApproxMb: spec.approxMb,
      adapterName,
      cpuThreads,
      etaSeconds: 1,
      downloadingModel: false,
    });
    return targetPath;
  }

  sendProgress({
    phase: "downloading",
    percent: 2,
    message: `Descargando ${spec.label}... 1%`,
    backend,
    modelProfile: profileId === "cpu" ? "wasm" : profileId,
    modelApproxMb: spec.approxMb,
    adapterName,
    cpuThreads,
    etaSeconds: null,
    downloadingModel: true,
  });

  const res = await fetch(spec.url);
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} al descargar ${spec.label}`);
  }

  const contentLength = Number(res.headers.get("content-length") || 0);
  const tmpRawPath = `${targetPath}.download.tmp`;
  const writer = fs.createWriteStream(tmpRawPath);

  const startMs = Date.now();
  let loaded = 0;
  let lastEmit = 0;
  let magic = null;

  try {
    const reader = res.body.getReader();
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value) {
        if (!magic && value.byteLength >= 2) {
          magic = [value[0], value[1]];
        }
        writer.write(Buffer.from(value.buffer, value.byteOffset, value.byteLength));
        loaded += value.byteLength;
        const now = Date.now();
        if (now - lastEmit >= 200 || (contentLength > 0 && loaded >= contentLength)) {
          lastEmit = now;
          const denom = contentLength > 0 ? contentLength : spec.approxMb * 1024 * 1024;
          const dlPct = Math.min(99, Math.max(1, Math.round((loaded / denom) * 100)));
          const elapsedSec = Math.max(0.1, (now - startMs) / 1000);
          const speedBps = loaded / elapsedSec;
          const eta =
            speedBps > 0 && denom > loaded
              ? Math.max(1, Math.round((denom - loaded) / speedBps))
              : 1;
          sendProgress({
            phase: "downloading",
            percent: Math.round(2 + (dlPct / 100) * 16),
            message: `Descargando ${spec.label}... ${dlPct}% (${(loaded / 1048576).toFixed(1)} / ${(denom / 1048576).toFixed(0)} MB)`,
            backend,
            modelProfile: profileId === "cpu" ? "wasm" : profileId,
            modelApproxMb: spec.approxMb,
            adapterName,
            cpuThreads,
            etaSeconds: eta,
            downloadingModel: true,
          });
        }
      }
    }
    await new Promise((resolve, reject) => {
      writer.end((err) => (err ? reject(err) : resolve()));
    });

    const isGzipped = magic && magic[0] === 0x1f && magic[1] === 0x8b;
    if (isGzipped) {
      sendProgress({
        phase: "initializing",
        percent: 18,
        message: `Descomprimiendo ${spec.label} en disco...`,
        backend,
        modelProfile: profileId === "cpu" ? "wasm" : profileId,
        modelApproxMb: spec.approxMb,
        adapterName,
        cpuThreads,
        etaSeconds: 2,
        downloadingModel: false,
      });
      const tmpInflated = `${targetPath}.inflated.tmp`;
      await new Promise((resolve, reject) => {
        fs.createReadStream(tmpRawPath)
          .pipe(zlib.createGunzip())
          .pipe(fs.createWriteStream(tmpInflated))
          .on("finish", resolve)
          .on("error", reject);
      });
      fs.unlinkSync(tmpRawPath);
      fs.renameSync(tmpInflated, targetPath);
    } else {
      fs.renameSync(tmpRawPath, targetPath);
    }
  } catch (err) {
    try {
      writer.destroy();
    } catch {}
    try {
      if (fs.existsSync(tmpRawPath)) fs.unlinkSync(tmpRawPath);
    } catch {}
    throw err;
  }

  return targetPath;
}

async function createNativeSession(opts) {
  const { preferredMode, hasWebGpu, hasShaderF16, adapterName, modelsDir } = opts;
  const totalCores = Math.max(1, os.cpus().length);
  const cpuThreads = Math.min(8, Math.max(2, totalCores));

  if (preferredMode === "auto" && hasWebGpu) {
    const primaryProfile = hasShaderF16 ? "webgpu-fp16" : "webgpu-fp32";

    const tryGpuProfile = async (profileId) => {
      const modelPath = await ensureModelOnDisk(
        profileId,
        modelsDir,
        "webgpu",
        adapterName,
        cpuThreads
      );
      sendProgress({
        phase: "initializing",
        percent: 19,
        message: `Compilando ${NATIVE_PROFILES[profileId].label} en tu GPU (${adapterName || "Nativa"})...`,
        backend: "webgpu",
        modelProfile: profileId,
        modelApproxMb: NATIVE_PROFILES[profileId].approxMb,
        adapterName,
        cpuThreads,
        etaSeconds: 2,
        downloadingModel: false,
      });

      if (profileId === "webgpu-fp32") {
        const session = await ort.InferenceSession.create(modelPath, {
          executionProviders: [
            {
              name: "webgpu",
              preferredLayout: "NHWC",
              forceCpuNodeNames: WEBGPU_FP32_CPU_ISTFT_NODES,
            },
            "cpu",
          ],
          intraOpNumThreads: cpuThreads,
          interOpNumThreads: 1,
          graphOptimizationLevel: "all",
        });
        return { session, backend: "webgpu", profileId, adapterName, cpuThreads };
      }

      // FP16 WebGPU native
      let session;
      try {
        session = await ort.InferenceSession.create(modelPath, {
          executionProviders: ["webgpu"],
          graphOptimizationLevel: "disabled",
          enableGraphCapture: true,
        });
      } catch {
        session = await ort.InferenceSession.create(modelPath, {
          executionProviders: ["webgpu"],
          graphOptimizationLevel: "disabled",
        });
      }
      return { session, backend: "webgpu", profileId, adapterName, cpuThreads };
    };

    try {
      return await tryGpuProfile(primaryProfile);
    } catch (err1) {
      if (primaryProfile === "webgpu-fp16") {
        try {
          return await tryGpuProfile("webgpu-fp32");
        } catch {
          // fall through to native C++ AVX2 CPU
        }
      }
      console.warn("[StemNauta Nativo] WebGPU nativo falló, cambiando a CPU C++ AVX2:", err1?.message || err1);
    }
  }

  // Native C++ AVX2 CPU (2x-3x faster than browser WASM — great for generic laptops!)
  const cpuModelPath = await ensureModelOnDisk("cpu", modelsDir, "wasm", null, cpuThreads);
  sendProgress({
    phase: "initializing",
    percent: 19,
    message: `Preparando Demucs Nativo C++ AVX2 (${cpuThreads} hilos)...`,
    backend: "wasm",
    modelProfile: "wasm",
    modelApproxMb: NATIVE_PROFILES.cpu.approxMb,
    adapterName: null,
    cpuThreads,
    etaSeconds: 1,
    downloadingModel: false,
  });

  const session = await ort.InferenceSession.create(cpuModelPath, {
    executionProviders: ["cpu"],
    intraOpNumThreads: cpuThreads,
    interOpNumThreads: 1,
    graphOptimizationLevel: "disabled",
  });
  return { session, backend: "wasm", profileId: "cpu", adapterName: null, cpuThreads };
}

(async () => {
  try {
    const {
      left,
      right,
      overlapSamples,
      preferredMode,
      hasWebGpu,
      hasShaderF16,
      adapterName,
      modelsDir,
    } = workerData;

    const totalSamples = left.length;
    const totalSec = totalSamples / SAMPLE_RATE;
    const safeOverlap = Math.max(4410, Math.min(88200, overlapSamples || 11025));
    const strideSamples = SEGMENT_SAMPLES - safeOverlap;
    const numChunks =
      totalSamples <= SEGMENT_SAMPLES
        ? 1
        : Math.ceil((totalSamples - SEGMENT_SAMPLES) / strideSamples) + 1;

    // Global PyTorch Demucs normalization stats
    let sum = 0;
    for (let i = 0; i < totalSamples; i++) sum += 0.5 * (left[i] + right[i]);
    const refMean = sum / Math.max(1, totalSamples);
    let varSum = 0;
    for (let i = 0; i < totalSamples; i++) {
      const d = 0.5 * (left[i] + right[i]) - refMean;
      varSum += d * d;
    }
    const refStd = Math.sqrt(varSum / Math.max(1, totalSamples)) + 1e-8;

    const sepStartMs = Date.now();
    let info = await createNativeSession({
      preferredMode,
      hasWebGpu,
      hasShaderF16,
      adapterName,
      modelsDir,
    });

    const runPass = async (sessionInfo) => {
      const { session, backend, profileId, adapterName: gpuName, cpuThreads } = sessionInfo;
      const spec = NATIVE_PROFILES[profileId];
      const builders = {};
      for (const k of STEM_KEYS) {
        builders[k] = new NativeStemWavBuilder(totalSamples, SAMPLE_RATE, safeOverlap);
      }

      const chunkBuf = new Float32Array(2 * SEGMENT_SAMPLES);
      const tmpL = new Float32Array(SEGMENT_SAMPLES);
      const tmpR = new Float32Array(SEGMENT_SAMPLES);

      const inputName = session.inputNames[0] || "mix";
      const outputName = session.outputNames[0] || "stems";
      const passStartMs = Date.now();

      const engineTag =
        backend === "webgpu"
          ? gpuName && gpuName !== "GPU WebGPU"
            ? `Motor Nativo GPU (${gpuName}) + CPU AVX2`
            : "Motor Nativo GPU + CPU AVX2"
          : `Motor Nativo CPU AVX2 (${cpuThreads} hilos)`;

      sendProgress({
        phase: "separating",
        percent: 20,
        message: `Separando 5 pistas con ${engineTag}...`,
        detail: `Bloque 1/${numChunks} • 0:00 / ${formatClock(totalSec)}`,
        backend,
        modelProfile: profileId === "cpu" ? "wasm" : profileId,
        modelApproxMb: spec.approxMb,
        adapterName: gpuName,
        cpuThreads,
        etaSeconds: Math.max(2, Math.round(numChunks * (backend === "webgpu" ? 1.8 : 3.4))),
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

        const inputTensor = new ort.Tensor("float32", chunkBuf, [1, 2, SEGMENT_SAMPLES]);
        const outputs = await session.run({ [inputName]: inputTensor });
        const stemTensor = outputs[outputName] || Object.values(outputs)[0];
        const stemData = stemTensor.data;
        const dims = stemTensor.dims;
        const numStems = dims.length === 4 ? dims[1] : 4;
        const segStride = 2 * SEGMENT_SAMPLES;

        if (c === 0) {
          const probe = stemData[0] + stemData[Math.min(1000, stemData.length - 1)];
          if (!Number.isFinite(probe)) {
            throw new Error("NaN_OUTPUT_DETECTED");
          }
        }

        const extract = (key, idxA, idxB = -1) => {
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

        extract("vocals", 3);
        extract("drums", 0);
        extract("bass", 1);
        extract("guitar", 4);
        extract("other", 2, 5);

        const done = c + 1;
        const processedSec = Math.min(totalSec, (start + validLen) / SAMPLE_RATE);
        const pct = Math.min(96, Math.max(20, Math.round(20 + (done / numChunks) * 76)));
        const elapsedSec = (Date.now() - passStartMs) / 1000;
        const eta =
          done < numChunks
            ? Math.max(1, Math.round((elapsedSec / done) * (numChunks - done)))
            : 1;

        sendProgress({
          phase: "separating",
          percent: pct,
          message: `Separando 5 pistas con ${engineTag}... ${pct}%`,
          detail: `Bloque ${done}/${numChunks} • ${formatClock(processedSec)} / ${formatClock(totalSec)}`,
          backend,
          modelProfile: profileId === "cpu" ? "wasm" : profileId,
          modelApproxMb: spec.approxMb,
          adapterName: gpuName,
          cpuThreads,
          etaSeconds: eta,
          downloadingModel: false,
        });
      }

      const wavBytes = {};
      for (const k of STEM_KEYS) {
        wavBytes[k] = builders[k].finalize();
      }
      return wavBytes;
    };

    let stemWavBytes;
    try {
      stemWavBytes = await runPass(info);
    } catch (runErr) {
      if (info.backend === "webgpu") {
        try {
          await info.session.release();
        } catch {}
        info = await createNativeSession({
          preferredMode: "cpu",
          hasWebGpu: false,
          hasShaderF16: false,
          adapterName: null,
          modelsDir,
        });
        stemWavBytes = await runPass(info);
      } else {
        throw runErr;
      }
    } finally {
      try {
        await info.session.release();
      } catch {}
    }

    const elapsedSeconds = Math.round(((Date.now() - sepStartMs) / 1000) * 10) / 10;
    const transferables = STEM_KEYS.map((k) => stemWavBytes[k].buffer);

    parentPort.postMessage(
      {
        type: "done",
        stemWavBytes,
        elapsedSeconds,
        backend: info.backend,
        adapterName: info.adapterName,
        cpuThreads: info.cpuThreads,
      },
      transferables
    );
  } catch (err) {
    parentPort.postMessage({
      type: "error",
      error: err instanceof Error ? err.message : String(err),
    });
  }
})();
