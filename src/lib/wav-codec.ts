/**
 * Pure, DOM-free 16-bit PCM Stereo WAV encoder, decoder & 2x (22050Hz -> 44100Hz)
 * streaming cubic upsampler.
 * Shared safely between the Demucs Web Worker, browser pipeline, and exporter.
 */

import type { StereoAudio } from "@/lib/pitch-stretch";

/** Build a standard 44-byte RIFF/WAVE header for 16-bit signed PCM stereo. */
export function buildStereoWavHeader(
  numSamples: number,
  sampleRate: number
): Uint8Array<ArrayBuffer> {
  const numChannels = 2;
  const bytesPerSample = 2;
  const blockAlign = numChannels * bytesPerSample;
  const dataBytes = numSamples * blockAlign;
  const buffer = new ArrayBuffer(44);
  const view = new DataView(buffer);

  const writeStr = (offset: number, s: string) => {
    for (let i = 0; i < s.length; i++) {
      view.setUint8(offset + i, s.charCodeAt(i));
    }
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + dataBytes, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, numChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * blockAlign, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, dataBytes, true);

  return new Uint8Array(buffer);
}

/** Convert a stereo Float32 slice into interleaved 16-bit little-endian PCM bytes. */
export function encodeInterleavedPcm16Slice(
  left: Float32Array,
  right: Float32Array,
  startIndex: number,
  length: number,
  scale = 1.0
): Uint8Array<ArrayBuffer> {
  const bytes = new ArrayBuffer(length * 4);
  const view = new DataView(bytes);
  let pos = 0;
  for (let i = 0; i < length; i++) {
    const idx = startIndex + i;
    const l = Math.max(-1, Math.min(1, left[idx] * scale));
    const r = Math.max(-1, Math.min(1, right[idx] * scale));
    view.setInt16(pos, l < 0 ? l * 0x8000 : l * 0x7fff, true);
    pos += 2;
    view.setInt16(pos, r < 0 ? r * 0x8000 : r * 0x7fff, true);
    pos += 2;
  }
  return new Uint8Array(bytes);
}

/**
 * Streaming 2x upsample (22,050 Hz -> 44,100 Hz) using smooth 4-point Catmull-Rom
 * cubic interpolation, writing directly into interleaved 16-bit Stereo PCM bytes.
 * Emits exactly `length * 2` stereo frames for a slice of `length` 22kHz samples.
 */
export function encodeUpsampled2xInterleavedPcm16Slice(
  left: Float32Array,
  right: Float32Array,
  startIndex: number,
  length: number,
  scale = 1.0
): Uint8Array<ArrayBuffer> {
  const outSamples = length * 2;
  const bytes = new ArrayBuffer(outSamples * 4);
  const view = new DataView(bytes);
  const maxIdx = left.length - 1;
  let pos = 0;

  const sampleAt = (arr: Float32Array, idx: number): number => {
    if (idx < 0) return arr[0];
    if (idx > maxIdx) return arr[maxIdx];
    return arr[idx];
  };

  const writeSample = (val: number) => {
    const clamped = Math.max(-1, Math.min(1, val * scale));
    view.setInt16(
      pos,
      clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff,
      true
    );
    pos += 2;
  };

  for (let i = 0; i < length; i++) {
    const idx = startIndex + i;
    // Exact original sample at even index (2*i)
    const l0 = sampleAt(left, idx);
    const r0 = sampleAt(right, idx);
    writeSample(l0);
    writeSample(r0);

    // Smooth Catmull-Rom midpoint at odd index (2*i + 1)
    const lm1 = sampleAt(left, idx - 1);
    const l1 = sampleAt(left, idx + 1);
    const l2 = sampleAt(left, idx + 2);
    const lMid = 0.5625 * (l0 + l1) - 0.0625 * (lm1 + l2);

    const rm1 = sampleAt(right, idx - 1);
    const r1 = sampleAt(right, idx + 1);
    const r2 = sampleAt(right, idx + 2);
    const rMid = 0.5625 * (r0 + r1) - 0.0625 * (rm1 + r2);

    writeSample(lMid);
    writeSample(rMid);
  }

  return new Uint8Array(bytes);
}

/** Upsample a 22,050 Hz StereoAudio buffer cleanly to 44,100 Hz stereo Float32. */
export function upsampleStereo2x(audio: StereoAudio): StereoAudio {
  const n = audio.left.length;
  const outLen = n * 2;
  const outL = new Float32Array(outLen);
  const outR = new Float32Array(outLen);
  const maxIdx = Math.max(0, n - 1);

  for (let i = 0; i < n; i++) {
    const l0 = audio.left[i];
    const r0 = audio.right[i];
    outL[i * 2] = l0;
    outR[i * 2] = r0;

    const lm1 = audio.left[i > 0 ? i - 1 : 0];
    const l1 = audio.left[i + 1 <= maxIdx ? i + 1 : maxIdx];
    const l2 = audio.left[i + 2 <= maxIdx ? i + 2 : maxIdx];
    outL[i * 2 + 1] = Math.max(
      -1,
      Math.min(1, 0.5625 * (l0 + l1) - 0.0625 * (lm1 + l2))
    );

    const rm1 = audio.right[i > 0 ? i - 1 : 0];
    const r1 = audio.right[i + 1 <= maxIdx ? i + 1 : maxIdx];
    const r2 = audio.right[i + 2 <= maxIdx ? i + 2 : maxIdx];
    outR[i * 2 + 1] = Math.max(
      -1,
      Math.min(1, 0.5625 * (r0 + r1) - 0.0625 * (rm1 + r2))
    );
  }

  return {
    left: outL,
    right: outR,
    sampleRate: audio.sampleRate * 2,
  };
}

/** Encode stereo Float32 audio into a 16-bit PCM Stereo WAV Blob. */
export function encodeWavStereoBlob(audio: StereoAudio): Blob {
  const numSamples = audio.left.length;
  const header = buildStereoWavHeader(numSamples, audio.sampleRate);
  const pcm = encodeInterleavedPcm16Slice(
    audio.left,
    audio.right,
    0,
    numSamples,
    1.0
  );
  return new Blob([header, pcm], { type: "audio/wav" });
}

/** Decode a 16-bit PCM Stereo WAV Blob back to Float32 StereoAudio without AudioContext overhead. */
export async function decodeWavStereoBlob(blob: Blob): Promise<StereoAudio> {
  const ab = await blob.arrayBuffer();
  const view = new DataView(ab);
  const sampleRate = view.getUint32(24, true) || 44100;
  const dataBytes = view.getUint32(40, true);
  const numSamples = Math.floor(
    Math.min(dataBytes, Math.max(0, ab.byteLength - 44)) / 4
  );

  const left = new Float32Array(numSamples);
  const right = new Float32Array(numSamples);
  let pos = 44;
  for (let i = 0; i < numSamples; i++) {
    const l = view.getInt16(pos, true);
    pos += 2;
    const r = view.getInt16(pos, true);
    pos += 2;
    left[i] = l / 32768;
    right[i] = r / 32768;
  }

  return { left, right, sampleRate };
}
