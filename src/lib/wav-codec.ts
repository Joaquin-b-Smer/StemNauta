/**
 * Pure, DOM-free 16-bit PCM Stereo WAV encoder & decoder.
 * Shared safely between the Demucs Web Worker, browser separation pipeline,
 * and browser exporter (never pulls JSZip or LameJS into the Web Worker).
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
