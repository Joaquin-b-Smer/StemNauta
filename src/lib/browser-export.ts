/**
 * 100% Browser-Native Stereo Audio Exporter (WAV, MP3, and Individual Stems ZIP)
 * + Built-in Demo Song Generator for 1-click testing.
 * - Uses EXACT W3C Web Audio StereoPannerNode equal-power stereo panning equations.
 * - Strictly preserves 2-channel stereo in both WAV (16-bit PCM) and MP3 (256 kbps).
 * - Applies automatic peak normalization (-0.5 dBFS) on mixed exports.
 */

import JSZip from "jszip";
import { Mp3Encoder } from "@breezystack/lamejs";
import type {
  ClickAccent,
  ClickSound,
  ExportFormat,
  MetronomeData,
  MixerChannelState,
  TimeSignature,
  TrackId,
} from "@/types/stemnauta";
import {
  timeStretchStereoPreservePitch,
  type StereoAudio,
} from "@/lib/pitch-stretch";
import { synthesizeClickTrackInBrowser } from "@/lib/browser-metronome";
import { formatSpeedLabel } from "@/lib/utils";

const EXPORT_FILENAMES: Record<TrackId, string> = {
  vocals: "voz",
  drums: "bateria",
  bass: "bajo",
  guitar: "guitarra",
  other: "otros",
  click: "click_metronomo",
};

export function sanitizeExportBaseName(filename: string): string {
  const noExt = filename.replace(/\.[^/.]+$/, "").trim();
  const cleaned = noExt
    .replace(/[^\w\s\-áéíóúÁÉÍÓÚñÑ]/g, "")
    .replace(/\s+/g, "_")
    .replace(/^_+|_+$/g, "");
  return cleaned.slice(0, 60) || "stemnauta_audio";
}

/** Exact W3C Web Audio StereoPannerNode stereo panning equations. */
export function applyVolumeAndPanStereo(
  audio: StereoAudio,
  volume: number,
  pan: number
): StereoAudio {
  const len = audio.left.length;
  const vol = Math.max(0, Math.min(2.0, volume));
  const p = Math.max(-1, Math.min(1, pan / 100));

  const outL = new Float32Array(len);
  const outR = new Float32Array(len);

  if (p <= 0) {
    const x = p + 1;
    const gainL = Math.cos(x * Math.PI * 0.5);
    const gainR = Math.sin(x * Math.PI * 0.5);
    for (let i = 0; i < len; i++) {
      const inL = audio.left[i] * vol;
      const inR = audio.right[i] * vol;
      outL[i] = inL + inR * gainL;
      outR[i] = inR * gainR;
    }
  } else {
    const x = p;
    const gainL = Math.cos(x * Math.PI * 0.5);
    const gainR = Math.sin(x * Math.PI * 0.5);
    for (let i = 0; i < len; i++) {
      const inL = audio.left[i] * vol;
      const inR = audio.right[i] * vol;
      outL[i] = inL * gainL;
      outR[i] = inR + inL * gainR;
    }
  }

  return { left: outL, right: outR, sampleRate: audio.sampleRate };
}

/** Peak-normalize stereo mix to -0.5 dBFS (0.944) so it never clips or distorts. */
export function normalizeStereoMix(
  audio: StereoAudio,
  targetPeak = 0.944,
  maxBoost = 3.162
): StereoAudio {
  const len = audio.left.length;
  let peak = 0;
  for (let i = 0; i < len; i++) {
    const aL = Math.abs(audio.left[i]);
    const aR = Math.abs(audio.right[i]);
    if (aL > peak) peak = aL;
    if (aR > peak) peak = aR;
  }

  const outL = new Float32Array(len);
  const outR = new Float32Array(len);
  if (peak <= 1e-7) {
    return { left: outL, right: outR, sampleRate: audio.sampleRate };
  }

  const scale = Math.min(maxBoost, targetPeak / peak);
  for (let i = 0; i < len; i++) {
    outL[i] = Math.max(-1, Math.min(1, audio.left[i] * scale));
    outR[i] = Math.max(-1, Math.min(1, audio.right[i] * scale));
  }
  return { left: outL, right: outR, sampleRate: audio.sampleRate };
}

/** Encode stereo Float32 audio into a 16-bit PCM Stereo WAV Blob. */
export function encodeWavStereoBlob(audio: StereoAudio): Blob {
  const numSamples = audio.left.length;
  const numChannels = 2;
  const bytesPerSample = 2;
  const blockAlign = numChannels * bytesPerSample;
  const dataBytes = numSamples * blockAlign;
  const buffer = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buffer);

  const writeStr = (offset: number, s: string) => {
    for (let i = 0; i < s.length; i++) view.setUint8(offset + i, s.charCodeAt(i));
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + dataBytes, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, numChannels, true);
  view.setUint32(24, audio.sampleRate, true);
  view.setUint32(28, audio.sampleRate * blockAlign, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, dataBytes, true);

  let pos = 44;
  for (let i = 0; i < numSamples; i++) {
    const l = Math.max(-1, Math.min(1, audio.left[i]));
    const r = Math.max(-1, Math.min(1, audio.right[i]));
    view.setInt16(pos, l < 0 ? l * 0x8000 : l * 0x7fff, true);
    pos += 2;
    view.setInt16(pos, r < 0 ? r * 0x8000 : r * 0x7fff, true);
    pos += 2;
  }

  return new Blob([buffer], { type: "audio/wav" });
}

/** Encode stereo Float32 audio into a true 2-channel Stereo MP3 Blob (256 kbps). */
export function encodeMp3StereoBlob(audio: StereoAudio, kbps = 256): Blob {
  const numSamples = audio.left.length;
  const leftInt = new Int16Array(numSamples);
  const rightInt = new Int16Array(numSamples);

  for (let i = 0; i < numSamples; i++) {
    const l = Math.max(-1, Math.min(1, audio.left[i]));
    const r = Math.max(-1, Math.min(1, audio.right[i]));
    leftInt[i] = l < 0 ? Math.round(l * 0x8000) : Math.round(l * 0x7fff);
    rightInt[i] = r < 0 ? Math.round(r * 0x8000) : Math.round(r * 0x7fff);
  }

  const encoder = new Mp3Encoder(2, audio.sampleRate, kbps);
  const mp3Chunks: BlobPart[] = [];
  const blockSize = 1152;

  for (let i = 0; i < numSamples; i += blockSize) {
    const lChunk = leftInt.subarray(i, Math.min(numSamples, i + blockSize));
    const rChunk = rightInt.subarray(i, Math.min(numSamples, i + blockSize));
    const encoded = encoder.encodeBuffer(lChunk, rChunk);
    if (encoded.length > 0) {
      mp3Chunks.push(new Uint8Array(encoded));
    }
  }

  const flushed = encoder.flush();
  if (flushed.length > 0) {
    mp3Chunks.push(new Uint8Array(flushed));
  }

  return new Blob(mp3Chunks, { type: "audio/mpeg" });
}

function encodeStereoBlob(audio: StereoAudio, format: ExportFormat): Blob {
  return format === "mp3"
    ? encodeMp3StereoBlob(audio, 256)
    : encodeWavStereoBlob(audio);
}

function triggerBrowserDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 5000);
}

function getStemsForSpeed(
  baseStems: Record<Exclude<TrackId, "click">, StereoAudio>,
  speed: number
): Record<Exclude<TrackId, "click">, StereoAudio> {
  if (Math.abs(speed - 1.0) < 0.005) return baseStems;
  return {
    vocals: timeStretchStereoPreservePitch(baseStems.vocals, speed),
    drums: timeStretchStereoPreservePitch(baseStems.drums, speed),
    bass: timeStretchStereoPreservePitch(baseStems.bass, speed),
    guitar: timeStretchStereoPreservePitch(baseStems.guitar, speed),
    other: timeStretchStereoPreservePitch(baseStems.other, speed),
  };
}

export async function exportAudioInBrowser(params: {
  kind: "mix" | "stems";
  originalFilename: string;
  format: ExportFormat;
  clickSound: ClickSound;
  timeSignature: TimeSignature;
  clickAccent: ClickAccent;
  speed: number;
  channels: MixerChannelState[];
  baseStems: Record<Exclude<TrackId, "click">, StereoAudio>;
  metronome: MetronomeData;
}): Promise<string> {
  // Yield one frame so UI renders spinner cleanly before encoding
  await new Promise((r) => setTimeout(r, 25));

  const {
    kind,
    originalFilename,
    format,
    clickSound,
    timeSignature,
    clickAccent,
    speed,
    channels,
    baseStems,
    metronome,
  } = params;

  const spd = Math.max(0.5, Math.min(2.0, Math.round(speed * 20) / 20));
  const isModifiedSpeed = Math.abs(spd - 1.0) >= 0.005;
  const speedPart = isModifiedSpeed ? `_${formatSpeedLabel(spd)}` : "";
  const baseName = sanitizeExportBaseName(originalFilename);

  const stemsAtSpeed = getStemsForSpeed(baseStems, spd);
  const targetLen = stemsAtSpeed.vocals.left.length;
  const sr = stemsAtSpeed.vocals.sampleRate;

  const clickAtSpeed = synthesizeClickTrackInBrowser(
    metronome,
    sr,
    clickSound,
    timeSignature,
    clickAccent,
    spd,
    targetLen
  );

  const trackMap: Record<TrackId, StereoAudio> = {
    ...stemsAtSpeed,
    click: clickAtSpeed,
  };

  if (kind === "mix") {
    const anySolo = channels.some((c) => c.solo);
    const mixL = new Float32Array(targetLen);
    const mixR = new Float32Array(targetLen);

    for (const ch of channels) {
      const audible = anySolo ? ch.solo : !ch.muted;
      if (!audible) continue;
      const src = trackMap[ch.id];
      if (!src) continue;
      const processed = applyVolumeAndPanStereo(src, ch.volume, ch.pan);
      const n = Math.min(targetLen, processed.left.length);
      for (let i = 0; i < n; i++) {
        mixL[i] += processed.left[i];
        mixR[i] += processed.right[i];
      }
    }

    const normalized = normalizeStereoMix({
      left: mixL,
      right: mixR,
      sampleRate: sr,
    });
    const blob = encodeStereoBlob(normalized, format);
    const outName = `${baseName}${speedPart}_mezcla.${format}`;
    triggerBrowserDownload(blob, outName);
    return outName;
  } else {
    const zip = new JSZip();
    for (const ch of channels) {
      const src = trackMap[ch.id];
      if (!src) continue;
      const processed = applyVolumeAndPanStereo(src, ch.volume, ch.pan);
      // Soft safety ceiling per individual stem
      let peak = 0;
      for (let i = 0; i < processed.left.length; i++) {
        const aL = Math.abs(processed.left[i]);
        const aR = Math.abs(processed.right[i]);
        if (aL > peak) peak = aL;
        if (aR > peak) peak = aR;
      }
      if (peak > 0.98) {
        const sc = 0.98 / peak;
        for (let i = 0; i < processed.left.length; i++) {
          processed.left[i] *= sc;
          processed.right[i] *= sc;
        }
      }
      const stemBlob = encodeStereoBlob(processed, format);
      zip.file(`${EXPORT_FILENAMES[ch.id]}.${format}`, stemBlob);
      await new Promise((r) => setTimeout(r, 0));
    }

    const zipBlob = await zip.generateAsync({ type: "blob" });
    const outName = `${baseName}${speedPart}_pistas_${format}.zip`;
    triggerBrowserDownload(zipBlob, outName);
    return outName;
  }
}

/**
 * Generates a realistic ~8-second musical demo WAV file (120 BPM, 4/4)
 * with drums, bass, guitar chord strums, and lead vocal-range melody
 * so users can test browser Demucs separation in 1 click without uploading a song.
 */
export function createDemoSongFile(): File {
  const sr = 44100;
  const dur = 8.0; // 4 bars at 120 BPM (~1 Demucs segment -> fast 1-click test!)
  const n = Math.floor(sr * dur);
  const left = new Float32Array(n);
  const right = new Float32Array(n);

  let seed = 42;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return (seed / 0xffffffff) * 2 - 1;
  };

  // Beat interval = 0.5s (120 BPM)
  const beatSamples = Math.floor(0.5 * sr);

  for (let beat = 0; beat < 16; beat++) {
    const start = beat * beatSamples;
    const isOne = beat % 4 === 0;
    const isSnare = beat % 4 === 1 || beat % 4 === 3;

    // Kick drum on 1 & 3
    if (beat % 2 === 0) {
      const kLen = Math.floor(0.16 * sr);
      let phase = 0;
      for (let j = 0; j < kLen && start + j < n; j++) {
        const t = j / sr;
        const freq = 145 * Math.exp(-t * 26) + 48;
        phase += (2 * Math.PI * freq) / sr;
        const env = Math.exp(-t * 18) * (isOne ? 0.58 : 0.45);
        const s = Math.sin(phase) * env;
        left[start + j] += s;
        right[start + j] += s;
      }
    }

    // Snare on 2 & 4
    if (isSnare) {
      const sLen = Math.floor(0.12 * sr);
      for (let j = 0; j < sLen && start + j < n; j++) {
        const t = j / sr;
        const noise = rand() * Math.exp(-t * 32) * 0.28;
        const body = Math.sin(2 * Math.PI * 195 * t) * Math.exp(-t * 28) * 0.22;
        left[start + j] += noise + body;
        right[start + j] += noise + body;
      }
    }

    // Hi-hat on 8th notes
    for (let sub = 0; sub < 2; sub++) {
      const hStart = start + sub * Math.floor(beatSamples / 2);
      const hLen = Math.floor(0.04 * sr);
      for (let j = 0; j < hLen && hStart + j < n; j++) {
        const t = j / sr;
        const hh = rand() * Math.exp(-t * 90) * 0.08;
        left[hStart + j] += hh * 0.85;
        right[hStart + j] += hh * 1.15;
      }
    }
  }

  // Bassline + Guitar power chords + Lead vocal-range melody
  const bassNotes = [82.41, 82.41, 98.0, 110.0]; // E2, E2, G2, A2
  const melodyNotes = [329.63, 392.0, 440.0, 493.88, 440.0, 392.0, 329.63, 293.66];

  for (let i = 0; i < n; i++) {
    const t = i / sr;
    const bar = Math.min(3, Math.floor(t / 2.0));
    const eighth = Math.floor(t * 2) % melodyNotes.length;

    // Warm bass
    const bf = bassNotes[bar];
    const bassSig =
      (0.22 * Math.sin(2 * Math.PI * bf * t) +
        0.08 * Math.sin(4 * Math.PI * bf * t)) *
      Math.exp(-((t % 0.5) * 3.0));

    // Stereo guitar power chord (E / G / A)
    const gf = bf * 2;
    const strumEnv = Math.exp(-((t % 1.0) * 2.4));
    const gRaw =
      Math.sin(2 * Math.PI * gf * t) +
      0.7 * Math.sin(2 * Math.PI * gf * 1.5 * t) +
      0.4 * Math.sin(2 * Math.PI * gf * 2.0 * t);
    const guitarSig = Math.tanh(gRaw * 1.6) * 0.14 * strumEnv;

    // Vocal-range vibrato lead
    const mf = melodyNotes[eighth];
    const vib = 1 + 0.008 * Math.sin(2 * Math.PI * 5.5 * t);
    const melEnv = Math.sin(Math.PI * ((t % 0.5) / 0.5));
    const leadSig =
      (0.16 * Math.sin(2 * Math.PI * mf * vib * t) +
        0.06 * Math.sin(4 * Math.PI * mf * vib * t)) *
      melEnv;

    left[i] += bassSig + guitarSig * 1.15 + leadSig;
    right[i] += bassSig + guitarSig * 0.85 + leadSig;
  }

  const wavBlob = encodeWavStereoBlob(
    normalizeStereoMix({ left, right, sampleRate: sr }, 0.88)
  );
  return new File([wavBlob], "demo_stemnauta_120bpm.wav", { type: "audio/wav" });
}
