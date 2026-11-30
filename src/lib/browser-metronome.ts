/**
 * 100% Browser-Native Smart Metronome Engine (zero Python backend needed).
 * - Dynamic beat tracking (Standard Dynamic & Vintage / No-Metronome drift-tolerant mode).
 * - Detects musical time signature (Compás): 4/4, 3/4, or 6/8 + optimal downbeat phase.
 * - Generates fine-grained AI pre-selected tempo & musical sections every 8-18s.
 * - Supports zone-only BPM overrides (`applyZoneBpmOverrides`) & Spacebar TAP
 *   (`buildMetronomeFromTaps`).
 * - Synthesizes studio-grade stereo click tracks (`palito`, `campana`, `shaker`)
 *   × (`accented`, `flat`, `downbeat_only`) × (`4/4`, `3/4`, `6/8`) × global speed (`0.5x..2.0x`).
 */

import type {
  BeatPoint,
  ClickAccent,
  ClickSound,
  MetronomeData,
  TempoChange,
  TimeSignature,
} from "@/types/stemnauta";
import type { StereoAudio } from "@/lib/pitch-stretch";

const SUPPORTED_METERS: Record<TimeSignature, number> = {
  "4/4": 4,
  "3/4": 3,
  "6/8": 6,
};

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 === 1
    ? sorted[mid]
    : 0.5 * (sorted[mid - 1] + sorted[mid]);
}

function smoothMedian(values: Float64Array, window: number): Float64Array {
  const n = values.length;
  const out = new Float64Array(n);
  const half = window >> 1;
  for (let i = 0; i < n; i++) {
    const lo = Math.max(0, i - half);
    const hi = Math.min(n - 1, i + half);
    const slice: number[] = [];
    for (let j = lo; j <= hi; j++) slice.push(values[j]);
    out[i] = median(slice);
  }
  return out;
}

/** Compute high-resolution percussive onset strength envelope + low-end kick energy. */
function computeEnvelopes(
  mix: StereoAudio,
  drums: StereoAudio | null,
  bass: StereoAudio | null
) {
  const sr = mix.sampleRate;
  const hop = 512; // ~11.6 ms @ 44.1 kHz
  const fps = sr / hop;
  const nSamples = mix.left.length;
  const nFrames = Math.max(1, Math.floor((nSamples - hop) / hop));

  const onset = new Float64Array(nFrames);
  const lowEnergy = new Float64Array(nFrames);
  const rmsEnv = new Float64Array(nFrames);

  // Check if drums stem has meaningful energy
  let useDrums = false;
  if (drums && drums.left.length === nSamples) {
    let dSum = 0;
    let mSum = 0;
    for (let i = 0; i < nSamples; i += 16) {
      const dm = 0.5 * (drums.left[i] + drums.right[i]);
      const mm = 0.5 * (mix.left[i] + mix.right[i]);
      dSum += dm * dm;
      mSum += mm * mm;
    }
    useDrums = Math.sqrt(dSum) > 0.07 * Math.sqrt(mSum + 1e-10);
  }

  // Simple 1-pole lowpass (~160 Hz) & highpass (~400 Hz) split for multi-band percussive novelty
  const lpAlpha = (2 * Math.PI * 160) / (2 * Math.PI * 160 + sr);
  const hpAlpha = sr / (2 * Math.PI * 350 + sr);

  let lpState = 0;
  let hpState = 0;
  let prevSample = 0;
  let prevLowE = 0;
  let prevHiE = 0;

  // Also track audible audio start to skip leading silence
  let maxAmp = 0;
  for (let i = 0; i < nSamples; i += 8) {
    const a = Math.abs(mix.left[i]) + Math.abs(mix.right[i]);
    if (a > maxAmp) maxAmp = a;
  }
  let audioStartSec = 0;
  const ampThresh = maxAmp * 0.015;
  for (let i = 0; i < nSamples; i += 8) {
    if (Math.abs(mix.left[i]) + Math.abs(mix.right[i]) > ampThresh) {
      audioStartSec = Math.max(0, i / sr - 0.04);
      break;
    }
  }

  for (let f = 0; f < nFrames; f++) {
    const start = f * hop;
    let lowSum = 0;
    let hiSum = 0;
    let mixRmsSum = 0;
    let bassSum = 0;

    for (let j = 0; j < hop; j++) {
      const idx = start + j;
      const m = 0.5 * (mix.left[idx] + mix.right[idx]);
      const sig = useDrums && drums
        ? 0.78 * 0.5 * (drums.left[idx] + drums.right[idx]) + 0.22 * m
        : m;

      lpState += lpAlpha * (sig - lpState);
      hpState = hpAlpha * (hpState + sig - prevSample);
      prevSample = sig;

      lowSum += lpState * lpState;
      hiSum += hpState * hpState;
      mixRmsSum += m * m;

      if (bass && idx < bass.left.length) {
        const bs = 0.5 * (bass.left[idx] + bass.right[idx]);
        bassSum += bs * bs;
      }
    }

    const lowE = Math.log1p(100 * Math.sqrt(lowSum / hop));
    const hiE = Math.log1p(100 * Math.sqrt(hiSum / hop));
    const flux = Math.max(0, lowE - prevLowE) * 1.45 + Math.max(0, hiE - prevHiE) * 1.0;

    onset[f] = flux;
    lowEnergy[f] = Math.sqrt(lowSum / hop) * 1.5 + Math.sqrt(bassSum / hop) * 0.9;
    rmsEnv[f] = Math.sqrt(mixRmsSum / hop);

    prevLowE = lowE;
    prevHiE = hiE;
  }

  // Normalize onset envelope robustly
  let maxOnset = 0;
  for (let f = 0; f < nFrames; f++) {
    if (onset[f] > maxOnset) maxOnset = onset[f];
  }
  if (maxOnset > 1e-8) {
    for (let f = 0; f < nFrames; f++) onset[f] /= maxOnset;
  }

  return { onset, lowEnergy, rmsEnv, fps, hop, audioStartSec };
}

/** Autocorrelation tempo estimate on a slice of the onset envelope. */
function estimateTempoInWindow(
  onset: Float64Array,
  startFrame: number,
  endFrame: number,
  fps: number,
  priorBpm: number,
  priorStrength: number
): number {
  const minBpm = 65;
  const maxBpm = 195;
  const minLag = Math.max(2, Math.floor((60 * fps) / maxBpm));
  const maxLag = Math.min(
    Math.floor((endFrame - startFrame) / 2),
    Math.ceil((60 * fps) / minBpm)
  );
  if (maxLag <= minLag) return priorBpm;

  let bestLag = Math.round((60 * fps) / priorBpm);
  let bestScore = -Infinity;

  for (let lag = minLag; lag <= maxLag; lag++) {
    let ac = 0;
    let cnt = 0;
    for (let f = startFrame; f + lag < endFrame; f++) {
      ac += onset[f] * onset[f + lag];
      cnt += 1;
    }
    if (cnt === 0) continue;
    ac /= cnt;

    const bpm = (60 * fps) / lag;
    const logRatio = Math.log2(bpm / priorBpm);
    const prior = Math.exp(-0.5 * (logRatio / priorStrength) ** 2);
    const score = ac * (0.25 + 0.75 * prior);
    if (score > bestScore) {
      bestScore = score;
      bestLag = lag;
    }
  }

  return Math.max(minBpm, Math.min(maxBpm, (60 * fps) / bestLag));
}

/** Dynamic programming beat tracker guided by a time-varying local BPM curve. */
function trackBeatsDP(
  onset: Float64Array,
  localTempoCurve: Float64Array,
  fps: number,
  tightness: number
): number[] {
  const n = onset.length;
  if (n < 10) return [];

  const cumScore = new Float64Array(n);
  const backlink = new Int32Array(n).fill(-1);

  for (let i = 0; i < n; i++) {
    const bpm = Math.max(55, Math.min(210, localTempoCurve[i]));
    const period = (60 * fps) / bpm;
    const minPrev = Math.max(0, Math.round(i - period * 1.65));
    const maxPrev = Math.min(i - 1, Math.round(i - period * 0.55));

    let bestPrev = -1;
    let bestVal = -Infinity;

    for (let p = minPrev; p <= maxPrev; p++) {
      const dt = i - p;
      const err = Math.log(dt / period);
      const penalty = tightness * err * err;
      const val = cumScore[p] - penalty;
      if (val > bestVal) {
        bestVal = val;
        bestPrev = p;
      }
    }

    if (bestPrev >= 0 && bestVal > 0) {
      cumScore[i] = onset[i] + bestVal;
      backlink[i] = bestPrev;
    } else {
      cumScore[i] = onset[i];
    }
  }

  // Pick strongest end beat in final 2 seconds
  const tailStart = Math.max(0, n - Math.round(fps * 2.2));
  let bestEnd = n - 1;
  let bestEndScore = -Infinity;
  for (let i = tailStart; i < n; i++) {
    if (cumScore[i] > bestEndScore) {
      bestEndScore = cumScore[i];
      bestEnd = i;
    }
  }

  const frames: number[] = [];
  let cur = bestEnd;
  while (cur >= 0) {
    frames.push(cur);
    cur = backlink[cur];
  }
  frames.reverse();
  return frames;
}

/** Detect Compás (4/4, 3/4, 6/8) + best downbeat phase for each meter. */
function detectTimeSignature(
  beatScores: Float64Array
): { detected: TimeSignature; phases: Record<TimeSignature, number> } {
  const n = beatScores.length;
  const phases: Record<TimeSignature, number> = { "4/4": 0, "3/4": 0, "6/8": 0 };
  const contrasts: Record<TimeSignature, number> = { "4/4": 0, "3/4": 0, "6/8": 0 };

  let mean = 0;
  for (let i = 0; i < n; i++) mean += beatScores[i];
  mean /= Math.max(1, n);

  let varSum = 0;
  for (let i = 0; i < n; i++) varSum += (beatScores[i] - mean) ** 2;
  const std = Math.sqrt(varSum / Math.max(1, n)) + 1e-6;

  for (const meter of ["4/4", "3/4", "6/8"] as TimeSignature[]) {
    const period = SUPPORTED_METERS[meter];
    if (n < period) continue;
    let bestPhase = 0;
    let bestContrast = -1e9;

    for (let phase = 0; phase < period; phase++) {
      let downSum = 0;
      let downCnt = 0;
      let otherSum = 0;
      let otherCnt = 0;
      for (let i = 0; i < n; i++) {
        if ((i - phase + period * 1000) % period === 0) {
          downSum += beatScores[i];
          downCnt += 1;
        } else {
          otherSum += beatScores[i];
          otherCnt += 1;
        }
      }
      const c = (downSum / Math.max(1, downCnt) - otherSum / Math.max(1, otherCnt)) / std;
      if (c > bestContrast) {
        bestContrast = c;
        bestPhase = phase;
      }
    }
    phases[meter] = bestPhase;
    contrasts[meter] = bestContrast;
  }

  if (n < 12) return { detected: "4/4", phases };

  const acf = (lag: number): number => {
    if (lag >= n) return 0;
    let num = 0;
    let den = 1e-8;
    for (let i = 0; i < n; i++) den += (beatScores[i] - mean) ** 2;
    for (let i = 0; i + lag < n; i++) {
      num += (beatScores[i] - mean) * (beatScores[i + lag] - mean);
    }
    return num / den;
  };

  const r2 = acf(2);
  const r3 = acf(3);
  const r4 = acf(4);
  const r6 = acf(6);

  const score4 = contrasts["4/4"] * 0.55 + Math.max(0, r4) * 1.1 + Math.max(0, r2) * 0.2 + 0.08;
  const score3 = contrasts["3/4"] * 0.65 + Math.max(0, r3) * 1.15 - Math.max(0, r4) * 0.3;
  const score6 =
    contrasts["6/8"] * 0.55 +
    Math.max(0, r6) * 0.9 +
    Math.max(0, r6 - r3 - 0.12) * 1.8 -
    Math.max(0, r4) * 0.35;

  let detected: TimeSignature = "4/4";
  if (score3 > score4 && score3 >= score6) detected = "3/4";
  else if (score6 > score4 && score6 > score3) detected = "6/8";

  return { detected, phases };
}

/** Build fine-grained pre-selected AI tempo & musical section subdivisions covering [0, duration]. */
function buildTempoSections(
  beatTimes: number[],
  localBpms: Float64Array,
  rmsEnv: Float64Array,
  fps: number,
  duration: number,
  vintageMode: boolean
): TempoChange[] {
  if (duration <= 0.5) return [];

  const minSectionSec = vintageMode ? 8.0 : 9.0;
  const maxSectionSec = vintageMode ? 16.0 : 18.0;
  const tempoDeltaThresh = vintageMode ? 2.0 : 2.2;
  const fallbackBpm = localBpms.length > 0 ? median(Array.from(localBpms)) : 120.0;

  const medianBpmIn = (t0: number, t1: number): number => {
    if (beatTimes.length === 0) return Math.round(fallbackBpm * 10) / 10;
    const vals: number[] = [];
    for (let i = 0; i < beatTimes.length; i++) {
      if (beatTimes[i] >= t0 - 0.05 && beatTimes[i] <= t1 + 0.05) {
        vals.push(localBpms[i]);
      }
    }
    if (vals.length === 0) {
      let bestIdx = 0;
      let bestDist = Infinity;
      const mid = 0.5 * (t0 + t1);
      for (let i = 0; i < beatTimes.length; i++) {
        const d = Math.abs(beatTimes[i] - mid);
        if (d < bestDist) {
          bestDist = d;
          bestIdx = i;
        }
      }
      return Math.round(localBpms[bestIdx] * 10) / 10;
    }
    return Math.round(median(vals) * 10) / 10;
  };

  const boundaries: Array<{ t: number; reason: string }> = [{ t: 0, reason: "start" }];

  // 1) Musical section energy-change boundaries (+/- 3s window contrast)
  const winFrames = Math.max(10, Math.round(3.0 * fps));
  if (rmsEnv.length > winFrames * 2 + 10) {
    const nov = new Float64Array(rmsEnv.length);
    let maxNov = 0;
    for (let i = winFrames; i < rmsEnv.length - winFrames; i += 4) {
      let lSum = 0;
      let rSum = 0;
      for (let k = 0; k < winFrames; k += 2) {
        lSum += rmsEnv[i - winFrames + k];
        rSum += rmsEnv[i + k];
      }
      const v = Math.abs(rSum - lSum) / (winFrames / 2);
      nov[i] = v;
      if (v > maxNov) maxNov = v;
    }
    if (maxNov > 1e-6) {
      let lastPeakT = 0;
      for (let i = winFrames; i < rmsEnv.length - winFrames; i += 4) {
        const sec = i / fps;
        if (sec < 6 || sec > duration - 6) continue;
        if (nov[i] >= maxNov * 0.42 && sec - lastPeakT >= 9.0) {
          boundaries.push({ t: Math.round(sec * 100) / 100, reason: "musical" });
          lastPeakT = sec;
        }
      }
    }
  }

  // 2) Tempo shift & gradual drift detection
  if (beatTimes.length >= 8) {
    let anchorT = beatTimes[0];
    let anchorBpm = median(Array.from(localBpms.slice(0, Math.min(6, localBpms.length))));
    let i = 4;
    while (i < beatTimes.length - 3) {
      const tNow = beatTimes[i];
      const winBpm = median(
        Array.from(localBpms.slice(i, Math.min(localBpms.length, i + 6)))
      );
      const elapsed = tNow - anchorT;
      const diff = Math.abs(winBpm - anchorBpm);
      if (
        (elapsed >= minSectionSec && diff >= tempoDeltaThresh) ||
        (elapsed >= 9.0 && diff >= 1.6)
      ) {
        boundaries.push({ t: Math.round(tNow * 100) / 100, reason: "tempo" });
        anchorT = tNow;
        anchorBpm = winBpm;
        i += 5;
      } else {
        i += 1;
      }
    }
  }

  // Merge too-close boundaries
  boundaries.sort((a, b) => a.t - b.t);
  const merged: Array<{ t: number; reason: string }> = [boundaries[0]];
  for (let i = 1; i < boundaries.length; i++) {
    const cur = boundaries[i];
    if (cur.t <= minSectionSec || cur.t >= duration - 5.0) continue;
    const prev = merged[merged.length - 1];
    if (cur.t - prev.t < minSectionSec) {
      if (prev.reason !== "tempo" && cur.reason === "tempo" && prev.t > 0) {
        merged[merged.length - 1] = cur;
      }
      continue;
    }
    merged.push(cur);
  }

  // Prune redundant tempo cuts with < 1.8 BPM median diff when span <= maxSectionSec
  const pruned: Array<{ t: number; reason: string }> = [merged[0]];
  for (let i = 1; i < merged.length; i++) {
    const cur = merged[i];
    const prev = pruned[pruned.length - 1];
    const nextT = i + 1 < merged.length ? merged[i + 1].t : duration;
    if (cur.reason === "tempo" && nextT - prev.t <= maxSectionSec) {
      const leftBpm = medianBpmIn(prev.t, cur.t);
      const rightBpm = medianBpmIn(cur.t, nextT);
      if (Math.abs(rightBpm - leftBpm) < 1.8) continue;
    }
    pruned.push(cur);
  }

  // Guarantee baseline subdivision every ~15-18s across long steady sections
  const finalCuts: Array<{ t: number; reason: string }> = [pruned[0]];
  const allPts = [...pruned, { t: duration, reason: "end" }];
  for (let i = 0; i < allPts.length - 1; i++) {
    const t0 = allPts[i].t;
    const t1 = allPts[i + 1].t;
    const span = t1 - t0;
    if (span > maxSectionSec + 2.0) {
      const nSub = Math.max(2, Math.round(span / 15.0));
      const stepT = span / nSub;
      for (let k = 1; k < nSub; k++) {
        finalCuts.push({
          t: Math.round((t0 + stepT * k) * 100) / 100,
          reason: "interval",
        });
      }
    }
    if (i + 1 < pruned.length) {
      finalCuts.push(pruned[i + 1]);
    }
  }
  finalCuts.sort((a, b) => a.t - b.t);

  const sections: TempoChange[] = [];
  let prevBpm: number | null = null;
  for (let i = 0; i < finalCuts.length; i++) {
    const startT = finalCuts[i].t;
    const endT =
      i + 1 < finalCuts.length
        ? finalCuts[i + 1].t
        : Math.round(duration * 100) / 100;
    if (endT - startT < 0.5) continue;
    const secBpm = medianBpmIn(startT, endT);
    const fromBpm = prevBpm !== null ? prevBpm : secBpm;
    sections.push({
      id: `sec_${i}_${Math.round(startT * 10)}`,
      time: Math.round(startT * 100) / 100,
      start: Math.round(startT * 100) / 100,
      end: Math.round(endT * 100) / 100,
      from_bpm: fromBpm,
      to_bpm: secBpm,
      bpm: secBpm,
      delta: Math.round((secBpm - fromBpm) * 10) / 10,
      reason: finalCuts[i].reason,
    });
    prevBpm = secBpm;
  }

  return sections;
}

export function analyzeBeatsAndTempoInBrowser(
  mix: StereoAudio,
  drums: StereoAudio | null,
  bass: StereoAudio | null,
  vintageMode = false
): MetronomeData {
  const sr = mix.sampleRate;
  const numSamples = mix.left.length;
  const duration = numSamples / sr;

  if (duration < 0.5) {
    return {
      avg_bpm: 120.0,
      min_bpm: 120.0,
      max_bpm: 120.0,
      has_tempo_changes: false,
      tempo_changes: [],
      detected_time_signature: "4/4",
      bar_phases: { "4/4": 0, "3/4": 0, "6/8": 0 },
      beats: [],
      duration,
      num_samples: numSamples,
      mode: vintageMode ? "vintage" : "standard",
      vintage_mode: vintageMode,
    };
  }

  const { onset, lowEnergy, rmsEnv, fps, audioStartSec } = computeEnvelopes(
    mix,
    drums,
    bass
  );
  const nFrames = onset.length;

  // 1) Global musical anchor tempo (octave-consistent)
  let anchorBpm = estimateTempoInWindow(onset, 0, nFrames, fps, 125, 0.7);
  if (anchorBpm < 82) anchorBpm *= 2;
  anchorBpm = Math.max(70, Math.min(195, anchorBpm));

  // 2) Sliding-window dynamic local tempo curve folded to anchor octave
  const winSec = vintageMode ? 4.5 : 7.0;
  const stepSec = vintageMode ? 0.5 : 0.75;
  const winFrames = Math.max(16, Math.round(winSec * fps));
  const stepFrames = Math.max(4, Math.round(stepSec * fps));
  const localTempo = new Float64Array(nFrames).fill(anchorBpm);

  const sampleCenters: number[] = [];
  const sampleTempos: number[] = [];

  for (let center = 0; center < nFrames; center += stepFrames) {
    const lo = Math.max(0, center - (winFrames >> 1));
    const hi = Math.min(nFrames, center + (winFrames >> 1));
    let t = estimateTempoInWindow(
      onset,
      lo,
      hi,
      fps,
      anchorBpm,
      vintageMode ? 0.45 : 0.35
    );
    // Octave-fold into coherent musical pulse around anchor
    while (t < anchorBpm * 0.68 && t * 2 <= 215) t *= 2;
    while (t > anchorBpm * 1.42 && t * 0.5 >= 58) t *= 0.5;
    sampleCenters.push(center);
    sampleTempos.push(t);
  }

  // Median-smooth sampled local tempos and interpolate to every frame
  const smoothedSamples = smoothMedian(
    Float64Array.from(sampleTempos),
    vintageMode ? 3 : 5
  );
  for (let s = 0; s < sampleCenters.length; s++) {
    const c0 = sampleCenters[s];
    const c1 = s + 1 < sampleCenters.length ? sampleCenters[s + 1] : nFrames;
    const v0 = smoothedSamples[s];
    const v1 = s + 1 < sampleCenters.length ? smoothedSamples[s + 1] : v0;
    const span = Math.max(1, c1 - c0);
    for (let f = c0; f < c1; f++) {
      localTempo[f] = v0 + ((v1 - v0) * (f - c0)) / span;
    }
  }

  // 3) Dynamic Programming beat tracking
  const tightness = vintageMode ? 12 : 34;
  const rawFrames = trackBeatsDP(onset, localTempo, fps, tightness);

  // Convert frames to seconds and micro-snap each beat to local onset transient peak
  let beatTimes: number[] = [];
  const snapFrames = Math.round((vintageMode ? 0.048 : 0.032) * fps);
  for (const f of rawFrames) {
    let bestF = f;
    let bestVal = onset[f];
    const lo = Math.max(0, f - snapFrames);
    const hi = Math.min(nFrames - 1, f + Math.round(snapFrames * 0.6));
    for (let k = lo; k <= hi; k++) {
      if (onset[k] > bestVal * 1.05) {
        bestVal = onset[k];
        bestF = k;
      }
    }
    const sec = bestF / fps;
    if (sec >= audioStartSec && sec <= duration - 0.02) {
      if (beatTimes.length === 0 || sec - beatTimes[beatTimes.length - 1] >= 0.23) {
        beatTimes.push(sec);
      }
    }
  }

  if (beatTimes.length < 2) {
    const step = 60 / anchorBpm;
    beatTimes = [];
    for (let t = audioStartSec; t <= duration - 0.02; t += step) {
      beatTimes.push(t);
    }
  }

  // Instantaneous local BPMs
  const rawBpms = new Float64Array(beatTimes.length);
  for (let i = 0; i < beatTimes.length; i++) {
    const dt =
      i + 1 < beatTimes.length
        ? beatTimes[i + 1] - beatTimes[i]
        : i > 0
          ? beatTimes[i] - beatTimes[i - 1]
          : 60 / anchorBpm;
    rawBpms[i] = 60 / Math.max(0.25, Math.min(1.5, dt));
  }
  const localBpms = smoothMedian(rawBpms, vintageMode ? 3 : 5);

  // 4) Downbeat & Compás detection
  const beatScores = new Float64Array(beatTimes.length);
  for (let i = 0; i < beatTimes.length; i++) {
    const f = Math.min(nFrames - 1, Math.max(0, Math.round(beatTimes[i] * fps)));
    beatScores[i] = lowEnergy[f] * 2.2 + onset[f] * 0.8;
  }
  const { detected, phases } = detectTimeSignature(beatScores);
  const period = SUPPORTED_METERS[detected];
  const phase = phases[detected];

  const beats: BeatPoint[] = beatTimes.map((bt, idx) => {
    const beatInBar = ((((idx - phase) % period) + period) % period) + 1;
    return {
      index: idx,
      time: Math.round(bt * 10000) / 10000,
      beat_in_bar: beatInBar,
      is_downbeat: beatInBar === 1,
      bpm: Math.round(localBpms[idx] * 10) / 10,
    };
  });

  const tempoChanges = buildTempoSections(
    beatTimes,
    localBpms,
    rmsEnv,
    fps,
    duration,
    vintageMode
  );

  const bpmVals = Array.from(localBpms);
  const avgBpm = Math.round(median(bpmVals) * 10) / 10;
  const minBpm = Math.round(Math.min(...bpmVals) * 10) / 10;
  const maxBpm = Math.round(Math.max(...bpmVals) * 10) / 10;

  return {
    avg_bpm: avgBpm,
    min_bpm: minBpm,
    max_bpm: maxBpm,
    has_tempo_changes: tempoChanges.length > 1 || maxBpm - minBpm >= 4.0,
    tempo_changes: tempoChanges,
    detected_time_signature: detected,
    bar_phases: phases,
    beats,
    duration: Math.round(duration * 1000) / 1000,
    num_samples: numSamples,
    mode: vintageMode ? "vintage" : "standard",
    vintage_mode: vintageMode,
  };
}

export function applyZoneBpmOverridesInBrowser(
  baseMetronome: MetronomeData,
  zones: Array<{ id: string; start: number; end: number; bpm: number }>
): MetronomeData {
  const duration = baseMetronome.duration;
  const meter = baseMetronome.detected_time_signature ?? "4/4";
  const period = SUPPORTED_METERS[meter] ?? 4;
  const barPhases = { ...baseMetronome.bar_phases };

  if (!zones.length) return { ...baseMetronome };

  const cleanZones = zones
    .map((z) => ({
      id: z.id,
      start: Math.max(0, z.start),
      end: Math.min(duration, z.end),
      bpm: Math.max(30, Math.min(260, z.bpm)),
    }))
    .filter((z) => z.end - z.start >= 0.15)
    .sort((a, b) => a.start - b.start);

  let working: Array<[number, number]> = baseMetronome.beats.map((b) => [
    b.time,
    b.bpm,
  ]);

  for (const z of cleanZones) {
    const step = 60 / z.bpm;
    const before = working.filter(([t]) => t < z.start - 0.005);
    const inside = working.filter(
      ([t]) => t >= z.start - 0.005 && t <= z.end + 0.005
    );
    const after = working.filter(([t]) => t > z.end + 0.005);

    const anchor =
      inside.length > 0 && inside[0][0] - z.start <= step * 0.95
        ? inside[0][0]
        : z.start;

    const back: Array<[number, number]> = [];
    for (let cur = anchor - step; cur >= z.start - 0.005; cur -= step) {
      back.push([cur, z.bpm]);
    }
    back.reverse();

    const fwd: Array<[number, number]> = [];
    for (let cur = anchor; cur <= z.end + 0.005; cur += step) {
      fwd.push([cur, z.bpm]);
    }

    const newInside = [...back, ...fwd];
    if (
      after.length > 0 &&
      newInside.length > 0 &&
      after[0][0] - newInside[newInside.length - 1][0] < step * 0.35
    ) {
      newInside.pop();
    }

    working = [...before, ...newInside, ...after];
  }

  working.sort((a, b) => a[0] - b[0]);
  const dedup: Array<[number, number]> = [];
  for (const [t, bpm] of working) {
    if (t < 0 || t > duration - 0.01) continue;
    if (dedup.length === 0 || t - dedup[dedup.length - 1][0] >= 0.14) {
      dedup.push([t, bpm]);
    }
  }

  const phase = barPhases[meter] ?? 0;
  const beats: BeatPoint[] = dedup.map(([t, bpm], idx) => {
    const beatInBar = ((((idx - phase) % period) + period) % period) + 1;
    return {
      index: idx,
      time: Math.round(t * 10000) / 10000,
      beat_in_bar: beatInBar,
      is_downbeat: beatInBar === 1,
      bpm: Math.round(bpm * 10) / 10,
    };
  });

  const bpmArr = beats.length > 0 ? beats.map((b) => b.bpm) : [120];
  return {
    ...baseMetronome,
    avg_bpm: Math.round(median(bpmArr) * 10) / 10,
    min_bpm: Math.round(Math.min(...bpmArr) * 10) / 10,
    max_bpm: Math.round(Math.max(...bpmArr) * 10) / 10,
    has_tempo_changes: true,
    beats,
    mode: "custom",
    edited_zones: cleanZones,
  };
}

export function buildMetronomeFromTapsInBrowser(
  taps: number[],
  duration: number,
  numSamples: number,
  liveTimeline: boolean,
  timeSignature: TimeSignature
): MetronomeData {
  const period = SUPPORTED_METERS[timeSignature] ?? 4;
  const sorted = [...taps].filter((v) => Number.isFinite(v)).sort((a, b) => a - b);
  const dedup: number[] = [];
  for (const t of sorted) {
    if (dedup.length === 0 || t - dedup[dedup.length - 1] >= 0.16) dedup.push(t);
  }
  if (dedup.length < 2) {
    throw new Error("Necesitás al menos 2 golpes (taps) con la barra espaciadora.");
  }

  const rawIbis: number[] = [];
  for (let i = 1; i < dedup.length; i++) {
    const dt = dedup[i] - dedup[i - 1];
    if (dt >= 0.2 && dt <= 2.0) rawIbis.push(dt);
  }
  const medIbi = rawIbis.length > 0 ? median(rawIbis) : 0.5;
  const tapBpm = Math.max(40, Math.min(240, 60 / medIbi));

  let beatTimes: number[] = [];
  let anchorIdx = 0;

  if (liveTimeline && dedup[0] >= 0 && dedup[dedup.length - 1] <= duration + 1.0) {
    const core: number[] = [dedup[0]];
    for (let i = 1; i < dedup.length; i++) {
      const dt = dedup[i] - core[core.length - 1];
      if (dt > medIbi * 1.65) {
        const steps = Math.max(2, Math.round(dt / medIbi));
        for (let k = 1; k < steps; k++) {
          core.push(core[core.length - 1] + dt / steps);
        }
      }
      core.push(dedup[i]);
    }

    const back: number[] = [];
    for (let cur = core[0] - medIbi; cur >= 0; cur -= medIbi) back.push(cur);
    back.reverse();

    const fwd: number[] = [];
    for (let cur = core[core.length - 1] + medIbi; cur <= duration - 0.02; cur += medIbi) {
      fwd.push(cur);
    }

    beatTimes = [...back, ...core, ...fwd].filter(
      (t) => t >= 0 && t <= duration - 0.02
    );
    anchorIdx = back.length;
  } else {
    const step = 60 / tapBpm;
    for (let t = 0; t <= duration - 0.02; t += step) beatTimes.push(t);
  }

  const barPhases: Record<TimeSignature, number> = {
    "4/4": anchorIdx % 4,
    "3/4": anchorIdx % 3,
    "6/8": anchorIdx % 6,
  };
  const phase = barPhases[timeSignature];

  const rawBpms = new Float64Array(beatTimes.length);
  for (let i = 0; i < beatTimes.length; i++) {
    const dt =
      i + 1 < beatTimes.length
        ? beatTimes[i + 1] - beatTimes[i]
        : i > 0
          ? beatTimes[i] - beatTimes[i - 1]
          : medIbi;
    rawBpms[i] = 60 / Math.max(0.22, Math.min(1.8, dt));
  }
  const localBpms = smoothMedian(rawBpms, 3);

  const beats: BeatPoint[] = beatTimes.map((bt, idx) => {
    const beatInBar = ((((idx - phase) % period) + period) % period) + 1;
    return {
      index: idx,
      time: Math.round(bt * 10000) / 10000,
      beat_in_bar: beatInBar,
      is_downbeat: beatInBar === 1,
      bpm: Math.round(localBpms[idx] * 10) / 10,
    };
  });

  const sections = buildTempoSections(
    beatTimes,
    localBpms,
    new Float64Array(0),
    86,
    duration,
    false
  );
  const bpmVals = Array.from(localBpms);
  const avg = Math.round(median(bpmVals) * 10) / 10;

  return {
    avg_bpm: avg,
    min_bpm: Math.round(Math.min(...bpmVals) * 10) / 10,
    max_bpm: Math.round(Math.max(...bpmVals) * 10) / 10,
    has_tempo_changes: sections.length > 1,
    tempo_changes: sections,
    detected_time_signature: timeSignature,
    bar_phases: barPhases,
    beats,
    duration: Math.round(duration * 1000) / 1000,
    num_samples: numSamples,
    mode: "tap",
    vintage_mode: false,
    tap_count: dedup.length,
  };
}

// --- Studio-grade click grain synthesizers (Palito, Campana en el 1, Shaker) ---

function synthPalito(sr: number, isDownbeat: boolean): Float32Array {
  const dur = isDownbeat ? 0.042 : 0.034;
  const n = Math.floor(sr * dur);
  const out = new Float32Array(n);
  const f0 = isDownbeat ? 1760 : 1180;
  const f1 = f0 * 1.52;
  const decayRate = isDownbeat ? 85 : 105;
  const gain = isDownbeat ? 0.9 : 0.64;

  let seed = isDownbeat ? 101 : 202;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return (seed / 0xffffffff) * 2 - 1;
  };

  for (let i = 0; i < n; i++) {
    const t = i / sr;
    const attack = Math.min(1, t / 0.0012);
    const env = Math.exp(-t * decayRate);
    const tone =
      0.72 * Math.sin(2 * Math.PI * f0 * t) +
      0.28 * Math.sin(2 * Math.PI * f1 * t);
    const burst = rand() * Math.exp(-t * 420) * 0.22;
    out[i] = (tone + burst) * env * attack * gain;
  }
  return out;
}

function synthCampana(sr: number, isDownbeat: boolean): Float32Array {
  if (!isDownbeat) return synthPalito(sr, false);
  const dur = 0.135;
  const n = Math.floor(sr * dur);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const t = i / sr;
    const attack = Math.min(1, t / 0.0015);
    const envMain = Math.exp(-t * 28);
    const envHi = Math.exp(-t * 65);
    const p1 = Math.sin(2 * Math.PI * 562 * t);
    const p2 = Math.sin(2 * Math.PI * 845 * t);
    const p3 = Math.sin(2 * Math.PI * 1690 * t);
    const body = Math.tanh(1.5 * (0.55 * p1 + 0.45 * p2)) * envMain;
    const ting = 0.35 * p3 * envHi;
    out[i] = (body + ting) * attack * 0.85;
  }
  return out;
}

function synthShaker(sr: number, isDownbeat: boolean): Float32Array {
  const dur = isDownbeat ? 0.085 : 0.062;
  const n = Math.floor(sr * dur);
  const out = new Float32Array(n);

  let seed = isDownbeat ? 303 : 404;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return (seed / 0xffffffff) * 2 - 1;
  };

  // Highpass-filtered crisp noise shaker
  let prevIn = 0;
  let prevHp = 0;
  const hpCoeff = isDownbeat ? 0.72 : 0.65;
  for (let i = 0; i < n; i++) {
    const t = i / sr;
    const x = rand();
    const hp = hpCoeff * (prevHp + x - prevIn);
    prevIn = x;
    prevHp = hp;
    const attack = Math.min(1, t / (isDownbeat ? 0.006 : 0.008));
    const decay = Math.exp(-t * (isDownbeat ? 42 : 56));
    let sig = hp * attack * decay * (isDownbeat ? 0.85 : 0.58);
    if (isDownbeat) {
      sig += Math.sin(2 * Math.PI * 2200 * t) * Math.exp(-t * 140) * 0.28;
    }
    out[i] = Math.max(-1, Math.min(1, sig));
  }
  return out;
}

export function synthesizeClickTrackInBrowser(
  metronome: MetronomeData,
  sampleRate = 44100,
  sound: ClickSound = "palito",
  timeSignature?: TimeSignature,
  accent: ClickAccent = "accented",
  speed = 1.0,
  targetNumSamples?: number
): StereoAudio {
  const spd = Math.max(0.5, Math.min(2.0, speed));
  const meter = timeSignature ?? metronome.detected_time_signature ?? "4/4";
  const period = SUPPORTED_METERS[meter] ?? 4;
  const phase = metronome.bar_phases?.[meter] ?? 0;

  const baseSamples =
    metronome.num_samples ?? Math.max(1, Math.round(metronome.duration * sampleRate));
  const numSamples =
    targetNumSamples && targetNumSamples > 0
      ? targetNumSamples
      : Math.max(1, Math.round(baseSamples / spd));

  let hi: Float32Array;
  let lo: Float32Array;
  let flatGrain: Float32Array;

  if (sound === "campana") {
    hi = synthCampana(sampleRate, true);
    lo = synthCampana(sampleRate, false);
    flatGrain = hi.map((v) => v * 0.82);
  } else if (sound === "shaker") {
    hi = synthShaker(sampleRate, true);
    lo = synthShaker(sampleRate, false);
    flatGrain = lo.map((v) => v * 1.18);
  } else {
    hi = synthPalito(sampleRate, true);
    lo = synthPalito(sampleRate, false);
    flatGrain = lo.map((v) => v * 1.15);
  }

  const mono = new Float32Array(numSamples);
  for (let i = 0; i < metronome.beats.length; i++) {
    const beat = metronome.beats[i];
    const scaledTime = beat.time / spd;
    const idx = Math.round(scaledTime * sampleRate);
    if (idx < 0 || idx >= numSamples) continue;

    const isDownbeat = ((((i - phase) % period) + period) % period) === 0;
    let grain: Float32Array;
    if (accent === "downbeat_only") {
      if (!isDownbeat) continue;
      grain = hi;
    } else if (accent === "flat") {
      grain = flatGrain;
    } else {
      grain = isDownbeat ? hi : lo;
    }

    const end = Math.min(numSamples, idx + grain.length);
    for (let k = idx; k < end; k++) {
      mono[k] = Math.max(-1, Math.min(1, mono[k] + grain[k - idx]));
    }
  }

  return {
    left: mono,
    right: new Float32Array(mono),
    sampleRate,
  };
}
