/**
 * Pure TypeScript Stereo WSOLA (Waveform Similarity Overlap-Add) time-stretcher.
 * Preserves exact musical pitch across 0.5x .. 2.0x while keeping Left & Right
 * channels strictly phase-locked so stereo imaging and L/R panning stay intact.
 */

export interface StereoAudio {
  left: Float32Array;
  right: Float32Array;
  sampleRate: number;
}

export function timeStretchStereoPreservePitch(
  input: StereoAudio,
  speed: number
): StereoAudio {
  const spd = Math.max(0.5, Math.min(2.0, Math.round(speed * 20) / 20));
  const { left, right, sampleRate } = input;
  const inLen = left.length;

  if (Math.abs(spd - 1.0) < 0.005 || inLen < 2048) {
    return {
      left: new Float32Array(left),
      right: new Float32Array(right),
      sampleRate,
    };
  }

  const outLen = Math.max(1, Math.round(inLen / spd));
  const outL = new Float32Array(outLen);
  const outR = new Float32Array(outLen);
  const norm = new Float32Array(outLen);

  // WSOLA parameters tuned for music @ 44.1 kHz
  const winLen = Math.round(sampleRate * 0.046); // ~46ms window (~2028 samples)
  const synHop = Math.floor(winLen / 2); // 50% overlap (~23ms)
  const anaHop = synHop * spd;
  const searchRadius = Math.round(sampleRate * 0.012); // +/- 12ms similarity search

  // Precompute Hann window
  const hann = new Float32Array(winLen);
  for (let i = 0; i < winLen; i++) {
    hann[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (winLen - 1)));
  }

  // Mono reference for fast linked stereo cross-correlation (keeps L/R phase identical)
  const mono = new Float32Array(inLen);
  for (let i = 0; i < inLen; i++) {
    mono[i] = 0.5 * (left[i] + right[i]);
  }

  // Copy initial frame directly
  const firstLen = Math.min(winLen, inLen, outLen);
  for (let i = 0; i < firstLen; i++) {
    const w = hann[i];
    outL[i] += left[i] * w;
    outR[i] += right[i] * w;
    norm[i] += w;
  }

  let prevAnaPos = 0;
  let frameIdx = 1;
  const stride = 4; // 4x decimated correlation -> 4x faster with identical phase lock

  while (true) {
    const outPos = frameIdx * synHop;
    if (outPos >= outLen) break;

    const nominalAna = Math.round(frameIdx * anaHop);
    if (nominalAna >= inLen) break;

    // Natural continuation point right after previous analysis frame's overlap
    const refPos = prevAnaPos + synHop;
    let bestAna = nominalAna;

    if (refPos + synHop < inLen) {
      const minCand = Math.max(0, nominalAna - searchRadius);
      const maxCand = Math.min(inLen - winLen, nominalAna + searchRadius);

      if (maxCand > minCand) {
        let bestCorr = -Infinity;
        for (let cand = minCand; cand <= maxCand; cand += 2) {
          let corr = 0;
          let energy = 1e-8;
          for (let j = 0; j < synHop; j += stride) {
            const a = mono[refPos + j];
            const b = mono[cand + j];
            corr += a * b;
            energy += b * b;
          }
          const score = corr / Math.sqrt(energy);
          if (score > bestCorr) {
            bestCorr = score;
            bestAna = cand;
          }
        }
      }
    }

    const copyLen = Math.min(winLen, inLen - bestAna, outLen - outPos);
    for (let i = 0; i < copyLen; i++) {
      const w = hann[i];
      outL[outPos + i] += left[bestAna + i] * w;
      outR[outPos + i] += right[bestAna + i] * w;
      norm[outPos + i] += w;
    }

    prevAnaPos = bestAna;
    frameIdx += 1;
  }

  for (let i = 0; i < outLen; i++) {
    const d = norm[i];
    if (d > 1e-5) {
      outL[i] /= d;
      outR[i] /= d;
    }
  }

  return { left: outL, right: outR, sampleRate };
}
