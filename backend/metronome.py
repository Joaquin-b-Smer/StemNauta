"""
Smart Metronome & Dynamic Beat / Time Signature (Compás) Tracking Engine.
- High-resolution (hop=256, ~11.6ms) percussive onset & dynamic tempo tracking.
- Octave-consistent dynamic tempo folding prevents erratic half-time (75↔150 BPM)
  or triplet fill (107↔152 BPM) jumps while tracking real human tempo changes.
- Supports TWO automatic tracking modes:
    1. Standard Dynamic Mode (`vintage_mode=False`)
    2. Vintage / No-Metronome Mode (`vintage_mode=True`): lower DP tightness,
       shorter tempo adaptation window, and drift-tolerant transient micro-snap
       for analog/live recordings with human tempo drift.
- Supports Manual TAP Tempo (`build_metronome_from_taps`) so users can tap
  with the Spacebar (live along with the song or freely) and lock the click grid.
- Detects Compás (4/4, 3/4, 6/8) + optimal downbeat (Tiempo 1) phase for every meter.
- Synthesizes 3 click sounds (palito, campana, shaker) × 3 accentuations
  (accented, flat, downbeat_only).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import librosa
import numpy as np
from scipy.signal import butter, filtfilt

CLICK_SOUNDS = ("palito", "campana", "shaker")
CLICK_ACCENTS = ("accented", "flat", "downbeat_only")
SUPPORTED_METERS: Dict[str, int] = {
    "4/4": 4,
    "3/4": 3,
    "6/8": 6,
}


def _bandpass(sig: np.ndarray, low: float, high: float, sr: int, order: int = 3) -> np.ndarray:
    nyq = 0.5 * sr
    lo = max(1e-4, min(0.99, low / nyq))
    hi = max(lo + 1e-4, min(0.999, high / nyq))
    b, a = butter(order, [lo, hi], btype="band")
    return filtfilt(b, a, sig).astype(np.float32)


def _smooth_median(values: np.ndarray, window: int = 3) -> np.ndarray:
    n = len(values)
    if n == 0:
        return values
    half = window // 2
    out = np.empty_like(values)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out[i] = float(np.median(values[lo:hi]))
    return out


def _fold_tempo_to_anchor(
    raw_tempo: np.ndarray,
    anchor: float,
    allow_large_shift_sec: float,
    fps: float,
    smooth_sec: float = 2.0,
) -> np.ndarray:
    """
    Keep local tempo curve on a consistent musical octave around `anchor`,
    folding half-time (~0.5x), double-time (~2x), and brief 2/3 or 3/2 fill artifacts,
    while allowing genuine multi-second tempo changes and human drift.
    """
    n = len(raw_tempo)
    if n == 0:
        return np.array([anchor], dtype=np.float64)

    folded = np.copy(raw_tempo).astype(np.float64)

    # Pass 1: fold pure octave flips (0.5x / 2.0x) into [0.68*anchor, 1.42*anchor]
    for i in range(n):
        t = folded[i]
        while t < anchor * 0.68 and t * 2.0 <= 220.0:
            t *= 2.0
        while t > anchor * 1.42 and t * 0.5 >= 58.0:
            t *= 0.5
        folded[i] = t

    # Pass 2: wide running median captures real long section tempo shifts while ignoring short fills
    win = max(5, int(round(allow_large_shift_sec * fps)))
    if win % 2 == 0:
        win += 1
    half = win // 2
    ref_curve = np.empty_like(folded)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        ref_curve[i] = float(np.median(folded[lo:hi]))

    # Pull isolated 2/3 or 3/2 tom-fill artifacts back toward the local musical pulse
    cleaned = np.copy(folded)
    for i in range(n):
        ref = ref_curve[i]
        t = cleaned[i]
        ratio = t / max(1.0, ref)
        if 0.60 <= ratio <= 0.80:
            cand = t * 1.5
            cleaned[i] = cand if abs(cand - ref) < abs(t - ref) else ref
        elif 1.32 <= ratio <= 1.65:
            cand = t / 1.5
            cleaned[i] = cand if abs(cand - ref) < abs(t - ref) else ref

    # Gentle rolling median smooth to follow real drift without frame jitter
    sm_win = max(5, int(round(smooth_sec * fps)))
    sm_half = sm_win // 2
    out = np.empty_like(cleaned)
    for i in range(n):
        lo = max(0, i - sm_half)
        hi = min(n, i + sm_half + 1)
        out[i] = float(np.median(cleaned[lo:hi]))
    return np.clip(out, 55.0, 215.0)


def _best_phase_for_period(beat_scores: np.ndarray, period: int) -> Tuple[int, float]:
    n = len(beat_scores)
    if n < period:
        return 0, 0.0

    global_std = float(np.std(beat_scores)) + 1e-6
    best_phase = 0
    best_contrast = -1e9

    for phase in range(period):
        downbeats = beat_scores[phase::period]
        if len(downbeats) == 0:
            continue
        mask = np.ones(n, dtype=bool)
        mask[phase::period] = False
        others = beat_scores[mask]
        other_mean = float(np.mean(others)) if len(others) > 0 else 0.0
        contrast = (float(np.mean(downbeats)) - other_mean) / global_std

        if period == 6 and n >= 6:
            sec = beat_scores[(phase + 3) % 6 :: 6]
            if len(sec) > 0:
                sec_boost = (float(np.mean(sec)) - other_mean) / global_std
                contrast = 0.72 * contrast + 0.28 * sec_boost

        if period == 4 and n >= 4:
            sec = beat_scores[(phase + 2) % 4 :: 4]
            if len(sec) > 0:
                sec_boost = (float(np.mean(sec)) - other_mean) / global_std
                contrast = 0.82 * contrast + 0.18 * sec_boost

        if contrast > best_contrast:
            best_contrast = contrast
            best_phase = phase

    return best_phase, float(best_contrast)


def _detect_time_signature(beat_scores: np.ndarray) -> Tuple[str, Dict[str, int]]:
    phases: Dict[str, int] = {}
    contrasts: Dict[str, float] = {}

    for meter, period in SUPPORTED_METERS.items():
        phase, contrast = _best_phase_for_period(beat_scores, period)
        phases[meter] = phase
        contrasts[meter] = contrast

    n = len(beat_scores)
    if n < 12:
        return "4/4", phases

    centered = beat_scores - float(np.mean(beat_scores))
    denom = float(np.dot(centered, centered)) + 1e-8

    def acf(lag: int) -> float:
        if lag >= n:
            return 0.0
        return float(np.dot(centered[:-lag], centered[lag:]) / denom)

    r2 = acf(2)
    r3 = acf(3)
    r4 = acf(4)
    r6 = acf(6)

    score_4 = contrasts["4/4"] * 0.55 + max(0.0, r4) * 1.10 + max(0.0, r2) * 0.20 + 0.08
    score_3 = contrasts["3/4"] * 0.65 + max(0.0, r3) * 1.15 - max(0.0, r4) * 0.30
    score_6 = (
        contrasts["6/8"] * 0.55
        + max(0.0, r6) * 0.90
        + max(0.0, r6 - r3 - 0.12) * 1.80
        - max(0.0, r4) * 0.35
    )

    scores = {"4/4": score_4, "3/4": score_3, "6/8": score_6}
    detected = max(scores, key=lambda k: scores[k])
    return detected, phases


def _snap_beats_to_drum_transients(
    beat_times: np.ndarray,
    dtempo: np.ndarray,
    onset_times_bt: np.ndarray,
    onset_strengths: np.ndarray,
    sr_ana: int,
    hop_length: int,
    vintage_mode: bool,
) -> np.ndarray:
    """
    Micro-snap tracked beats to exact backtracked drum transient attacks (eliminating
    the systematic ~30-35ms librosa peak delay and locking tightly to human drift),
    with IBI sanity guards and midpoint interpolation across silent/half-time gaps.
    """
    if len(beat_times) < 2 or len(onset_times_bt) == 0:
        return beat_times

    strength_thresh = (
        float(np.percentile(onset_strengths, 30 if vintage_mode else 40))
        if len(onset_strengths)
        else 0.0
    )
    max_snap_early = 0.068 if vintage_mode else 0.052  # covers ~35ms librosa lag + drift
    max_snap_late = 0.042 if vintage_mode else 0.030

    snapped = np.copy(beat_times)
    is_anchored = np.zeros(len(beat_times), dtype=bool)

    for i, bt in enumerate(beat_times):
        diffs = onset_times_bt - bt
        mask = (diffs >= -max_snap_early) & (diffs <= max_snap_late)
        idxs = np.where(mask)[0]
        if len(idxs) == 0:
            continue

        best_idx = None
        best_score = -1e9
        for idx in idxs:
            s = onset_strengths[idx] if idx < len(onset_strengths) else 1.0
            if s < strength_thresh:
                continue
            # Slight preference for -22ms (true attack before onset_strength peak)
            dist = abs(onset_times_bt[idx] - (bt - 0.022))
            score = s / (1.0 + dist * 45.0)
            if score > best_score:
                best_score = score
                best_idx = idx

        if best_idx is not None:
            cand = float(onset_times_bt[best_idx])
            # Sanity-check IBI against local expected tempo so 8th-note fills never double-trigger
            f_idx = min(len(dtempo) - 1, max(0, int(round(bt * sr_ana / hop_length))))
            exp_ibi = 60.0 / max(55.0, float(dtempo[f_idx]))
            prev_ok = True
            if i > 0:
                dt_prev = cand - snapped[i - 1]
                min_ratio = 0.72 if vintage_mode else 0.78
                max_ratio = 1.32 if vintage_mode else 1.24
                if dt_prev < exp_ibi * min_ratio or dt_prev > exp_ibi * max_ratio:
                    prev_ok = False
            if prev_ok:
                snapped[i] = cand
                is_anchored[i] = True

    # Smoothly interpolate unanchored beats (e.g. silent half-note gaps / chord holds)
    # directly between their nearest anchored drum hits so the pulse glides cleanly!
    n = len(snapped)
    i = 0
    while i < n:
        if not is_anchored[i]:
            start = i
            while i < n and not is_anchored[i]:
                i += 1
            end = i  # first anchored index after gap (or n)
            left = start - 1
            right = end
            if left >= 0 and right < n and (right - left) <= 6:
                t0 = snapped[left]
                t1 = snapped[right]
                steps = right - left
                for k in range(1, steps):
                    snapped[left + k] = t0 + (t1 - t0) * (k / float(steps))
        else:
            i += 1

    # Guarantee strictly monotonic beats with reasonable spacing
    clean = [float(snapped[0])]
    for t in snapped[1:]:
        if t - clean[-1] >= 0.23:
            clean.append(float(t))
    return np.array(clean, dtype=np.float64)


def _detect_musical_boundaries(
    mix_22: np.ndarray,
    sr_ana: int,
    duration: float,
    min_gap_sec: float = 8.0,
) -> List[float]:
    """
    Detect major musical section boundaries (intro, verse, chorus, solo, outro)
    using combined chroma (harmonic) + RMS energy + spectral contrast novelty.
    """
    if duration < 14.0:
        return []
    hop = 1024  # ~46.4ms/frame — ideal scale for structural boundaries
    fps = sr_ana / float(hop)

    # 1) Harmonic chroma novelty (chord/key/riff transitions)
    chroma = librosa.feature.chroma_stft(y=mix_22, sr=sr_ana, hop_length=hop)
    # 2) Timbral MFCC novelty (instrument entry: vocals, guitar solo, drums drop)
    mfcc = librosa.feature.mfcc(y=mix_22, sr=sr_ana, n_mfcc=12, hop_length=hop)
    # 3) Loudness / energy novelty
    rms = librosa.feature.rms(y=mix_22, hop_length=hop)

    feat = np.vstack([
        librosa.util.normalize(chroma, axis=0),
        librosa.util.normalize(mfcc[1:], axis=0) * 0.7,
        rms / (np.max(rms) + 1e-8) * 1.4,
    ])

    # Checkerboard self-difference over +/- 3 seconds to spot real section changes
    win = max(6, int(round(3.0 * fps)))
    n_frames = feat.shape[1]
    if n_frames <= win * 2 + 2:
        return []

    novelty = np.zeros(n_frames, dtype=np.float64)
    for i in range(win, n_frames - win):
        left_mean = np.mean(feat[:, i - win : i], axis=1)
        right_mean = np.mean(feat[:, i : i + win], axis=1)
        novelty[i] = float(np.linalg.norm(right_mean - left_mean))

    if np.max(novelty) <= 1e-6:
        return []
    novelty = novelty / (np.max(novelty) + 1e-8)

    wait_frames = max(10, int(round(min_gap_sec * fps)))
    peaks = librosa.util.peak_pick(
        novelty,
        pre_max=wait_frames // 2,
        post_max=wait_frames // 2,
        pre_avg=wait_frames,
        post_avg=wait_frames,
        delta=0.14,
        wait=wait_frames,
    )
    times = [
        round(float(librosa.frames_to_time(p, sr=sr_ana, hop_length=hop)), 2)
        for p in peaks
    ]
    return [t for t in times if 5.0 <= t <= duration - 5.0]


def _build_tempo_sections(
    beat_times: np.ndarray,
    local_bpms: np.ndarray,
    duration: float,
    musical_boundaries: Optional[List[float]] = None,
    min_section_sec: float = 5.0,
    max_section_sec: float = 16.0,
    tempo_delta_thresh: float = 1.8,
) -> List[dict]:
    """
    Subdivide the ENTIRE song from 0:00 to `duration` into fine-grained pre-selected
    sections whenever:
      1) A tempo shift >= 1.8 BPM occurs (even small shifts like 133 -> 129 BPM)
      2) Gradual tempo drift accumulates >= 1.5 BPM across >= 5 seconds
      3) A musical section boundary occurs (intro, verse, chorus, solo, outro)
      4) Baseline fallback: at least every 15-16 seconds if tempo is steady
    Returns contiguous sections covering [0, duration] so the user can directly click
    and fine-tune any section without manual waveform dragging.
    """
    if duration <= 0.5:
        return []

    def median_bpm_in(t0: float, t1: float, fallback: float) -> float:
        if len(beat_times) == 0:
            return round(fallback, 1)
        mask = (beat_times >= t0 - 0.05) & (beat_times <= t1 + 0.05)
        vals = local_bpms[mask]
        if len(vals) == 0:
            idx = int(np.argmin(np.abs(beat_times - 0.5 * (t0 + t1))))
            return round(float(local_bpms[idx]), 1)
        return round(float(np.median(vals)), 1)

    fallback_bpm = float(np.median(local_bpms)) if len(local_bpms) else 120.0
    boundaries: List[Tuple[float, str]] = [(0.0, "start")]

    # 1) Add musical section boundaries (snapped to nearest beat if close)
    for mb in (musical_boundaries or []):
        if len(beat_times) > 0:
            nearest_b = float(beat_times[int(np.argmin(np.abs(beat_times - mb)))])
            if abs(nearest_b - mb) <= 0.6:
                mb = nearest_b
        boundaries.append((round(mb, 2), "musical"))

    # 2) Walk beats to detect real tempo shifts (>= tempo_delta_thresh) & gradual drift
    if len(beat_times) >= 8:
        anchor_time = float(beat_times[0])
        anchor_bpm = float(np.median(local_bpms[: min(6, len(local_bpms))]))
        i = 4
        while i < len(beat_times) - 3:
            t_now = float(beat_times[i])
            win_bpm = float(np.median(local_bpms[i : min(len(local_bpms), i + 6)]))
            elapsed = t_now - anchor_time
            diff = abs(win_bpm - anchor_bpm)

            if (elapsed >= min_section_sec and diff >= tempo_delta_thresh) or (
                elapsed >= 9.0 and diff >= 1.6
            ):
                boundaries.append((round(t_now, 2), "tempo"))
                anchor_time = t_now
                anchor_bpm = win_bpm
                i += 5
            else:
                i += 1

    # Merge boundaries that are closer than min_section_sec (preferring tempo > musical)
    boundaries.sort(key=lambda item: item[0])
    merged: List[Tuple[float, str]] = [boundaries[0]]
    for t, reason in boundaries[1:]:
        if t <= min_section_sec or t >= duration - 5.0:
            continue
        prev_t, prev_reason = merged[-1]
        if t - prev_t < min_section_sec:
            if prev_reason != "tempo" and reason == "tempo" and prev_t > 0.0:
                merged[-1] = (t, reason)
            continue
        merged.append((t, reason))

    # Drop redundant tempo cuts whose resulting section median matches the previous section
    # (< 1.8 BPM diff) as long as the combined span stays <= max_section_sec
    pruned: List[Tuple[float, str]] = [merged[0]]
    for idx in range(1, len(merged)):
        t_cur, r_cur = merged[idx]
        t_prev, _ = pruned[-1]
        t_next = merged[idx + 1][0] if idx + 1 < len(merged) else duration
        if r_cur == "tempo" and (t_next - t_prev) <= max_section_sec:
            bpm_left = median_bpm_in(t_prev, t_cur, fallback_bpm)
            bpm_right = median_bpm_in(t_cur, t_next, fallback_bpm)
            if abs(bpm_right - bpm_left) < 1.8:
                continue
        pruned.append((t_cur, r_cur))
    merged = pruned

    # 3) Guarantee baseline subdivision every ~15-16 seconds across long steady spans
    final_cuts: List[Tuple[float, str]] = [merged[0]]
    all_points = merged + [(duration, "end")]
    for idx in range(len(all_points) - 1):
        t0, _ = all_points[idx]
        t1, r1 = all_points[idx + 1]
        span = t1 - t0
        if span > max_section_sec + 2.0:
            n_sub = max(2, int(round(span / 15.0)))
            step_t = span / float(n_sub)
            for k in range(1, n_sub):
                sub_t = t0 + step_t * k
                if len(beat_times) > 0:
                    nearest_b = float(beat_times[int(np.argmin(np.abs(beat_times - sub_t)))])
                    if abs(nearest_b - sub_t) <= 0.6:
                        sub_t = nearest_b
                final_cuts.append((round(sub_t, 2), "interval"))
        if idx + 1 < len(merged):
            final_cuts.append((t1, r1))

    final_cuts.sort(key=lambda item: item[0])

    # Build contiguous section objects [start, end] with accurate local BPM & delta vs previous
    sections: List[dict] = []
    prev_bpm: Optional[float] = None
    for idx, (start_t, reason) in enumerate(final_cuts):
        end_t = final_cuts[idx + 1][0] if idx + 1 < len(final_cuts) else round(duration, 2)
        if end_t - start_t < 0.5:
            continue
        sec_bpm = median_bpm_in(start_t, end_t, fallback_bpm)
        from_bpm = prev_bpm if prev_bpm is not None else sec_bpm
        delta = round(sec_bpm - from_bpm, 1)
        sections.append(
            {
                "id": f"sec_{idx}_{int(round(start_t * 10))}",
                "time": round(start_t, 2),
                "start": round(start_t, 2),
                "end": round(end_t, 2),
                "from_bpm": round(from_bpm, 1),
                "to_bpm": round(sec_bpm, 1),
                "bpm": round(sec_bpm, 1),
                "delta": delta,
                "reason": reason,
            }
        )
        prev_bpm = sec_bpm

    return sections


def _build_tempo_changes(beat_times: np.ndarray, local_bpms: np.ndarray) -> List[dict]:
    duration = float(beat_times[-1]) + 0.5 if len(beat_times) > 0 else 0.0
    return _build_tempo_sections(beat_times, local_bpms, duration)


def analyze_beats_and_tempo(
    full_mix_stereo: np.ndarray,
    drums_stereo: Optional[np.ndarray],
    bass_stereo: Optional[np.ndarray],
    sample_rate: int = 44100,
    vintage_mode: bool = False,
) -> dict:
    """
    Perform high-resolution dynamic beat tracking that follows real tempo changes
    and human drift, detects time signature (4/4, 3/4, 6/8), and finds Beat 1 phase.
    When `vintage_mode=True`, uses looser DP tightness, faster tempo adaptation,
    and stronger drift-tolerant transient snapping for old / no-metronome recordings.
    """
    duration = full_mix_stereo.shape[1] / float(sample_rate)
    if duration < 0.5:
        return {
            "avg_bpm": 120.0,
            "min_bpm": 120.0,
            "max_bpm": 120.0,
            "has_tempo_changes": False,
            "tempo_changes": [],
            "detected_time_signature": "4/4",
            "bar_phases": {"4/4": 0, "3/4": 0, "6/8": 0},
            "beats": [],
            "duration": duration,
            "num_samples": int(full_mix_stereo.shape[1]),
            "mode": "vintage" if vintage_mode else "standard",
            "vintage_mode": vintage_mode,
        }

    sr_ana = 22050
    hop_length = 256  # ~11.6 ms frame resolution (2x sharper than default 512)
    fps = sr_ana / float(hop_length)

    mix_mono = 0.5 * (full_mix_stereo[0] + full_mix_stereo[1])
    mix_22 = librosa.resample(mix_mono, orig_sr=sample_rate, target_sr=sr_ana)

    # Detect actual start of audible music so we don't put phantom clicks in leading silence
    abs_mix = np.abs(mix_22)
    max_amp = float(np.max(abs_mix)) + 1e-8
    audible_idxs = np.where(abs_mix > 0.015 * max_amp)[0]
    audio_start_sec = max(0.0, (float(audible_idxs[0]) / sr_ana) - 0.04) if len(audible_idxs) else 0.0

    # Prefer drums-weighted signal when drums carry real energy
    analysis_sig = mix_22
    trans_sig = mix_22
    if drums_stereo is not None:
        drums_mono = 0.5 * (drums_stereo[0] + drums_stereo[1])
        drums_rms = float(np.sqrt(np.mean(drums_mono**2)))
        mix_rms = float(np.sqrt(np.mean(mix_mono**2))) + 1e-8
        if drums_rms > 0.07 * mix_rms:
            drums_22 = librosa.resample(drums_mono, orig_sr=sample_rate, target_sr=sr_ana)
            analysis_sig = 0.78 * drums_22 + 0.22 * mix_22
            trans_sig = drums_22

    onset_env = librosa.onset.onset_strength(
        y=analysis_sig, sr=sr_ana, hop_length=hop_length, aggregate=np.median
    )
    onset_drums = librosa.onset.onset_strength(
        y=trans_sig, sr=sr_ana, hop_length=hop_length, aggregate=np.median
    )

    # Exact backtracked transient attacks for micro-snapping
    onset_frames_bt = librosa.onset.onset_detect(
        onset_envelope=onset_drums,
        sr=sr_ana,
        hop_length=hop_length,
        backtrack=True,
        delta=0.10,
        wait=6,
    )
    onset_peak_frames = librosa.onset.onset_detect(
        onset_envelope=onset_drums,
        sr=sr_ana,
        hop_length=hop_length,
        backtrack=False,
        delta=0.10,
        wait=6,
    )
    onset_times_bt = librosa.frames_to_time(onset_frames_bt, sr=sr_ana, hop_length=hop_length)
    onset_strengths = np.array(
        [float(onset_drums[min(len(onset_drums) - 1, f)]) for f in onset_peak_frames],
        dtype=np.float64,
    )

    # 1) Global musical anchor tempo (prevents half-time intro lock on rock/metal songs)
    global_t = librosa.feature.tempo(
        onset_envelope=onset_env,
        sr=sr_ana,
        hop_length=hop_length,
        aggregate=np.median,
        start_bpm=125.0,
        std_bpm=1.0,
    )
    anchor_bpm = float(np.atleast_1d(global_t)[0])
    if anchor_bpm < 82.0:
        anchor_bpm *= 2.0
    anchor_bpm = float(np.clip(anchor_bpm, 70.0, 195.0))

    # 2) Frame-wise local dynamic tempo curve (shorter window in Vintage mode)
    ac_sec = 3.8 if vintage_mode else 6.0
    raw_dtempo = librosa.feature.tempo(
        onset_envelope=onset_env,
        sr=sr_ana,
        hop_length=hop_length,
        aggregate=None,
        ac_size=ac_sec,
        start_bpm=anchor_bpm,
        std_bpm=0.95 if vintage_mode else 0.75,
    )
    dynamic_tempo = _fold_tempo_to_anchor(
        raw_dtempo,
        anchor=anchor_bpm,
        allow_large_shift_sec=5.5 if vintage_mode else 9.0,
        fps=fps,
        smooth_sec=1.6 if vintage_mode else 2.8,
    )

    # 3) Dynamic beat tracking (low tightness in Vintage mode -> follows human drift!)
    tightness = 24 if vintage_mode else 55
    try:
        _, beat_frames = librosa.beat.beat_track(
            onset_envelope=onset_env,
            sr=sr_ana,
            hop_length=hop_length,
            bpm=dynamic_tempo,
            tightness=tightness,
            trim=False,
        )
    except Exception:
        _, beat_frames = librosa.beat.beat_track(
            onset_envelope=onset_env,
            sr=sr_ana,
            hop_length=hop_length,
            tightness=tightness,
            trim=False,
        )

    beat_times = librosa.frames_to_time(beat_frames, sr=sr_ana, hop_length=hop_length)
    beat_times = np.asarray(beat_times, dtype=np.float64)
    beat_times = beat_times[
        (beat_times >= audio_start_sec) & (beat_times <= duration - 0.02)
    ]

    # Guard against half-time grid
    if len(beat_times) >= 4:
        med_ibi = float(np.median(np.diff(beat_times)))
        if med_ibi > 0.80:
            mid_times = 0.5 * (beat_times[:-1] + beat_times[1:])
            beat_f = np.clip(
                np.round(beat_times * sr_ana / hop_length).astype(int),
                0,
                len(onset_env) - 1,
            )
            mid_f = np.clip(
                np.round(mid_times * sr_ana / hop_length).astype(int),
                0,
                len(onset_env) - 1,
            )
            if float(np.mean(onset_env[mid_f])) >= 0.35 * float(np.mean(onset_env[beat_f])):
                beat_times = np.sort(np.concatenate([beat_times, mid_times]))

    if len(beat_times) < 2:
        step = 60.0 / max(60.0, min(180.0, anchor_bpm))
        beat_times = np.arange(audio_start_sec, duration - 0.02, step, dtype=np.float64)

    # 4) Micro-snap beats to exact drum transient attacks + interpolate silent gaps
    beat_times = _snap_beats_to_drum_transients(
        beat_times=beat_times,
        dtempo=dynamic_tempo,
        onset_times_bt=onset_times_bt,
        onset_strengths=onset_strengths,
        sr_ana=sr_ana,
        hop_length=hop_length,
        vintage_mode=vintage_mode,
    )

    # Compute local instantaneous BPM per beat from real inter-beat intervals
    if len(beat_times) >= 2:
        ibis = np.clip(np.diff(beat_times), 0.25, 1.5)
        inst_bpms = 60.0 / ibis
        raw_bpms = np.append(inst_bpms, inst_bpms[-1])
        local_bpms = _smooth_median(raw_bpms, window=3 if vintage_mode else 5)
    else:
        local_bpms = np.array([anchor_bpm] * len(beat_times), dtype=np.float64)

    # 5) Downbeat & Compás detection
    low_sig = mix_22
    if bass_stereo is not None and drums_stereo is not None:
        bass_mono = 0.5 * (bass_stereo[0] + bass_stereo[1])
        drums_mono = 0.5 * (drums_stereo[0] + drums_stereo[1])
        low_sig = librosa.resample(
            0.55 * drums_mono + 0.45 * bass_mono, orig_sr=sample_rate, target_sr=sr_ana
        )

    try:
        low_band = _bandpass(low_sig, 35.0, 180.0, sr_ana, order=2)
    except Exception:
        low_band = low_sig

    chroma = librosa.feature.chroma_cqt(y=mix_22, sr=sr_ana, hop_length=512)
    chroma_diff = np.linalg.norm(np.diff(chroma, axis=1, prepend=chroma[:, :1]), axis=0)

    beat_scores = np.zeros(len(beat_times), dtype=np.float64)
    win_samples = int(0.06 * sr_ana)
    for i, bt in enumerate(beat_times):
        center = int(bt * sr_ana)
        s0 = max(0, center - win_samples // 3)
        s1 = min(len(low_band), center + win_samples)
        low_energy = float(np.sqrt(np.mean(low_band[s0:s1] ** 2))) if s1 > s0 else 0.0

        f_idx = min(len(onset_env) - 1, max(0, int(round(bt * sr_ana / hop_length))))
        c_idx = min(len(chroma_diff) - 1, max(0, int(round(bt * sr_ana / 512))))
        onset_val = float(onset_env[f_idx])
        chroma_val = float(chroma_diff[c_idx])

        beat_scores[i] = low_energy * 2.0 + onset_val * 0.4 + chroma_val * 1.2

    detected_meter, bar_phases = _detect_time_signature(beat_scores)
    default_period = SUPPORTED_METERS[detected_meter]
    default_phase = bar_phases[detected_meter]

    beats_list: List[dict] = []
    for i, bt in enumerate(beat_times):
        beat_in_bar = ((i - default_phase) % default_period) + 1
        beats_list.append(
            {
                "index": i,
                "time": round(float(bt), 4),
                "beat_in_bar": int(beat_in_bar),
                "is_downbeat": beat_in_bar == 1,
                "bpm": round(float(local_bpms[i]), 1),
            }
        )

    musical_bounds = _detect_musical_boundaries(mix_22, sr_ana, duration)
    tempo_changes = _build_tempo_sections(
        beat_times=beat_times,
        local_bpms=local_bpms,
        duration=duration,
        musical_boundaries=musical_bounds,
        min_section_sec=8.0 if vintage_mode else 9.0,
        max_section_sec=16.0 if vintage_mode else 18.0,
        tempo_delta_thresh=2.0 if vintage_mode else 2.2,
    )
    avg_bpm = round(float(np.median(local_bpms)), 1) if len(local_bpms) else anchor_bpm
    min_bpm = round(float(np.min(local_bpms)), 1) if len(local_bpms) else avg_bpm
    max_bpm = round(float(np.max(local_bpms)), 1) if len(local_bpms) else avg_bpm

    return {
        "avg_bpm": avg_bpm,
        "min_bpm": min_bpm,
        "max_bpm": max_bpm,
        "has_tempo_changes": len(tempo_changes) > 0 or (max_bpm - min_bpm >= 5.0),
        "tempo_changes": tempo_changes,
        "detected_time_signature": detected_meter,
        "bar_phases": bar_phases,
        "beats": beats_list,
        "duration": round(duration, 3),
        "num_samples": int(full_mix_stereo.shape[1]),
        "mode": "vintage" if vintage_mode else "standard",
        "vintage_mode": vintage_mode,
    }


def build_metronome_from_taps(
    taps: List[float],
    duration: float,
    num_samples: int,
    live_timeline: bool = True,
    time_signature: str = "4/4",
) -> dict:
    """
    Build a complete beat grid from user manual Spacebar taps.
    - If `live_timeline=True` (user tapped while song was playing):
      * Preserves the user's exact tapped beats (supporting real live tempo changes!),
        and extrapolates smoothly backward to 0s using the initial tapped IBI and
        forward to `duration` using the final tapped IBI, with Beat 1 anchored to tap #1!
    - If `live_timeline=False` (user tapped tempo while paused):
      * Computes median BPM from tap intervals and generates a steady grid from 0.0s.
    """
    meter = time_signature if time_signature in SUPPORTED_METERS else "4/4"
    period = SUPPORTED_METERS[meter]

    clean_taps = sorted(float(t) for t in taps if np.isfinite(t))
    if len(clean_taps) < 2:
        raise ValueError("Necesitás al menos 2 golpes (taps) para calcular el tempo.")

    # Filter accidental double-bounce taps (< 160ms apart)
    dedup = [clean_taps[0]]
    for t in clean_taps[1:]:
        if t - dedup[-1] >= 0.16:
            dedup.append(t)
    if len(dedup) < 2:
        raise ValueError("Hacé al menos 2 golpes separados con la barra espaciadora.")

    raw_ibis = np.diff(dedup)
    # Remove extreme pause outliers (> 2.5s) when computing representative tempo
    valid_ibis = raw_ibis[(raw_ibis >= 0.20) & (raw_ibis <= 2.0)]
    if len(valid_ibis) == 0:
        valid_ibis = np.clip(raw_ibis, 0.25, 1.5)

    med_ibi = float(np.median(valid_ibis))
    tap_bpm = float(np.clip(60.0 / med_ibi, 40.0, 240.0))

    if live_timeline and dedup[0] >= 0.0 and dedup[-1] <= duration + 1.0:
        # Use user's exact tapped positions as anchors!
        # Fill any multi-beat gaps between taps smoothly if user paused tapping briefly
        core_beats: List[float] = [dedup[0]]
        for t in dedup[1:]:
            dt = t - core_beats[-1]
            if dt > med_ibi * 1.65:
                steps = max(2, int(round(dt / med_ibi)))
                for k in range(1, steps):
                    core_beats.append(core_beats[-1] + dt / steps)
            core_beats.append(t)

        # Anchor Beat 1 to the user's very first tap!
        first_tap_time = core_beats[0]

        # Extrapolate backward to start of song using initial tapped tempo
        init_ibis = np.diff(core_beats[: min(5, len(core_beats))])
        init_ibi = float(np.median(init_ibis)) if len(init_ibis) else med_ibi
        init_ibi = float(np.clip(init_ibi, 0.25, 1.5))

        back_beats: List[float] = []
        cur = first_tap_time - init_ibi
        while cur >= 0.0:
            back_beats.append(cur)
            cur -= init_ibi
        back_beats.reverse()

        # Extrapolate forward to end of song using final tapped tempo
        tail_ibis = np.diff(core_beats[max(0, len(core_beats) - 5) :])
        tail_ibi = float(np.median(tail_ibis)) if len(tail_ibis) else med_ibi
        tail_ibi = float(np.clip(tail_ibi, 0.25, 1.5))

        fwd_beats: List[float] = []
        cur = core_beats[-1] + tail_ibi
        while cur <= duration - 0.02:
            fwd_beats.append(cur)
            cur += tail_ibi

        beat_times = np.array(back_beats + core_beats + fwd_beats, dtype=np.float64)
        beat_times = beat_times[(beat_times >= 0.0) & (beat_times <= duration - 0.02)]
        anchor_idx = len(back_beats)
    else:
        step = 60.0 / tap_bpm
        beat_times = np.arange(0.0, max(0.1, duration - 0.02), step, dtype=np.float64)
        anchor_idx = 0

    if len(beat_times) >= 2:
        ibis = np.clip(np.diff(beat_times), 0.22, 1.8)
        inst_bpms = 60.0 / ibis
        raw_bpms = np.append(inst_bpms, inst_bpms[-1])
        local_bpms = _smooth_median(raw_bpms, window=3)
    else:
        local_bpms = np.array([tap_bpm] * len(beat_times), dtype=np.float64)

    bar_phases = {
        m: int(anchor_idx % p) for m, p in SUPPORTED_METERS.items()
    }
    phase = bar_phases[meter]

    beats_list: List[dict] = []
    for i, bt in enumerate(beat_times):
        beat_in_bar = ((i - phase) % period) + 1
        beats_list.append(
            {
                "index": i,
                "time": round(float(bt), 4),
                "beat_in_bar": int(beat_in_bar),
                "is_downbeat": beat_in_bar == 1,
                "bpm": round(float(local_bpms[i]), 1),
            }
        )

    tempo_changes = _build_tempo_changes(beat_times, local_bpms)
    avg_bpm = round(float(np.median(local_bpms)), 1) if len(local_bpms) else round(tap_bpm, 1)
    min_bpm = round(float(np.min(local_bpms)), 1) if len(local_bpms) else avg_bpm
    max_bpm = round(float(np.max(local_bpms)), 1) if len(local_bpms) else avg_bpm

    return {
        "avg_bpm": avg_bpm,
        "min_bpm": min_bpm,
        "max_bpm": max_bpm,
        "has_tempo_changes": len(tempo_changes) > 0 or (max_bpm - min_bpm >= 4.0),
        "tempo_changes": tempo_changes,
        "detected_time_signature": meter,
        "bar_phases": bar_phases,
        "beats": beats_list,
        "duration": round(duration, 3),
        "num_samples": int(num_samples),
        "mode": "tap",
        "vintage_mode": False,
        "tap_count": len(dedup),
    }


def apply_zone_bpm_overrides(
    base_metronome: dict,
    zones: List[dict],
) -> dict:
    """
    Recalculate beats ONLY inside each manually edited zone `[start, end]` at the
    user's exact target `bpm`, leaving all beats outside those zones 100% untouched!
    `zones`: list of { "id": str, "start": float, "end": float, "bpm": float }
    """
    duration = float(base_metronome.get("duration", 0.0))
    num_samples = int(base_metronome.get("num_samples", 0))
    meter = base_metronome.get("detected_time_signature", "4/4")
    if meter not in SUPPORTED_METERS:
        meter = "4/4"
    period = SUPPORTED_METERS[meter]
    bar_phases = dict(base_metronome.get("bar_phases", {"4/4": 0, "3/4": 0, "6/8": 0}))

    base_beats = [dict(b) for b in base_metronome.get("beats", [])]
    if not zones:
        return dict(base_metronome)

    # Normalize and sort valid edited zones
    clean_zones = []
    for z in zones:
        s = max(0.0, float(z["start"]))
        e = min(duration, float(z["end"]))
        bpm = max(30.0, min(260.0, float(z["bpm"])))
        if e - s >= 0.15:
            clean_zones.append({"id": z.get("id", ""), "start": s, "end": e, "bpm": bpm})
    clean_zones.sort(key=lambda item: item["start"])

    # Apply each edited zone sequentially so later overrides cleanly win on overlap
    working: List[Tuple[float, float]] = [
        (float(b["time"]), float(b["bpm"])) for b in base_beats
    ]

    for z in clean_zones:
        z_start = z["start"]
        z_end = z["end"]
        z_bpm = z["bpm"]
        step = 60.0 / z_bpm

        before = [(t, bpm) for (t, bpm) in working if t < z_start - 0.005]
        inside = [(t, bpm) for (t, bpm) in working if z_start - 0.005 <= t <= z_end + 0.005]
        after = [(t, bpm) for (t, bpm) in working if t > z_end + 0.005]

        # Anchor inside the zone to the first existing beat near z_start for musical phase lock
        if inside and (inside[0][0] - z_start) <= step * 0.95:
            anchor = inside[0][0]
        else:
            anchor = z_start

        new_inside: List[Tuple[float, float]] = []
        # Fill backward if anchor is nearly a full beat after z_start
        cur = anchor - step
        back: List[Tuple[float, float]] = []
        while cur >= z_start - 0.005:
            back.append((cur, z_bpm))
            cur -= step
        back.reverse()
        new_inside.extend(back)

        # Fill forward across [anchor, z_end]
        cur = anchor
        while cur <= z_end + 0.005:
            new_inside.append((cur, z_bpm))
            cur += step

        # Prevent accidental double-click right at the right boundary with `after[0]`
        if after and new_inside and (after[0][0] - new_inside[-1][0]) < step * 0.35:
            new_inside.pop()

        working = before + new_inside + after

    # Sort & guarantee strictly monotonic beat times
    working.sort(key=lambda item: item[0])
    dedup: List[Tuple[float, float]] = []
    for t, bpm in working:
        if t < 0.0 or t > duration - 0.01:
            continue
        if not dedup or (t - dedup[-1][0]) >= 0.14:
            dedup.append((t, bpm))

    phase = int(bar_phases.get(meter, 0))
    beats_list: List[dict] = []
    for i, (bt, b_bpm) in enumerate(dedup):
        beat_in_bar = ((i - phase) % period) + 1
        beats_list.append(
            {
                "index": i,
                "time": round(float(bt), 4),
                "beat_in_bar": int(beat_in_bar),
                "is_downbeat": beat_in_bar == 1,
                "bpm": round(float(b_bpm), 1),
            }
        )

    bpms_arr = np.array([b["bpm"] for b in beats_list], dtype=np.float64) if beats_list else np.array([120.0])
    avg_bpm = round(float(np.median(bpms_arr)), 1)
    min_bpm = round(float(np.min(bpms_arr)), 1)
    max_bpm = round(float(np.max(bpms_arr)), 1)

    out = dict(base_metronome)
    out.update(
        {
            "avg_bpm": avg_bpm,
            "min_bpm": min_bpm,
            "max_bpm": max_bpm,
            "has_tempo_changes": len(base_metronome.get("tempo_changes", [])) > 0
            or len(clean_zones) > 0
            or (max_bpm - min_bpm >= 4.0),
            "beats": beats_list,
            "mode": "custom",
            "edited_zones": clean_zones,
        }
    )
    return out


def _synth_palito(sr: int, is_downbeat: bool) -> np.ndarray:
    dur = 0.042 if is_downbeat else 0.034
    t = np.arange(int(sr * dur), dtype=np.float32) / float(sr)
    f0 = 1760.0 if is_downbeat else 1180.0
    f1 = f0 * 1.52
    env = np.exp(-t * (85.0 if is_downbeat else 105.0))
    attack = np.minimum(1.0, t / 0.0012)
    tone = 0.72 * np.sin(2.0 * np.pi * f0 * t) + 0.28 * np.sin(2.0 * np.pi * f1 * t)
    rng = np.random.default_rng(101 if is_downbeat else 202)
    burst = rng.standard_normal(len(t)).astype(np.float32) * np.exp(-t * 420.0) * 0.25
    sig = (tone + burst) * env * attack
    gain = 0.90 if is_downbeat else 0.64
    return (sig * gain).astype(np.float32)


def _synth_campana(sr: int, is_downbeat: bool) -> np.ndarray:
    if is_downbeat:
        dur = 0.135
        t = np.arange(int(sr * dur), dtype=np.float32) / float(sr)
        attack = np.minimum(1.0, t / 0.0015)
        env_main = np.exp(-t * 28.0)
        env_hi = np.exp(-t * 65.0)
        p1 = np.sin(2.0 * np.pi * 562.0 * t)
        p2 = np.sin(2.0 * np.pi * 845.0 * t)
        p3 = np.sin(2.0 * np.pi * 1690.0 * t)
        body = np.tanh(1.5 * (0.55 * p1 + 0.45 * p2)) * env_main
        ting = 0.35 * p3 * env_hi
        sig = (body + ting) * attack * 0.85
        return sig.astype(np.float32)
    else:
        return _synth_palito(sr, is_downbeat=False)


def _synth_shaker(sr: int, is_downbeat: bool) -> np.ndarray:
    dur = 0.085 if is_downbeat else 0.062
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float32) / float(sr)
    rng = np.random.default_rng(303 if is_downbeat else 404)
    noise = rng.standard_normal(n).astype(np.float32)
    filtered = _bandpass(
        noise,
        low=4600.0 if is_downbeat else 3600.0,
        high=11500.0 if is_downbeat else 8600.0,
        sr=sr,
        order=3,
    )
    attack = np.minimum(1.0, t / (0.006 if is_downbeat else 0.008))
    decay = np.exp(-t * (42.0 if is_downbeat else 56.0))
    shaker = filtered * attack * decay
    peak = float(np.max(np.abs(shaker))) + 1e-8
    shaker = shaker / peak

    if is_downbeat:
        tick = np.sin(2.0 * np.pi * 2200.0 * t) * np.exp(-t * 140.0) * 0.32
        sig = (0.82 * shaker + tick) * 0.88
    else:
        sig = shaker * 0.60
    return sig.astype(np.float32)


def synthesize_click_track(
    metronome_data: dict,
    sample_rate: int = 44100,
    sound: str = "palito",
    time_signature: Optional[str] = None,
    accent: str = "accented",
    speed: float = 1.0,
    target_num_samples: Optional[int] = None,
) -> np.ndarray:
    """
    Render a stereo (2, num_samples) click track aligned to the beat grid,
    honoring sound (`palito` | `campana` | `shaker`), time signature
    (`4/4` | `3/4` | `6/8`), accentuation (`accented` | `flat` | `downbeat_only`),
    and global playback `speed` (0.5..2.0) with crisp un-stretched click hits!
    """
    if sound not in CLICK_SOUNDS:
        sound = "palito"
    if accent not in CLICK_ACCENTS:
        accent = "accented"

    spd = max(0.5, min(2.0, float(speed)))

    meter = (
        time_signature
        if time_signature in SUPPORTED_METERS
        else metronome_data.get("detected_time_signature", "4/4")
    )
    if meter not in SUPPORTED_METERS:
        meter = "4/4"

    period = SUPPORTED_METERS[meter]
    bar_phases = metronome_data.get("bar_phases", {})
    phase = int(bar_phases.get(meter, 0))
    beats = metronome_data.get("beats", [])
    base_samples = int(metronome_data.get("num_samples", 0))
    num_samples = (
        int(target_num_samples)
        if target_num_samples is not None and target_num_samples > 0
        else max(1, int(round(base_samples / spd)))
    )

    if sound == "palito":
        hi = _synth_palito(sample_rate, True)
        lo = _synth_palito(sample_rate, False)
        flat_grain = _synth_palito(sample_rate, False) * 1.15
    elif sound == "campana":
        hi = _synth_campana(sample_rate, True)
        lo = _synth_campana(sample_rate, False)
        flat_grain = _synth_campana(sample_rate, True) * 0.82
    else:
        hi = _synth_shaker(sample_rate, True)
        lo = _synth_shaker(sample_rate, False)
        flat_grain = _synth_shaker(sample_rate, False) * 1.18

    mono = np.zeros(num_samples, dtype=np.float32)
    for i, beat in enumerate(beats):
        scaled_time = float(beat["time"]) / spd
        idx = int(round(scaled_time * sample_rate))
        if idx < 0 or idx >= num_samples:
            continue

        is_downbeat = ((i - phase) % period) == 0

        if accent == "downbeat_only":
            if not is_downbeat:
                continue
            grain = hi
        elif accent == "flat":
            grain = flat_grain
        else:
            grain = hi if is_downbeat else lo

        end = min(num_samples, idx + len(grain))
        mono[idx:end] += grain[: end - idx]

    mono = np.clip(mono, -1.0, 1.0)
    return np.stack([mono, mono], axis=0)
