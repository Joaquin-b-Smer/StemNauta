"""
Stereo Mixer & Export Engine (WAV, MP3, and Individual Stems ZIP).
- Always 5 fixed musical stems (voz, bateria, bajo, guitarra, otros) + click_metronomo.
- Supports global pitch-preserving practice speed (0.5x .. 2.0x) via parallel
  FFmpeg WSOLA `atempo` stereo time-stretching + crisp scaled click synthesis.
- Implements the EXACT W3C Web Audio StereoPannerNode stereo panning equations
  so exported audio matches real-time mixer playback identically.
- Honors click sound (palito / campana / shaker), time signature (4/4 / 3/4 / 6/8),
  click accentuation (accented / flat / downbeat_only), and metronome mode
  (standard / vintage / tap / custom) in both preview and export.
- Always outputs 2-channel stereo audio (never mono) so L/R pan is strictly preserved.
- Applies automatic peak normalization on mixed exports so audio never clips or distorts.
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import re
import tempfile
import zipfile
from pathlib import Path
from typing import List

import numpy as np
import soundfile as sf

from audio_io import (
    TARGET_SAMPLE_RATE,
    ensure_stereo,
    load_audio_stereo,
    save_mp3_stereo,
    save_wav_stereo,
    time_stretch_wav_preserve_pitch,
)
from metronome import (
    CLICK_ACCENTS,
    CLICK_SOUNDS,
    SUPPORTED_METERS,
    synthesize_click_track,
)

EXPORT_FILENAMES = {
    "vocals": "voz",
    "drums": "bateria",
    "bass": "bajo",
    "guitar": "guitarra",
    "other": "otros",
    "click": "click_metronomo",
}

MUSICAL_STEM_IDS = ("vocals", "drums", "bass", "guitar", "other")
METRONOME_MODES = ("standard", "vintage", "tap", "custom")


def sanitize_filename(name: str) -> str:
    base = Path(name).stem.strip()
    cleaned = re.sub(r"[^\w\s\-áéíóúÁÉÍÓÚñÑ]", "", base)
    cleaned = re.sub(r"\s+", "_", cleaned).strip("_")
    return cleaned[:60] or "stemnauta_audio"


def normalize_speed(speed: float) -> float:
    return max(0.5, min(2.0, round(float(speed) * 20.0) / 20.0))


def format_speed_tag(speed: float) -> str:
    """Format speed cleanly for filenames: 0.75 -> '0.75x', 2.0 -> '2x', 1.5 -> '1.5x'."""
    spd = normalize_speed(speed)
    s = f"{spd:.2f}".rstrip("0").rstrip(".")
    return f"{s}x"


def _speed_dir(job_dir: Path, speed: float) -> Path:
    spd = normalize_speed(speed)
    if abs(spd - 1.0) < 1e-3:
        return job_dir
    slug = f"{spd:.2f}".replace(".", "_")
    return job_dir / f"speed_{slug}"


def ensure_speed_stems(
    job_dir: Path,
    speed: float = 1.0,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> Path:
    """
    Ensure all 5 pitch-preserved time-stretched stereo WAV stems exist for `speed`.
    Uses parallel FFmpeg `atempo` (~0.5-0.9s total) and caches per speed value.
    """
    spd = normalize_speed(speed)
    if abs(spd - 1.0) < 1e-3:
        return job_dir

    out_dir = _speed_dir(job_dir, spd)
    out_dir.mkdir(parents=True, exist_ok=True)

    missing = [
        sid
        for sid in MUSICAL_STEM_IDS
        if (job_dir / f"{sid}.wav").exists() and not (out_dir / f"{sid}.wav").exists()
    ]
    if not missing:
        return out_dir

    def _stretch_one(sid: str):
        time_stretch_wav_preserve_pitch(
            job_dir / f"{sid}.wav",
            out_dir / f"{sid}.wav",
            speed=spd,
            sample_rate=sample_rate,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(missing)) as pool:
        list(pool.map(_stretch_one, missing))

    return out_dir


def get_stem_wav_for_speed(
    job_dir: Path,
    track_id: str,
    speed: float = 1.0,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> Path:
    spd = normalize_speed(speed)
    if abs(spd - 1.0) < 1e-3:
        return job_dir / f"{track_id}.wav"
    sdir = ensure_speed_stems(job_dir, speed=spd, sample_rate=sample_rate)
    return sdir / f"{track_id}.wav"


def invalidate_click_cache(job_dir: Path, metronome_mode: str | None = None) -> None:
    """Remove cached click WAVs across 1x and all speed subdirectories."""
    pattern = f"click_{metronome_mode}_*.wav" if metronome_mode else "click_*.wav"
    for p in job_dir.rglob(pattern):
        try:
            p.unlink()
        except OSError:
            pass


def _detect_stretched_sample_count(job_dir: Path, speed: float) -> int | None:
    """Read exact frame count of stretched vocals/drums WAV so click matches length 1:1."""
    sdir = _speed_dir(job_dir, speed)
    for sid in MUSICAL_STEM_IDS:
        p = sdir / f"{sid}.wav"
        if p.exists():
            try:
                return int(sf.info(str(p)).frames)
            except Exception:
                pass
    return None


def get_or_create_click_wav(
    job_dir: Path,
    click_sound: str = "palito",
    time_signature: str = "4/4",
    click_accent: str = "accented",
    metronome_mode: str = "standard",
    speed: float = 1.0,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> Path:
    """
    Return path to the cached stereo click WAV matching (mode, sound, meter, accent, speed),
    synthesizing crisp un-stretched click hits at exact scaled beat timestamps on demand.
    """
    mode = metronome_mode if metronome_mode in METRONOME_MODES else "standard"
    sound = click_sound if click_sound in CLICK_SOUNDS else "palito"
    meter = time_signature if time_signature in SUPPORTED_METERS else "4/4"
    accent = click_accent if click_accent in CLICK_ACCENTS else "accented"
    spd = normalize_speed(speed)
    meter_slug = meter.replace("/", "_")

    target_dir = _speed_dir(job_dir, spd)
    target_dir.mkdir(parents=True, exist_ok=True)
    click_path = target_dir / f"click_{mode}_{sound}_{meter_slug}_{accent}.wav"
    if click_path.exists():
        return click_path

    meta_path = job_dir / f"metronome_{mode}.json"
    if not meta_path.exists():
        meta_path = job_dir / "metronome.json"
    if not meta_path.exists():
        raise FileNotFoundError("Metadatos del metrónomo no encontrados.")

    metronome_data = json.loads(meta_path.read_text(encoding="utf-8"))
    target_samples = (
        _detect_stretched_sample_count(job_dir, spd)
        if abs(spd - 1.0) >= 1e-3
        else None
    )

    click_audio = synthesize_click_track(
        metronome_data=metronome_data,
        sample_rate=sample_rate,
        sound=sound,
        time_signature=meter,
        accent=accent,
        speed=spd,
        target_num_samples=target_samples,
    )
    save_wav_stereo(click_path, click_audio, sample_rate=sample_rate)
    return click_path


def apply_volume_and_pan_stereo(
    audio_stereo: np.ndarray,
    volume: float,
    pan: float,
) -> np.ndarray:
    stereo = ensure_stereo(audio_stereo)
    vol = max(0.0, min(2.0, float(volume)))
    p = max(-1.0, min(1.0, float(pan) / 100.0))

    in_l = stereo[0].astype(np.float64) * vol
    in_r = stereo[1].astype(np.float64) * vol

    if p <= 0.0:
        x = p + 1.0
        gain_l = math.cos(x * math.pi * 0.5)
        gain_r = math.sin(x * math.pi * 0.5)
        out_l = in_l + in_r * gain_l
        out_r = in_r * gain_r
    else:
        x = p
        gain_l = math.cos(x * math.pi * 0.5)
        gain_r = math.sin(x * math.pi * 0.5)
        out_l = in_l * gain_l
        out_r = in_r + in_l * gain_r

    return np.stack([out_l, out_r], axis=0).astype(np.float32)


def normalize_stereo_mix(
    audio_stereo: np.ndarray,
    target_peak: float = 0.944,
    max_boost_linear: float = 3.162,
) -> np.ndarray:
    stereo = ensure_stereo(audio_stereo).astype(np.float64)
    peak = float(np.max(np.abs(stereo)))
    if peak <= 1e-7:
        return np.zeros_like(stereo, dtype=np.float32)

    scale = target_peak / peak
    if scale > max_boost_linear:
        scale = max_boost_linear

    normalized = stereo * scale
    return np.clip(normalized, -1.0, 1.0).astype(np.float32)


def _resolve_track_path(
    job_dir: Path,
    track_id: str,
    click_sound: str,
    time_signature: str,
    click_accent: str,
    metronome_mode: str,
    speed: float = 1.0,
) -> Path:
    if track_id == "click":
        return get_or_create_click_wav(
            job_dir,
            click_sound=click_sound,
            time_signature=time_signature,
            click_accent=click_accent,
            metronome_mode=metronome_mode,
            speed=speed,
        )
    return get_stem_wav_for_speed(job_dir, track_id, speed=speed)


def _write_stereo_format(
    out_path: Path,
    audio_stereo: np.ndarray,
    fmt: str,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> Path:
    if fmt == "mp3":
        return save_mp3_stereo(out_path, audio_stereo, sample_rate=sample_rate, bitrate="256k")
    return save_wav_stereo(out_path, audio_stereo, sample_rate=sample_rate, subtype="PCM_16")


def render_current_mix(
    job_dir: Path,
    channels: List[dict],
    click_sound: str,
    time_signature: str,
    click_accent: str,
    fmt: str,
    output_path: Path,
    metronome_mode: str = "standard",
    speed: float = 1.0,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> Path:
    spd = normalize_speed(speed)
    if abs(spd - 1.0) >= 1e-3:
        ensure_speed_stems(job_dir, speed=spd, sample_rate=sample_rate)

    any_solo = any(bool(ch.get("solo")) for ch in channels)
    expected_len = 0

    for ch in channels:
        track_path = _resolve_track_path(
            job_dir, ch["id"], click_sound, time_signature, click_accent, metronome_mode, speed=spd
        )
        if track_path.exists():
            arr, _ = load_audio_stereo(track_path, sample_rate=sample_rate)
            expected_len = arr.shape[1]
            break

    if expected_len == 0:
        raise FileNotFoundError("No se encontraron pistas de audio para mezclar.")

    mixed = np.zeros((2, expected_len), dtype=np.float64)

    for ch in channels:
        track_id = ch["id"]
        is_muted = bool(ch.get("muted", False))
        is_solo = bool(ch.get("solo", False))
        audible = is_solo if any_solo else (not is_muted)
        if not audible:
            continue

        track_path = _resolve_track_path(
            job_dir, track_id, click_sound, time_signature, click_accent, metronome_mode, speed=spd
        )
        if not track_path.exists():
            continue

        audio, _ = load_audio_stereo(track_path, sample_rate=sample_rate)
        if audio.shape[1] < expected_len:
            pad = np.zeros((2, expected_len - audio.shape[1]), dtype=np.float32)
            audio = np.concatenate([audio, pad], axis=1)
        elif audio.shape[1] > expected_len:
            audio = audio[:, :expected_len]

        vol = float(ch.get("volume", 1.0))
        pan = float(ch.get("pan", 0.0))
        processed = apply_volume_and_pan_stereo(audio, volume=vol, pan=pan)
        mixed += processed.astype(np.float64)

    normalized = normalize_stereo_mix(mixed.astype(np.float32))
    return _write_stereo_format(output_path, normalized, fmt=fmt, sample_rate=sample_rate)


def render_individual_stems_zip(
    job_dir: Path,
    channels: List[dict],
    click_sound: str,
    time_signature: str,
    click_accent: str,
    fmt: str,
    output_zip_path: Path,
    metronome_mode: str = "standard",
    speed: float = 1.0,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> Path:
    spd = normalize_speed(speed)
    if abs(spd - 1.0) >= 1e-3:
        ensure_speed_stems(job_dir, speed=spd, sample_rate=sample_rate)

    ext = "mp3" if fmt == "mp3" else "wav"
    output_zip_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="stemnauta_zip_") as tmp:
        tmp_dir = Path(tmp)
        with zipfile.ZipFile(output_zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for ch in channels:
                track_id = ch["id"]
                track_path = _resolve_track_path(
                    job_dir, track_id, click_sound, time_signature, click_accent, metronome_mode, speed=spd
                )
                if not track_path.exists():
                    continue

                audio, _ = load_audio_stereo(track_path, sample_rate=sample_rate)
                vol = float(ch.get("volume", 1.0))
                pan = float(ch.get("pan", 0.0))
                processed = apply_volume_and_pan_stereo(audio, volume=vol, pan=pan)

                peak = float(np.max(np.abs(processed)))
                if peak > 0.98:
                    processed = (processed * (0.98 / peak)).astype(np.float32)

                export_name = EXPORT_FILENAMES.get(track_id, track_id)
                stem_out = tmp_dir / f"{export_name}.{ext}"
                _write_stereo_format(stem_out, processed, fmt=fmt, sample_rate=sample_rate)
                zf.write(stem_out, arcname=f"{export_name}.{ext}")

    return output_zip_path
