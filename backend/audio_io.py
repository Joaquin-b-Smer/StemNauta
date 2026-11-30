"""
Audio decoding and stereo encoding utilities backed by soundfile + imageio-ffmpeg.
Guarantees zero external system dependencies (bundled ffmpeg binary) and strict
stereo (2-channel) preservation for WAV and MP3 exports.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Tuple

import imageio_ffmpeg
import numpy as np
import soundfile as sf

TARGET_SAMPLE_RATE = 44100


def get_ffmpeg_path() -> str:
    """Return path to the bundled static ffmpeg executable."""
    return imageio_ffmpeg.get_ffmpeg_exe()


def ensure_stereo(audio: np.ndarray) -> np.ndarray:
    """Ensure audio has shape (2, N) float32."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return np.stack([arr, arr], axis=0)
    if arr.shape[0] == 2:
        return np.ascontiguousarray(arr, dtype=np.float32)
    if arr.shape[1] == 2 and arr.shape[0] != 2:
        return np.ascontiguousarray(arr.T, dtype=np.float32)
    if arr.shape[0] == 1:
        return np.vstack([arr, arr]).astype(np.float32)
    # Multi-channel (>2): downmix to stereo by taking first two channels
    if arr.shape[0] > 2 and arr.shape[0] < arr.shape[1]:
        return np.ascontiguousarray(arr[:2, :], dtype=np.float32)
    return np.ascontiguousarray(arr[:, :2].T, dtype=np.float32)


def load_audio_stereo(
    file_path: str | Path, sample_rate: int = TARGET_SAMPLE_RATE
) -> Tuple[np.ndarray, int]:
    """
    Decode MP3, WAV, FLAC, M4A (or any ffmpeg-supported format) to float32 stereo
    numpy array of shape (2, N) at `sample_rate` Hz.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Archivo de audio no encontrado: {path}")

    # Fast path for lossless WAV/FLAC already at target sample rate
    if path.suffix.lower() in {".wav", ".flac"}:
        try:
            data, sr = sf.read(str(path), dtype="float32", always_2d=True)
            if sr == sample_rate:
                # data is (N, C)
                if data.shape[1] == 1:
                    stereo = np.stack([data[:, 0], data[:, 0]], axis=0)
                else:
                    stereo = np.ascontiguousarray(data[:, :2].T, dtype=np.float32)
                return stereo, sample_rate
        except Exception:
            pass

    # Universal ffmpeg decode to stereo float32 PCM at target sample rate
    ffmpeg = get_ffmpeg_path()
    cmd = [
        ffmpeg,
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(path),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ac",
        "2",
        "-ar",
        str(sample_rate),
        "pipe:1",
    ]
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=creationflags,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Error al decodificar el audio con ffmpeg: {err}")

    raw = np.frombuffer(proc.stdout, dtype=np.float32)
    if raw.size < 2:
        raise ValueError("El archivo de audio está vacío o dañado.")

    # Truncate odd sample if any, reshape (N, 2) -> (2, N)
    n_samples = raw.size // 2
    stereo = np.ascontiguousarray(raw[: n_samples * 2].reshape(n_samples, 2).T)
    return stereo, sample_rate


def save_wav_stereo(
    output_path: str | Path,
    audio_stereo: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
    subtype: str = "PCM_16",
) -> Path:
    """Write a guaranteed 2-channel stereo WAV file."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    stereo = ensure_stereo(audio_stereo)
    clipped = np.clip(stereo, -1.0, 1.0)
    # soundfile expects (N, 2)
    sf.write(str(out), clipped.T, sample_rate, format="WAV", subtype=subtype)
    return out


def save_mp3_stereo(
    output_path: str | Path,
    audio_stereo: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
    bitrate: str = "256k",
) -> Path:
    """
    Write a guaranteed 2-channel discrete stereo MP3 file using bundled ffmpeg
    (libmp3lame, -ac 2, -joint_stereo 0) so L/R panning is strictly preserved.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    stereo = ensure_stereo(audio_stereo)
    clipped = np.clip(stereo, -1.0, 1.0).astype(np.float32)
    interleaved = np.ascontiguousarray(clipped.T).tobytes()

    ffmpeg = get_ffmpeg_path()
    cmd = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-f",
        "f32le",
        "-ar",
        str(sample_rate),
        "-ac",
        "2",
        "-i",
        "pipe:0",
        "-ac",
        "2",
        "-c:a",
        "libmp3lame",
        "-b:a",
        bitrate,
        "-joint_stereo",
        "0",
        str(out),
    ]
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    proc = subprocess.run(
        cmd,
        input=interleaved,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=creationflags,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Error al codificar MP3 estéreo: {err}")
    return out


def time_stretch_wav_preserve_pitch(
    input_wav: str | Path,
    output_wav: str | Path,
    speed: float,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> Path:
    """
    Time-stretch a stereo WAV file to `speed` (0.5..2.0) while preserving exact
    musical pitch using FFmpeg's WSOLA `atempo` stereo filter.
    """
    spd = max(0.5, min(2.0, round(float(speed), 2)))
    src = Path(input_wav)
    dst = Path(output_wav)
    dst.parent.mkdir(parents=True, exist_ok=True)

    if abs(spd - 1.0) < 1e-3:
        return src

    ffmpeg = get_ffmpeg_path()
    cmd = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-i",
        str(src),
        "-filter:a",
        f"atempo={spd:.4f}",
        "-ac",
        "2",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        str(dst),
    ]
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=creationflags,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Error al cambiar velocidad sin alterar el tono: {err}")
    return dst


def compute_waveform_peaks(audio_stereo: np.ndarray, num_bars: int = 160) -> list[float]:
    """Compute normalized peak amplitude envelope for the UI waveform timeline."""
    stereo = ensure_stereo(audio_stereo)
    mono = 0.5 * (np.abs(stereo[0]) + np.abs(stereo[1]))
    total = mono.shape[0]
    if total == 0:
        return [0.0] * num_bars

    chunk = max(1, total // num_bars)
    peaks: list[float] = []
    for i in range(num_bars):
        start = i * chunk
        end = total if i == num_bars - 1 else min(total, (i + 1) * chunk)
        if start >= total:
            peaks.append(0.0)
        else:
            peaks.append(float(np.max(mono[start:end])))

    max_peak = max(peaks) if peaks else 0.0
    if max_peak > 1e-6:
        peaks = [round(p / max_peak, 4) for p in peaks]
    return peaks
