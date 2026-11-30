"""
Local Demucs 5-stem separation engine (always 5 fixed stems).
- Uses htdemucs_6s locally and merges `piano` into `other` so `Otros` contains
  Piano, Synthesizers, FX, and everything else.
- Fixed output stems: vocals (Voz), drums (Batería), bass (Bajo),
  guitar (Guitarra), other (Otros).
- Auto-detects GPU (CUDA / Apple MPS) or falls back cleanly to multi-threaded CPU.
- Caches Demucs checkpoint locally so after the first one-time download (~175 MB)
  it runs 100% offline.
- Reports real chunk-level progress and accurate ETA.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import torch

# Configure a persistent local cache directory for Demucs models before importing demucs
DEFAULT_MODELS_DIR = Path(
    os.environ.get(
        "STEMNAUTA_MODELS_DIR",
        str(Path(__file__).resolve().parent / "models"),
    )
)
DEFAULT_MODELS_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TORCH_HOME", str(DEFAULT_MODELS_DIR))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from demucs.apply import apply_model  # noqa: E402
from demucs.pretrained import get_model  # noqa: E402

DEMUCS_MODEL_NAME = "htdemucs_6s"
DEMUCS_APPROX_MB = 175
DEMUCS_SIGNATURE_PREFIX = "5c90dfd2"
FIXED_STEM_IDS = ("vocals", "drums", "bass", "guitar", "other")

_MODEL_LOCK = threading.Lock()
_LOADED_MODEL: Optional[torch.nn.Module] = None


def _candidate_cache_roots() -> list[Path]:
    roots: list[Path] = []
    hf_hub = Path(
        os.environ.get(
            "HF_HUB_CACHE",
            str(
                Path(
                    os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))
                )
                / "hub"
            ),
        )
    )
    roots.append(hf_hub)
    torch_home = Path(os.environ.get("TORCH_HOME", str(DEFAULT_MODELS_DIR)))
    roots.append(torch_home / "hub" / "checkpoints")
    return roots


def get_checkpoints_dir() -> Path:
    for root in _candidate_cache_roots():
        if root.exists():
            return root
    return _candidate_cache_roots()[0]


def is_model_cached(model_name: str = DEMUCS_MODEL_NAME) -> bool:
    """Return True if the Demucs 5-stem checkpoint already exists locally."""
    prefix = DEMUCS_SIGNATURE_PREFIX if model_name == DEMUCS_MODEL_NAME else None
    for root in _candidate_cache_roots():
        if not root.exists():
            continue
        for ext in ("*.safetensors", "*.th"):
            pattern = f"{prefix}{ext}" if prefix else ext
            for f in root.rglob(pattern):
                try:
                    if f.stat().st_size > 1_000_000:
                        return True
                except OSError:
                    pass
    return False


def detect_compute_device() -> dict:
    """Detect best available local accelerator (CUDA -> Apple MPS -> CPU)."""
    if torch.cuda.is_available():
        idx = torch.cuda.current_device()
        name = torch.cuda.get_device_name(idx)
        return {
            "device": "cuda",
            "label": f"GPU CUDA ({name})",
            "is_gpu": True,
        }
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return {
            "device": "mps",
            "label": "GPU Apple Silicon (MPS)",
            "is_gpu": True,
        }
    threads = max(1, os.cpu_count() or 4)
    return {
        "device": "cpu",
        "label": f"CPU local ({threads} hilos)",
        "is_gpu": False,
    }


def get_models_status() -> dict:
    return {
        "cache_dir": str(get_checkpoints_dir()),
        "model": {
            "name": DEMUCS_MODEL_NAME,
            "cached": is_model_cached(DEMUCS_MODEL_NAME),
            "approx_mb": DEMUCS_APPROX_MB,
            "stems": list(FIXED_STEM_IDS),
        },
    }


def _load_demucs_model(
    device: str,
    progress_cb: Optional[Callable[[dict], None]] = None,
):
    """Load htdemucs_6s (downloading once if not cached) and cache it in memory."""
    global _LOADED_MODEL
    with _MODEL_LOCK:
        cached_already = is_model_cached(DEMUCS_MODEL_NAME)
        if _LOADED_MODEL is not None:
            _LOADED_MODEL.to(device)
            return _LOADED_MODEL

        if not cached_already and progress_cb:
            progress_cb(
                {
                    "stage": "downloading_model",
                    "message": (
                        f"Descargando modelo Demucs (~{DEMUCS_APPROX_MB} MB) "
                        "por única vez. Luego funcionará 100% offline..."
                    ),
                    "progress": 8.0,
                    "eta_seconds": None,
                    "downloading_model": True,
                }
            )

        orig_download = torch.hub.download_url_to_file
        dl_start = time.monotonic()

        def tracked_download(url, dst, hash_prefix=None, progress=True):
            import urllib.request

            dst_path = Path(dst)
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = Path(str(dst) + ".part")

            req = urllib.request.Request(url, headers={"User-Agent": "StemNauta/1.0"})
            with urllib.request.urlopen(req, timeout=180) as resp:
                total = int(resp.headers.get("Content-Length", "0") or 0)
                downloaded = 0
                chunk_size = 256 * 1024
                last_report = 0.0
                with open(tmp_path, "wb") as f:
                    while True:
                        buf = resp.read(chunk_size)
                        if not buf:
                            break
                        f.write(buf)
                        downloaded += len(buf)
                        now = time.monotonic()
                        if progress_cb and (
                            now - last_report >= 0.35 or (total and downloaded >= total)
                        ):
                            last_report = now
                            frac = (downloaded / total) if total > 0 else 0.0
                            elapsed = max(0.1, now - dl_start)
                            speed = downloaded / elapsed
                            eta = (
                                int((total - downloaded) / speed)
                                if (total > 0 and speed > 0)
                                else None
                            )
                            mb_done = downloaded / (1024 * 1024)
                            mb_tot = (
                                total / (1024 * 1024) if total > 0 else DEMUCS_APPROX_MB
                            )
                            progress_cb(
                                {
                                    "stage": "downloading_model",
                                    "message": (
                                        f"Descargando modelo Demucs: "
                                        f"{mb_done:.1f} / {mb_tot:.1f} MB (solo la primera vez)"
                                    ),
                                    "progress": round(6.0 + frac * 14.0, 1),
                                    "eta_seconds": eta,
                                    "downloading_model": True,
                                }
                            )
            tmp_path.replace(dst_path)

        prev_hf_offline = os.environ.get("HF_HUB_OFFLINE")
        try:
            if cached_already:
                os.environ["HF_HUB_OFFLINE"] = "1"
            else:
                os.environ.pop("HF_HUB_OFFLINE", None)
                torch.hub.download_url_to_file = tracked_download  # type: ignore[assignment]
            model = get_model(DEMUCS_MODEL_NAME)
            model.eval()
            model.to(device)
            _LOADED_MODEL = model
            return model
        finally:
            torch.hub.download_url_to_file = orig_download  # type: ignore[assignment]
            if prev_hf_offline is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev_hf_offline


class _ProgressTqdm:
    """Drop-in tqdm replacement used by demucs.apply.apply_model to stream real progress & ETA."""

    def __init__(self, iterable=None, total=None, callback=None, **kwargs):
        self._iterable = iterable
        self.total = (
            total
            if total is not None
            else (
                len(iterable)
                if iterable is not None and hasattr(iterable, "__len__")
                else 1
            )
        )
        self.n = 0
        self._cb = callback
        self._start = time.monotonic()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def __iter__(self):
        if self._iterable is None:
            return
        for item in self._iterable:
            yield item
            self.update(1)

    def update(self, n=1):
        self.n += n
        if self._cb and self.total and self.total > 0:
            frac = min(1.0, max(0.0, self.n / self.total))
            elapsed = max(0.05, time.monotonic() - self._start)
            eta = int(elapsed * (1.0 - frac) / frac) if frac > 0.02 else None
            self._cb(frac, eta)

    def close(self):
        pass


def separate_stems(
    audio_stereo: np.ndarray,
    sample_rate: int,
    progress_cb: Optional[Callable[[dict], None]] = None,
) -> Tuple[Dict[str, np.ndarray], dict]:
    """
    Separate stereo audio (2, N) at 44100 Hz into ALWAYS 5 fixed Demucs stems:
      vocals, drums, bass, guitar, other (where `other` merges piano + other).
    Returns (stems_dict, device_info).
    """
    device_info = detect_compute_device()
    device = device_info["device"]

    if device == "cpu":
        cpu_count = os.cpu_count() or 4
        torch.set_num_threads(max(1, min(cpu_count, 8)))

    model = _load_demucs_model(device, progress_cb=progress_cb)

    if progress_cb:
        progress_cb(
            {
                "stage": "separating",
                "message": f"Separando en 5 pistas con Demucs en {device_info['label']}...",
                "progress": 20.0,
                "eta_seconds": None,
                "downloading_model": False,
            }
        )

    wav = torch.from_numpy(np.ascontiguousarray(audio_stereo, dtype=np.float32))
    ref = wav.mean(0)
    ref_mean = ref.mean()
    ref_std = ref.std() + 1e-8
    wav_norm = (wav - ref_mean) / ref_std

    import demucs.apply as demucs_apply

    sep_start = time.monotonic()
    duration_sec = audio_stereo.shape[1] / float(sample_rate)

    def on_demucs_frac(frac: float, eta: Optional[int]):
        if progress_cb:
            pct = round(20.0 + frac * 64.0, 1)
            adj_eta = (eta + 3) if eta is not None else None
            progress_cb(
                {
                    "stage": "separating",
                    "message": (
                        f"Separando en 5 pistas con Demucs ({int(frac * 100)}%) "
                        f"en {device_info['label']}..."
                    ),
                    "progress": pct,
                    "eta_seconds": adj_eta,
                    "downloading_model": False,
                }
            )

    orig_tqdm = demucs_apply.tqdm.tqdm

    def patched_tqdm(*args, **kwargs):
        return _ProgressTqdm(*args, callback=on_demucs_frac, **kwargs)

    if progress_cb:
        est_factor = 0.30 if device_info["is_gpu"] else 1.8
        init_eta = max(5, int(duration_sec * est_factor))
        progress_cb(
            {
                "stage": "separating",
                "message": f"Procesando 5 pistas con Demucs en {device_info['label']}...",
                "progress": 22.0,
                "eta_seconds": init_eta,
                "downloading_model": False,
            }
        )

    try:
        demucs_apply.tqdm.tqdm = patched_tqdm
        with torch.no_grad():
            sources = apply_model(
                model,
                wav_norm.unsqueeze(0),
                device=device,
                shifts=1,
                split=True,
                overlap=0.25,
                progress=True,
            )[0]
    finally:
        demucs_apply.tqdm.tqdm = orig_tqdm

    sources = sources * ref_std + ref_mean
    sources_np = sources.cpu().numpy().astype(np.float32)

    raw_stems: Dict[str, np.ndarray] = {}
    for idx, name in enumerate(model.sources):
        raw_stems[name] = np.ascontiguousarray(sources_np[idx], dtype=np.float32)

    # Merge piano into `other` so `Otros` contains Piano, Synths, FX, and everything else
    other_combined = raw_stems.get("other")
    piano_stem = raw_stems.get("piano")
    if other_combined is not None and piano_stem is not None:
        other_final = np.ascontiguousarray(
            (other_combined.astype(np.float64) + piano_stem.astype(np.float64)).astype(
                np.float32
            )
        )
    elif other_combined is not None:
        other_final = other_combined
    else:
        other_final = np.zeros_like(audio_stereo, dtype=np.float32)

    stems: Dict[str, np.ndarray] = {
        "vocals": raw_stems["vocals"],
        "drums": raw_stems["drums"],
        "bass": raw_stems["bass"],
        "guitar": raw_stems["guitar"],
        "other": other_final,
    }

    elapsed_total = round(time.monotonic() - sep_start, 2)
    device_info["elapsed_seconds"] = elapsed_total
    return stems, device_info
