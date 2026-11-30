"""
StemNauta Local FastAPI Server (Web App Engine).
- Runs 100% locally on 127.0.0.1 (zero cloud uploads, zero telemetry).
- Always separates into 5 fixed stems: Voz, Batería, Bajo, Guitarra, Otros (+ Click).
- Supports dynamic beat tracking (Standard & Vintage / No-Metronome mode)
  plus live Manual TAP Tempo (Spacebar) with instant click track regeneration.
- Serves the compiled web frontend (`../dist`) when available.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Dict, List, Literal

import numpy as np
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from audio_io import (
    TARGET_SAMPLE_RATE,
    compute_waveform_peaks,
    load_audio_stereo,
    save_wav_stereo,
)
from metronome import (
    analyze_beats_and_tempo,
    apply_zone_bpm_overrides,
    build_metronome_from_taps,
)
from mixer_export import (
    EXPORT_FILENAMES,
    ensure_speed_stems,
    format_speed_tag,
    get_or_create_click_wav,
    get_stem_wav_for_speed,
    invalidate_click_cache,
    normalize_speed,
    render_current_mix,
    render_individual_stems_zip,
    sanitize_filename,
)
from separator import (
    FIXED_STEM_IDS,
    detect_compute_device,
    get_models_status,
    separate_stems,
)

BASE_DIR = Path(__file__).resolve().parent
DIST_DIR = BASE_DIR.parent / "dist"
JOBS_DIR = Path(os.environ.get("STEMNAUTA_JOBS_DIR", str(BASE_DIR / "jobs")))
JOBS_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".mp3", ".wav", ".flac", ".m4a"}

TRACK_META = {
    "vocals": {"label": "Voz", "subtitle": "voz.wav"},
    "drums": {"label": "Batería", "subtitle": "bateria.wav"},
    "bass": {"label": "Bajo", "subtitle": "bajo.wav"},
    "guitar": {"label": "Guitarra", "subtitle": "guitarra.wav"},
    "other": {"label": "Otros", "subtitle": "Piano, sintes, FX"},
    "click": {"label": "Click", "subtitle": "Metrónomo"},
}

app = FastAPI(title="StemNauta by JoApps — Local Web Engine", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition"],
)

_JOBS_LOCK = threading.Lock()
_JOBS: Dict[str, dict] = {}


class ChannelExportConfig(BaseModel):
    id: str
    volume: float = Field(default=1.0, ge=0.0, le=1.5)
    pan: float = Field(default=0.0, ge=-100.0, le=100.0)
    muted: bool = False
    solo: bool = False


class ExportRequest(BaseModel):
    format: Literal["wav", "mp3"] = "wav"
    click_sound: Literal["palito", "campana", "shaker"] = "palito"
    time_signature: Literal["4/4", "3/4", "6/8"] = "4/4"
    click_accent: Literal["accented", "flat", "downbeat_only"] = "accented"
    metronome_mode: Literal["standard", "vintage", "tap", "custom"] = "standard"
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    channels: List[ChannelExportConfig]


class SpeedPrepareRequest(BaseModel):
    speed: float = Field(default=1.0, ge=0.5, le=2.0)


class MetronomeModeRequest(BaseModel):
    mode: Literal["standard", "vintage"] = "standard"


class MetronomeTapRequest(BaseModel):
    taps: List[float] = Field(..., min_length=2)
    live_timeline: bool = True
    time_signature: Literal["4/4", "3/4", "6/8"] = "4/4"


class ZoneBpmOverride(BaseModel):
    id: str = ""
    start: float = Field(..., ge=0.0)
    end: float = Field(..., gt=0.0)
    bpm: float = Field(..., ge=30.0, le=260.0)


class MetronomeZonesRequest(BaseModel):
    base_mode: Literal["standard", "vintage", "tap"] = "standard"
    zones: List[ZoneBpmOverride]


def _update_job(job_id: str, **fields):
    with _JOBS_LOCK:
        if job_id in _JOBS:
            _JOBS[job_id].update(fields)


def _get_job_or_404(job_id: str) -> dict:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Trabajo no encontrado.")
        return dict(job)


def _reconstruct_mix_from_stems(job_dir: Path) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Reconstruct full mix + drums + bass directly from saved separated WAV stems."""
    drums = None
    bass = None
    mix_acc = None
    for sid in FIXED_STEM_IDS:
        p = job_dir / f"{sid}.wav"
        if not p.exists():
            continue
        arr, _ = load_audio_stereo(p, sample_rate=TARGET_SAMPLE_RATE)
        if sid == "drums":
            drums = arr
        elif sid == "bass":
            bass = arr
        if mix_acc is None:
            mix_acc = arr.astype(np.float64)
        else:
            n = min(mix_acc.shape[1], arr.shape[1])
            mix_acc[:, :n] += arr[:, :n].astype(np.float64)
    if mix_acc is None:
        raise FileNotFoundError("No se encontraron pistas separadas en el trabajo.")
    return mix_acc.astype(np.float32), drums, bass


def _run_separation_pipeline(job_id: str, input_path: Path, original_name: str):
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    started_at = time.monotonic()

    try:
        _update_job(
            job_id,
            status="processing",
            stage="decoding",
            message="Cargando y decodificando audio localmente...",
            progress=4.0,
            eta_seconds=None,
        )

        audio_stereo, sr = load_audio_stereo(input_path, sample_rate=TARGET_SAMPLE_RATE)
        duration = round(audio_stereo.shape[1] / float(sr), 3)
        waveform = compute_waveform_peaks(audio_stereo, num_bars=180)

        _update_job(job_id, duration=duration, waveform=waveform, progress=8.0)

        def on_sep_progress(info: dict):
            _update_job(
                job_id,
                stage=info.get("stage", "separating"),
                message=info.get("message", "Separando en 5 pistas..."),
                progress=info.get("progress", 20.0),
                eta_seconds=info.get("eta_seconds"),
                downloading_model=bool(info.get("downloading_model", False)),
            )

        stems, device_info = separate_stems(
            audio_stereo,
            sample_rate=sr,
            progress_cb=on_sep_progress,
        )

        _update_job(
            job_id,
            stage="metronome",
            message="Detectando tempo dinámico, cambios de BPM, compás y tiempo 1...",
            progress=86.0,
            eta_seconds=3,
            downloading_model=False,
            device=device_info,
        )

        metronome_data = analyze_beats_and_tempo(
            full_mix_stereo=audio_stereo,
            drums_stereo=stems.get("drums"),
            bass_stereo=stems.get("bass"),
            sample_rate=sr,
            vintage_mode=False,
        )

        _update_job(
            job_id,
            stage="saving",
            message="Generando metrónomo inteligente y guardando las 5 pistas estéreo...",
            progress=92.0,
            eta_seconds=1,
        )

        metro_json = json.dumps(metronome_data)
        (job_dir / "metronome.json").write_text(metro_json, encoding="utf-8")
        (job_dir / "metronome_standard.json").write_text(metro_json, encoding="utf-8")

        tracks_info: List[dict] = []
        for stem_id in FIXED_STEM_IDS:
            if stem_id in stems:
                save_wav_stereo(job_dir / f"{stem_id}.wav", stems[stem_id], sample_rate=sr)
                tracks_info.append(
                    {
                        "id": stem_id,
                        "label": TRACK_META[stem_id]["label"],
                        "subtitle": TRACK_META[stem_id]["subtitle"],
                        "export_name": EXPORT_FILENAMES[stem_id],
                        "is_click": False,
                    }
                )

        detected_meter = metronome_data.get("detected_time_signature", "4/4")
        get_or_create_click_wav(
            job_dir,
            click_sound="palito",
            time_signature=detected_meter,
            click_accent="accented",
            metronome_mode="standard",
            sample_rate=sr,
        )

        tracks_info.append(
            {
                "id": "click",
                "label": "Click",
                "subtitle": "Metrónomo",
                "export_name": "click_metronomo",
                "is_click": True,
            }
        )

        elapsed = round(time.monotonic() - started_at, 1)
        _update_job(
            job_id,
            status="completed",
            stage="done",
            message="¡Separación en 5 pistas y metrónomo inteligente listos!",
            progress=100.0,
            eta_seconds=0,
            downloading_model=False,
            elapsed_seconds=elapsed,
            tracks=tracks_info,
            metronome=metronome_data,
            device=device_info,
        )
    except Exception as exc:
        _update_job(
            job_id,
            status="error",
            stage="error",
            message=f"Error al procesar la canción: {exc}",
            error=str(exc),
            eta_seconds=None,
            downloading_model=False,
        )
    finally:
        try:
            if input_path.exists():
                input_path.unlink()
        except OSError:
            pass


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "app": "StemNauta",
        "version": "1.0.0",
        "offline_local": True,
        "stems_count": 5,
        "device": detect_compute_device(),
        "models": get_models_status(),
    }


@app.get("/api/models")
def models_status():
    return {
        "device": detect_compute_device(),
        **get_models_status(),
    }


@app.post("/api/separate")
async def start_separation(
    file: UploadFile = File(...),
):
    filename = file.filename or "cancion.mp3"
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Formato no soportado. Subí un archivo MP3, WAV, FLAC o M4A.",
        )

    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    input_path = job_dir / f"input{ext}"

    with open(input_path, "wb") as out_f:
        shutil.copyfileobj(file.file, out_f)

    device_info = detect_compute_device()
    job_record = {
        "job_id": job_id,
        "filename": filename,
        "status": "queued",
        "stage": "queued",
        "message": "Preparando separación local en 5 pistas...",
        "progress": 1.0,
        "eta_seconds": None,
        "downloading_model": False,
        "duration": 0.0,
        "waveform": [],
        "tracks": [],
        "metronome": None,
        "device": device_info,
        "error": None,
    }
    with _JOBS_LOCK:
        _JOBS[job_id] = job_record

    worker = threading.Thread(
        target=_run_separation_pipeline,
        args=(job_id, input_path, filename),
        daemon=True,
    )
    worker.start()

    return {"job_id": job_id, "status": "queued", "device": device_info}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    return _get_job_or_404(job_id)


@app.post("/api/jobs/{job_id}/metronome/mode")
def switch_metronome_mode(job_id: str, req: MetronomeModeRequest):
    """Switch between Standard Dynamic and Vintage / No-Metronome tracking without re-separating."""
    job = _get_job_or_404(job_id)
    if job["status"] != "completed":
        raise HTTPException(status_code=409, detail="El trabajo aún no terminó.")

    job_dir = JOBS_DIR / job_id
    mode_file = job_dir / f"metronome_{req.mode}.json"

    if mode_file.exists():
        metronome_data = json.loads(mode_file.read_text(encoding="utf-8"))
    else:
        full_mix, drums, bass = _reconstruct_mix_from_stems(job_dir)
        metronome_data = analyze_beats_and_tempo(
            full_mix_stereo=full_mix,
            drums_stereo=drums,
            bass_stereo=bass,
            sample_rate=TARGET_SAMPLE_RATE,
            vintage_mode=(req.mode == "vintage"),
        )
        mode_file.write_text(json.dumps(metronome_data), encoding="utf-8")

    (job_dir / "metronome.json").write_text(json.dumps(metronome_data), encoding="utf-8")
    _update_job(job_id, metronome=metronome_data)
    return {"metronome": metronome_data}


@app.post("/api/jobs/{job_id}/metronome/tap")
def apply_manual_tap(job_id: str, req: MetronomeTapRequest):
    """Build and persist a custom beat grid from the user's manual Spacebar taps."""
    job = _get_job_or_404(job_id)
    if job["status"] != "completed":
        raise HTTPException(status_code=409, detail="El trabajo aún no terminó.")

    job_dir = JOBS_DIR / job_id
    base_meta_path = job_dir / "metronome_standard.json"
    if not base_meta_path.exists():
        base_meta_path = job_dir / "metronome.json"
    base_meta = json.loads(base_meta_path.read_text(encoding="utf-8"))

    duration = float(base_meta.get("duration") or job.get("duration") or 0.0)
    num_samples = int(base_meta.get("num_samples") or int(round(duration * TARGET_SAMPLE_RATE)))

    try:
        metronome_data = build_metronome_from_taps(
            taps=req.taps,
            duration=duration,
            num_samples=num_samples,
            live_timeline=req.live_timeline,
            time_signature=req.time_signature,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    # Invalidate old cached TAP click tracks so new taps render fresh audio immediately
    invalidate_click_cache(job_dir, metronome_mode="tap")
    (job_dir / "metronome_tap.json").write_text(json.dumps(metronome_data), encoding="utf-8")
    (job_dir / "metronome.json").write_text(json.dumps(metronome_data), encoding="utf-8")
    _update_job(job_id, metronome=metronome_data)
    return {"metronome": metronome_data}


@app.post("/api/jobs/{job_id}/metronome/zones")
def apply_zone_edits(job_id: str, req: MetronomeZonesRequest):
    """Recalculate click beats ONLY inside user-edited zones and persist as custom metronome."""
    job = _get_job_or_404(job_id)
    if job["status"] != "completed":
        raise HTTPException(status_code=409, detail="El trabajo aún no terminó.")

    job_dir = JOBS_DIR / job_id
    base_file = job_dir / f"metronome_{req.base_mode}.json"
    if not base_file.exists():
        base_file = job_dir / "metronome_standard.json"
    if not base_file.exists():
        base_file = job_dir / "metronome.json"

    base_meta = json.loads(base_file.read_text(encoding="utf-8"))
    updated = apply_zone_bpm_overrides(
        base_metronome=base_meta,
        zones=[z.model_dump() for z in req.zones],
    )

    invalidate_click_cache(job_dir, metronome_mode="custom")
    (job_dir / "metronome_custom.json").write_text(json.dumps(updated), encoding="utf-8")
    (job_dir / "metronome.json").write_text(json.dumps(updated), encoding="utf-8")
    _update_job(job_id, metronome=updated)
    return {"metronome": updated}


@app.post("/api/jobs/{job_id}/metronome/reset")
def reset_metronome_auto(job_id: str):
    """Restore original automatic detection, discarding all manual BPM/TAP overrides."""
    job = _get_job_or_404(job_id)
    if job["status"] != "completed":
        raise HTTPException(status_code=409, detail="El trabajo aún no terminó.")

    job_dir = JOBS_DIR / job_id
    std_file = job_dir / "metronome_standard.json"
    if not std_file.exists():
        std_file = job_dir / "metronome.json"

    base_meta = json.loads(std_file.read_text(encoding="utf-8"))
    invalidate_click_cache(job_dir, metronome_mode="custom")
    invalidate_click_cache(job_dir, metronome_mode="tap")
    for p in (job_dir / "metronome_custom.json", job_dir / "metronome_tap.json"):
        p.unlink(missing_ok=True)
    (job_dir / "metronome.json").write_text(json.dumps(base_meta), encoding="utf-8")
    _update_job(job_id, metronome=base_meta)
    return {"metronome": base_meta}


@app.post("/api/jobs/{job_id}/speed")
def prepare_speed(job_id: str, req: SpeedPrepareRequest):
    """Pre-stretch all 5 stems in parallel with pitch preservation for `req.speed` (0.5x..2.0x)."""
    job = _get_job_or_404(job_id)
    if job["status"] != "completed":
        raise HTTPException(status_code=409, detail="El trabajo aún no terminó.")

    job_dir = JOBS_DIR / job_id
    spd = normalize_speed(req.speed)
    if abs(spd - 1.0) >= 1e-3:
        ensure_speed_stems(job_dir, speed=spd, sample_rate=TARGET_SAMPLE_RATE)
    return {"speed": spd, "ready": True}


@app.get("/api/jobs/{job_id}/audio/{track_id}")
def get_track_audio(
    job_id: str,
    track_id: str,
    sound: str = "palito",
    meter: str = "4/4",
    accent: str = "accented",
    mode: str = "standard",
    speed: float = 1.0,
):
    job = _get_job_or_404(job_id)
    if job["status"] != "completed":
        raise HTTPException(status_code=409, detail="El trabajo aún no terminó.")

    job_dir = JOBS_DIR / job_id
    spd = normalize_speed(speed)
    if track_id == "click":
        audio_path = get_or_create_click_wav(
            job_dir,
            click_sound=sound,
            time_signature=meter,
            click_accent=accent,
            metronome_mode=mode,
            speed=spd,
        )
    else:
        if track_id not in TRACK_META:
            raise HTTPException(status_code=400, detail="Pista desconocida.")
        audio_path = get_stem_wav_for_speed(job_dir, track_id, speed=spd)

    if not audio_path.exists():
        raise HTTPException(status_code=404, detail="Archivo de pista no encontrado.")

    return FileResponse(
        path=str(audio_path),
        media_type="audio/wav",
        filename=audio_path.name,
    )


@app.post("/api/jobs/{job_id}/export/mix")
def export_mix(job_id: str, req: ExportRequest, background_tasks: BackgroundTasks):
    job = _get_job_or_404(job_id)
    if job["status"] != "completed":
        raise HTTPException(status_code=409, detail="La canción todavía se está procesando.")

    job_dir = JOBS_DIR / job_id
    exports_dir = job_dir / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)

    base = sanitize_filename(job["filename"])
    ext = req.format
    spd = normalize_speed(req.speed)
    speed_part = f"_{format_speed_tag(spd)}" if abs(spd - 1.0) >= 1e-3 else ""
    out_name = f"{base}{speed_part}_mezcla.{ext}"
    out_path = exports_dir / f"mix_{uuid.uuid4().hex[:8]}.{ext}"

    render_current_mix(
        job_dir=job_dir,
        channels=[c.model_dump() for c in req.channels],
        click_sound=req.click_sound,
        time_signature=req.time_signature,
        click_accent=req.click_accent,
        metronome_mode=req.metronome_mode,
        speed=spd,
        fmt=req.format,
        output_path=out_path,
    )

    background_tasks.add_task(lambda p=out_path: p.unlink(missing_ok=True))
    media_type = "audio/mpeg" if ext == "mp3" else "audio/wav"
    return FileResponse(
        path=str(out_path),
        media_type=media_type,
        filename=out_name,
    )


@app.post("/api/jobs/{job_id}/export/stems")
def export_stems(job_id: str, req: ExportRequest, background_tasks: BackgroundTasks):
    job = _get_job_or_404(job_id)
    if job["status"] != "completed":
        raise HTTPException(status_code=409, detail="La canción todavía se está procesando.")

    job_dir = JOBS_DIR / job_id
    exports_dir = job_dir / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)

    base = sanitize_filename(job["filename"])
    spd = normalize_speed(req.speed)
    speed_part = f"_{format_speed_tag(spd)}" if abs(spd - 1.0) >= 1e-3 else ""
    out_name = f"{base}{speed_part}_pistas_{req.format}.zip"
    out_path = exports_dir / f"stems_{uuid.uuid4().hex[:8]}.zip"

    render_individual_stems_zip(
        job_dir=job_dir,
        channels=[c.model_dump() for c in req.channels],
        click_sound=req.click_sound,
        time_signature=req.time_signature,
        click_accent=req.click_accent,
        metronome_mode=req.metronome_mode,
        speed=spd,
        fmt=req.format,
        output_zip_path=out_path,
    )

    background_tasks.add_task(lambda p=out_path: p.unlink(missing_ok=True))
    return FileResponse(
        path=str(out_path),
        media_type="application/zip",
        filename=out_name,
    )


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str):
    with _JOBS_LOCK:
        _JOBS.pop(job_id, None)
    job_dir = JOBS_DIR / job_id
    if job_dir.exists():
        shutil.rmtree(job_dir, ignore_errors=True)
    return {"deleted": True}


if DIST_DIR.exists() and (DIST_DIR / "index.html").exists():
    app.mount("/", StaticFiles(directory=str(DIST_DIR), html=True), name="webapp")


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("STEMNAUTA_PORT", "8765"))
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="info")
