"""
StemNauta Backend API — FastAPI + Official Demucs (htdemucs, 4 stems).
100% standalone Docker service using official Demucs weights (no third-party AI hubs or tokens).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import uuid
import zipfile
from pathlib import Path
from typing import List

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

BASE_DIR = Path(__file__).resolve().parent
UPLOADS_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "output"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEMUCS_MODEL = "htdemucs"
EXPECTED_STEMS = ("vocals", "drums", "bass", "other")
ALLOWED_EXTENSIONS = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac"}

app = FastAPI(title="StemNauta Backend", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def sanitize_filename(name: str) -> str:
    stem = Path(name or "audio").stem
    cleaned = re.sub(r"[^\w\s\-áéíóúÁÉÍÓÚñÑ]", "", stem).strip()
    cleaned = re.sub(r"\s+", "_", cleaned).strip("_")
    return cleaned[:60] or "stemnauta_stems"


def cleanup_dirs(paths: List[Path]) -> None:
    for path in paths:
        shutil.rmtree(path, ignore_errors=True)


@app.get("/")
def root():
    return {"status": "ok"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/separate")
async def separate_audio(file: UploadFile = File(...)):
    original_name = file.filename or "audio.mp3"
    ext = Path(original_name).suffix.lower() or ".mp3"
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Formato no soportado. Enviá un archivo MP3 o WAV válido.",
        )

    job_id = uuid.uuid4().hex[:12]
    job_upload_dir = UPLOADS_DIR / job_id
    job_output_dir = OUTPUT_DIR / job_id
    job_upload_dir.mkdir(parents=True, exist_ok=True)
    job_output_dir.mkdir(parents=True, exist_ok=True)

    input_path = job_upload_dir / f"input{ext}"
    total_bytes = 0

    try:
        with input_path.open("wb") as out_file:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                out_file.write(chunk)
    except Exception as exc:
        cleanup_dirs([job_upload_dir, job_output_dir])
        raise HTTPException(
            status_code=400, detail=f"Error al recibir el archivo: {exc}"
        )
    finally:
        await file.close()

    if total_bytes == 0:
        cleanup_dirs([job_upload_dir, job_output_dir])
        raise HTTPException(status_code=400, detail="El archivo enviado está vacío.")

    # Run official Demucs (`htdemucs`, 4 stems: vocals, drums, bass, other) on CPU
    cmd = [
        sys.executable,
        "-m",
        "demucs",
        "-n",
        DEMUCS_MODEL,
        "-d",
        "cpu",
        "--out",
        str(job_output_dir),
        str(input_path),
    ]

    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("MKL_NUM_THREADS", "2")

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
    except Exception as exc:
        cleanup_dirs([job_upload_dir, job_output_dir])
        raise HTTPException(
            status_code=500, detail=f"No se pudo iniciar Demucs: {exc}"
        )

    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "").strip()[-400:]
        cleanup_dirs([job_upload_dir, job_output_dir])
        raise HTTPException(
            status_code=500,
            detail=f"Error ejecutando Demucs (código {proc.returncode}): {err_tail}",
        )

    model_out_dir = job_output_dir / DEMUCS_MODEL
    track_dirs = (
        [p for p in model_out_dir.iterdir() if p.is_dir()]
        if model_out_dir.exists()
        else []
    )
    if not track_dirs:
        cleanup_dirs([job_upload_dir, job_output_dir])
        raise HTTPException(
            status_code=500,
            detail="Demucs finalizó pero no se encontró la carpeta de stems generados.",
        )

    stems_dir = track_dirs[0]
    missing = [
        stem for stem in EXPECTED_STEMS if not (stems_dir / f"{stem}.wav").exists()
    ]
    if missing:
        cleanup_dirs([job_upload_dir, job_output_dir])
        raise HTTPException(
            status_code=500,
            detail=f"Faltan stems generados por Demucs: {', '.join(missing)}",
        )

    base_name = sanitize_filename(original_name)
    zip_filename = f"{base_name}_stems.zip"
    zip_path = job_output_dir / zip_filename

    try:
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for stem in EXPECTED_STEMS:
                stem_wav = stems_dir / f"{stem}.wav"
                zf.write(stem_wav, arcname=f"{stem}.wav")
    except Exception as exc:
        cleanup_dirs([job_upload_dir, job_output_dir])
        raise HTTPException(
            status_code=500, detail=f"Error creando el archivo ZIP: {exc}"
        )

    return FileResponse(
        path=str(zip_path),
        media_type="application/zip",
        filename=zip_filename,
        background=BackgroundTask(cleanup_dirs, [job_upload_dir, job_output_dir]),
    )
