"""FastAPI server for the Brain Organoid Drug Screening Agentic Platform."""

from __future__ import annotations

import os
import shutil
import csv
from io import BytesIO, StringIO
from threading import RLock
from math import isfinite
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from .agents import OrganoidScreeningOrchestrator
from .models import PlateAnalysisResult, PlateManifest, WellMetadata
from .sample_data import ensure_sample_plate

RUNTIME_DIR = Path(os.environ.get("ORGANOID_DATA_DIR", Path.cwd() / "data")).resolve()
DATA_DIR = RUNTIME_DIR / "sample_plate"
OVERLAY_DIR = RUNTIME_DIR / "overlays"
UPLOAD_DIR = RUNTIME_DIR / "uploads"
STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="NeuroOrganoid AI — Agentic CNS Drug Screening Platform",
    version="0.1.0",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_CACHED_RESULT: PlateAnalysisResult | None = None
_CACHED_MANIFEST: PlateManifest | None = None
_CACHE_LOCK = RLock()


def _run_benchmark_plate(force_recompute: bool = False) -> PlateAnalysisResult:
    global _CACHED_RESULT, _CACHED_MANIFEST
    with _CACHE_LOCK:
        if _CACHED_RESULT is not None and not force_recompute:
            return _CACHED_RESULT
        manifest = ensure_sample_plate(DATA_DIR)
        orchestrator = OrganoidScreeningOrchestrator(overlay_dir=OVERLAY_DIR)
        result = orchestrator.run_plate(manifest)
        _CACHED_MANIFEST = manifest
        _CACHED_RESULT = result
        return result


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/plate", response_model=PlateAnalysisResult)
def get_plate_analysis() -> PlateAnalysisResult:
    return _run_benchmark_plate(force_recompute=False)


@app.post("/api/plate/run", response_model=PlateAnalysisResult)
def rerun_plate_analysis(regenerate_data: bool = False) -> PlateAnalysisResult:
    with _CACHE_LOCK:
        if regenerate_data and DATA_DIR.exists():
            shutil.rmtree(DATA_DIR)
        return _run_benchmark_plate(force_recompute=True)


@app.get("/overlays/{filename}")
def get_overlay_image(filename: str) -> FileResponse:
    safe_name = Path(filename).name
    target = OVERLAY_DIR / safe_name
    if not target.exists():
        raise HTTPException(status_code=404, detail="Overlay image not found")
    return FileResponse(target, media_type="image/png")


@app.get("/api/report/markdown")
def download_report_markdown() -> PlainTextResponse:
    result = _run_benchmark_plate(force_recompute=False)
    return PlainTextResponse(
        content=result.report_markdown,
        media_type="text/markdown",
        headers={"Content-Disposition": f'attachment; filename="{result.plate_id}_report.md"'},
    )


@app.post("/api/wells/upload", response_model=PlateAnalysisResult)
async def upload_custom_well(
    well_id: str = Form("U1"),
    compound: str = Form("Custom-Compound"),
    concentration_um: float = Form(10.0),
    image: UploadFile = File(...),
    mea_baseline: UploadFile | None = File(None),
    mea_post: UploadFile | None = File(None),
) -> PlateAnalysisResult:
    """Ingest a user-uploaded organoid microscopy image (+ optional MEA CSVs) and re-run the plate."""
    global _CACHED_RESULT, _CACHED_MANIFEST
    if not isfinite(concentration_um) or not 0.0 <= concentration_um <= 10000.0:
        raise HTTPException(status_code=400, detail="Concentration must be a finite value from 0 to 10000 uM")

    clean_wid = "".join(c for c in well_id.upper() if c.isalnum())[:6] or "U1"
    compound_name = compound.strip() or "Custom-Compound"
    if len(compound_name) > 120:
        raise HTTPException(status_code=400, detail="Compound name is too long")

    img_bytes = await image.read()
    if len(img_bytes) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Microscopy image exceeds 10 MB")
    img_ext = Path(image.filename or "upload.png").suffix.lower()
    if img_ext not in {".png", ".jpg", ".jpeg"}:
        raise HTTPException(status_code=400, detail="Microscopy image must be PNG or JPEG")
    try:
        with Image.open(BytesIO(img_bytes)) as uploaded_image:
            if uploaded_image.format not in {"PNG", "JPEG"}:
                raise HTTPException(status_code=400, detail="Microscopy image must be a PNG or JPEG")
            uploaded_image.verify()
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=400, detail="Microscopy image is not a valid PNG or JPEG") from error

    async def read_mea(upload: UploadFile | None) -> tuple[bytes, str] | None:
        if upload is None or not upload.filename:
            return None
        if Path(upload.filename).suffix.lower() != ".csv":
            raise HTTPException(status_code=400, detail="MEA uploads must be CSV files")
        payload = await upload.read()
        if len(payload) > 2 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="MEA CSV exceeds 2 MB")
        try:
            text = payload.decode("utf-8")
        except UnicodeDecodeError as error:
            raise HTTPException(status_code=400, detail="MEA CSV must be UTF-8 text") from error
        reader = csv.DictReader(StringIO(text))
        if not reader.fieldnames or not {"timestamp_s", "electrode_id"}.issubset(reader.fieldnames):
            raise HTTPException(
                status_code=400,
                detail="MEA CSV must include timestamp_s and electrode_id columns",
            )
        try:
            row_count = 0
            for row in reader:
                timestamp = float(row["timestamp_s"])
                electrode = int(row["electrode_id"])
                if not isfinite(timestamp) or timestamp < 0:
                    raise ValueError
                if electrode < 0:
                    raise ValueError
                row_count += 1
            if row_count == 0:
                raise ValueError
        except (KeyError, TypeError, ValueError) as error:
            raise HTTPException(
                status_code=400,
                detail="MEA CSV contains invalid timestamp_s or electrode_id values",
            ) from error
        return payload, upload.filename

    baseline = await read_mea(mea_baseline)
    post = await read_mea(mea_post)

    with _CACHE_LOCK:
        manifest = _CACHED_MANIFEST or ensure_sample_plate(DATA_DIR)
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        img_dest = UPLOAD_DIR / f"{clean_wid}{img_ext}"
        img_dest.write_bytes(img_bytes)

        base_dest: str | None = None
        post_dest: str | None = None
        if baseline is not None:
            b_path = UPLOAD_DIR / f"{clean_wid}_baseline.csv"
            b_path.write_bytes(baseline[0])
            base_dest = str(b_path)
        if post is not None:
            p_path = UPLOAD_DIR / f"{clean_wid}_post.csv"
            p_path.write_bytes(post[0])
            post_dest = str(p_path)

        new_well = WellMetadata(
            well_id=clean_wid,
            compound=compound_name,
            concentration_um=concentration_um,
            role="candidate",
            replicate=1,
            image_path=str(img_dest),
            mea_baseline_path=base_dest,
            mea_post_path=post_dest,
            notes="User-uploaded custom organoid assay",
        )
        updated_wells = [w for w in manifest.wells if w.well_id != clean_wid]
        updated_wells.append(new_well)
        updated_manifest = manifest.model_copy(update={"wells": updated_wells})
        orchestrator = OrganoidScreeningOrchestrator(overlay_dir=OVERLAY_DIR)
        result = orchestrator.run_plate(updated_manifest)
        _CACHED_MANIFEST = updated_manifest
        _CACHED_RESULT = result
        return result
