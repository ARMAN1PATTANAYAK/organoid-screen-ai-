"""FastAPI server for the Brain Organoid Drug Screening Agentic Platform."""

from __future__ import annotations

import shutil
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from .agents import OrganoidScreeningOrchestrator
from .models import PlateAnalysisResult, PlateManifest, WellMetadata
from .sample_data import ensure_sample_plate

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "sample_plate"
OVERLAY_DIR = BASE_DIR / "data" / "overlays"
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="NeuroOrganoid AI — Agentic CNS Drug Screening Platform",
    version="0.1.0",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_CACHED_RESULT: PlateAnalysisResult | None = None
_CACHED_MANIFEST: PlateManifest | None = None


def _run_benchmark_plate(force_recompute: bool = False) -> PlateAnalysisResult:
    global _CACHED_RESULT, _CACHED_MANIFEST
    if _CACHED_RESULT is not None and not force_recompute:
        return _CACHED_RESULT
    manifest = ensure_sample_plate(DATA_DIR)
    _CACHED_MANIFEST = manifest
    orchestrator = OrganoidScreeningOrchestrator(overlay_dir=OVERLAY_DIR)
    _CACHED_RESULT = orchestrator.run_plate(manifest)
    return _CACHED_RESULT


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
    manifest = _CACHED_MANIFEST or ensure_sample_plate(DATA_DIR)

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    clean_wid = "".join(c for c in well_id.upper() if c.isalnum())[:6] or "U1"
    img_ext = Path(image.filename or "upload.png").suffix or ".png"
    img_dest = UPLOAD_DIR / f"{clean_wid}{img_ext}"
    img_dest.write_bytes(await image.read())

    base_dest: str | None = None
    post_dest: str | None = None
    if mea_baseline is not None and mea_baseline.filename:
        b_path = UPLOAD_DIR / f"{clean_wid}_baseline.csv"
        b_path.write_bytes(await mea_baseline.read())
        base_dest = str(b_path)
    if mea_post is not None and mea_post.filename:
        p_path = UPLOAD_DIR / f"{clean_wid}_post.csv"
        p_path.write_bytes(await mea_post.read())
        post_dest = str(p_path)

    new_well = WellMetadata(
        well_id=clean_wid,
        compound=compound.strip() or "Custom-Compound",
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
    _CACHED_MANIFEST = updated_manifest

    orchestrator = OrganoidScreeningOrchestrator(overlay_dir=OVERLAY_DIR)
    _CACHED_RESULT = orchestrator.run_plate(updated_manifest)
    return _CACHED_RESULT
