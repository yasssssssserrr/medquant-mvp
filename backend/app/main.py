"""FastAPI backend for MedQuant — Quantitative DICOM, 3D Segmentation, IBSI Radiomics & FHIR R4."""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

from .dicom_engine import (
    MAX_UPLOAD_BYTES,
    MAX_UPLOAD_FILES,
    WINDOW_PRESETS,
    VolumeStudy,
    extract_mpr_slice,
    generate_ct_phantom_series,
    load_dicom_blobs,
    render_mpr_png,
)
from .fhir_export import build_fhir_r4_bundle
from .radiomics_engine import extract_radiomics, segment_lesion_3d
from .storage import MedQuantStore

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
store = MedQuantStore(DATA_DIR / "medquant.db")

logger = logging.getLogger("medquant")

app = FastAPI(
    title="MedQuant API",
    description="Quantitative Medical Imaging (DICOM MPR, 3D Segmentation, IBSI Radiomics, HL7 FHIR R4)",
    version="1.0.0",
)


@app.middleware("http")
async def _security_headers(request: Request, call_next):  # type: ignore[no-untyped-def]
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
    return response


@app.exception_handler(Exception)
async def _unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled server error: %s", exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error. Check server logs for details.", "error_type": type(exc).__name__},
    )

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory volume cache for low-latency MPR slicing & 3D segmentation
# shortcut: in-memory volume cache holds up to MAX_CACHED_STUDIES per process; upgrade to disk-backed zarr/memmap for multi-worker production.
MAX_CACHED_STUDIES = 8
STUDIES: dict[str, VolumeStudy] = {}
MASKS: dict[str, np.ndarray] = {}
LATEST_ANALYSIS: dict[str, dict[str, Any]] = {}


def _cache_study(study: VolumeStudy) -> None:
    STUDIES.pop(study.study_id, None)
    STUDIES[study.study_id] = study
    while len(STUDIES) > MAX_CACHED_STUDIES:
        oldest_id = next(iter(STUDIES))
        STUDIES.pop(oldest_id, None)
        MASKS.pop(oldest_id, None)
        LATEST_ANALYSIS.pop(oldest_id, None)


class SegmentRequest(BaseModel):
    z: int = Field(..., ge=0)
    y: int = Field(..., ge=0)
    x: int = Field(..., ge=0)
    lower_hu: float | None = None
    upper_hu: float | None = None
    max_radius_mm: float = Field(default=35.0, ge=5.0, le=100.0)

    @model_validator(mode="after")
    def _validate_hu_bounds(self) -> "SegmentRequest":
        if self.lower_hu is not None and self.upper_hu is not None and self.lower_hu > self.upper_hu:
            raise ValueError("lower_hu must be less than or equal to upper_hu.")
        return self


def _get_study_or_404(study_id: str) -> VolumeStudy:
    study = STUDIES.get(study_id)
    if study is None:
        raise HTTPException(status_code=404, detail=f"Study '{study_id}' not loaded.")
    return study


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "loaded_studies": len(STUDIES),
        "window_presets": WINDOW_PRESETS,
    }


@app.get("/api/studies")
def list_studies() -> dict[str, Any]:
    return {
        "studies": [
            {
                "study_id": s.study_id,
                "metadata": s.metadata,
                "default_seeds": s.default_seeds,
                "has_mask": s.study_id in MASKS,
            }
            for s in STUDIES.values()
        ]
    }


@app.post("/api/studies/phantom")
def create_phantom_study(seed: int = Query(default=42, ge=0, le=99999)) -> dict[str, Any]:
    """Generate a real 64-slice 3D thoracic CT DICOM series, apply HIPAA PS3.15 de-identification, and load it."""
    study_id = f"ct-phantom-{seed}"
    existing = STUDIES.get(study_id)
    if existing is None:
        dcm_dir = DATA_DIR / "dicom" / study_id
        paths, default_seeds = generate_ct_phantom_series(dcm_dir, seed=seed)
        blobs = [(p.name, p.read_bytes()) for p in paths]
        existing = load_dicom_blobs(blobs, study_id=study_id, default_seeds=default_seeds)
        store.save_study(study_id, existing.metadata, existing.deid_audit, existing.default_seeds)
    _cache_study(existing)

    return {
        "study_id": existing.study_id,
        "metadata": existing.metadata,
        "deid_audit": existing.deid_audit,
        "default_seeds": existing.default_seeds,
    }


@app.post("/api/studies/upload")
async def upload_dicom_study(files: list[UploadFile] = File(...)) -> dict[str, Any]:
    """Upload one or more DICOM (.dcm) files or a .zip archive of a DICOM series."""
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")
    if len(files) > MAX_UPLOAD_FILES:
        raise HTTPException(status_code=413, detail=f"Too many files (max {MAX_UPLOAD_FILES}).")

    blobs: list[tuple[str, bytes]] = []
    total_size = 0
    chunk_size = 1024 * 1024  # 1 MB streaming chunks to prevent OOM before cap check
    for f in files:
        buf = bytearray()
        while True:
            chunk = await f.read(chunk_size)
            if not chunk:
                break
            total_size += len(chunk)
            if total_size > MAX_UPLOAD_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=f"Upload exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
                )
            buf.extend(chunk)
        if buf:
            safe_name = Path(f.filename or "slice.dcm").name
            blobs.append((safe_name, bytes(buf)))

    study_id = f"dicom-{uuid.uuid4().hex[:8]}"
    try:
        study = load_dicom_blobs(blobs, study_id=study_id)
    except ValueError as exc:
        msg = str(exc)
        status = 413 if ("exceeds" in msg or "compression ratio" in msg) else 400
        raise HTTPException(status_code=status, detail=msg) from exc

    _cache_study(study)
    store.save_study(study_id, study.metadata, study.deid_audit, study.default_seeds)

    return {
        "study_id": study.study_id,
        "metadata": study.metadata,
        "deid_audit": study.deid_audit,
        "default_seeds": study.default_seeds,
    }


@app.get("/api/studies/{study_id}")
def get_study(study_id: str) -> dict[str, Any]:
    study = _get_study_or_404(study_id)
    return {
        "study_id": study.study_id,
        "metadata": study.metadata,
        "deid_audit": study.deid_audit,
        "default_seeds": study.default_seeds,
        "has_mask": study_id in MASKS,
        "latest_analysis": LATEST_ANALYSIS.get(study_id),
    }


@app.get("/api/studies/{study_id}/slice")
def get_mpr_slice(
    study_id: str,
    plane: str = Query(default="axial", pattern="^(axial|coronal|sagittal)$"),
    index: int = Query(default=0, ge=0),
    window_width: float = Query(default=1500.0, gt=0.0),
    window_level: float = Query(default=-600.0),
    show_mask: bool = Query(default=True),
    overlay_alpha: float = Query(default=0.38, ge=0.0, le=0.9),
    mip_slab: int = Query(default=1, ge=1, le=25),
) -> Response:
    study = _get_study_or_404(study_id)
    mask = MASKS.get(study_id) if show_mask else None
    png = render_mpr_png(
        study.volume_hu,
        plane=plane,
        index=index,
        window_width=window_width,
        window_level=window_level,
        mask_3d=mask,
        overlay_alpha=overlay_alpha,
        mip_slab=mip_slab,
    )
    return Response(content=png, media_type="image/png", headers={"Cache-Control": "no-store"})


@app.get("/api/studies/{study_id}/hu")
def probe_hu(
    study_id: str,
    plane: str = Query(default="axial", pattern="^(axial|coronal|sagittal)$"),
    index: int = Query(default=0, ge=0),
    row: int = Query(..., ge=0),
    col: int = Query(..., ge=0),
) -> dict[str, Any]:
    """Return exact calibrated Hounsfield Unit and 3D (z, y, x) voxel coordinate for an MPR image pixel."""
    study = _get_study_or_404(study_id)
    nz, ny, nx = study.volume_hu.shape
    sl, idx = extract_mpr_slice(study.volume_hu, plane, index)
    r = int(np.clip(row, 0, sl.shape[0] - 1))
    c = int(np.clip(col, 0, sl.shape[1] - 1))

    if plane == "axial":
        z, y, x = idx, r, c
    elif plane == "coronal":
        z, y, x = (nz - 1 - r), idx, c
    else:
        z, y, x = (nz - 1 - r), c, idx

    hu = float(study.volume_hu[z, y, x])
    in_mask = bool(MASKS[study_id][z, y, x]) if study_id in MASKS else False
    return {
        "z": z,
        "y": y,
        "x": x,
        "hu": round(hu, 1),
        "in_mask": in_mask,
    }


@app.post("/api/studies/{study_id}/segment")
def run_segmentation_and_radiomics(study_id: str, req: SegmentRequest) -> dict[str, Any]:
    """Run 3D seeded region growing, extract IBSI radiomics, build HL7 FHIR R4 Bundle, and persist."""
    study = _get_study_or_404(study_id)
    nz, ny, nx = study.volume_hu.shape
    if not (0 <= req.z < nz and 0 <= req.y < ny and 0 <= req.x < nx):
        raise HTTPException(
            status_code=422,
            detail=f"Seed ({req.z}, {req.y}, {req.x}) is out of volume bounds ({nz}, {ny}, {nx}).",
        )
    mask, seg_info = segment_lesion_3d(
        study.volume_hu,
        study.spacing_mm,
        seed_zyx=(req.z, req.y, req.x),
        lower_hu=req.lower_hu,
        upper_hu=req.upper_hu,
        max_radius_mm=req.max_radius_mm,
    )
    if seg_info["voxel_count"] < 2:
        raise HTTPException(
            status_code=422,
            detail="Segmented ROI is too small (< 2 voxels). Try clicking directly on a lesion or widening HU bounds.",
        )

    radiomics = extract_radiomics(study.volume_hu, mask, study.spacing_mm)
    fhir_bundle = build_fhir_r4_bundle(study.metadata, seg_info, radiomics)

    analysis_id = f"an-{uuid.uuid4().hex[:8]}"
    MASKS[study_id] = mask
    result = {
        "analysis_id": analysis_id,
        "study_id": study_id,
        "segmentation": seg_info,
        "radiomics": radiomics,
        "fhir_bundle": fhir_bundle,
    }
    LATEST_ANALYSIS[study_id] = result
    store.save_analysis(analysis_id, study_id, seg_info, radiomics, fhir_bundle)
    return result


@app.get("/api/studies/{study_id}/fhir")
def get_fhir_bundle(study_id: str) -> JSONResponse:
    _get_study_or_404(study_id)
    analysis = LATEST_ANALYSIS.get(study_id)
    if analysis is None:
        raise HTTPException(status_code=404, detail="No segmentation analysis yet. Run segmentation first.")
    return JSONResponse(
        content=analysis["fhir_bundle"],
        media_type="application/fhir+json",
    )


@app.get("/api/studies/{study_id}/analyses")
def list_study_analyses(study_id: str) -> dict[str, Any]:
    """Return persisted quantitative radiomics analyses for a study from SQLite."""
    return {"study_id": study_id, "analyses": store.list_analyses(study_id)}


@app.delete("/api/studies/{study_id}/mask")
def clear_mask(study_id: str) -> dict[str, str]:
    _get_study_or_404(study_id)
    MASKS.pop(study_id, None)
    LATEST_ANALYSIS.pop(study_id, None)
    return {"status": "cleared"}


# Serve built React SPA when bundled in container (/app/static)
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
if STATIC_DIR.is_dir():
    assets_dir = STATIC_DIR / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str) -> FileResponse:
        candidate = (STATIC_DIR / full_path).resolve()
        if full_path and candidate.is_relative_to(STATIC_DIR.resolve()) and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(STATIC_DIR / "index.html")
