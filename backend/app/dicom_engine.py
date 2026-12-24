"""DICOM ingestion, HIPAA PS3.15 de-identification, synthetic 3D CT phantom generation, and MPR rendering."""

from __future__ import annotations

import hashlib
import io
import os
import secrets
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pydicom
from PIL import Image
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.pixels.utils import get_expected_length
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

WINDOW_PRESETS: dict[str, tuple[float, float]] = {
    "lung": (1500.0, -600.0),
    "soft_tissue": (400.0, 40.0),
    "bone": (1800.0, 400.0),
    "mediastinum": (350.0, 50.0),
    "brain": (80.0, 40.0),
}

# DICOM PS3.15 Basic Profile / HIPAA Safe Harbor direct PHI tags
PHI_CLEAR_TAGS = (
    "PatientBirthDate",
    "PatientAge",
    "PatientAddress",
    "OtherPatientIDs",
    "OtherPatientNames",
    "IssuerOfPatientID",
    "PatientTelephoneNumbers",
    "PatientComments",
    "InstitutionName",
    "InstitutionAddress",
    "InstitutionalDepartmentName",
    "StationName",
    "DeviceSerialNumber",
    "ReferringPhysicianName",
    "PerformingPhysicianName",
    "PhysiciansOfRecord",
    "RequestingPhysician",
    "OperatorsName",
    "AccessionNumber",
    "StudyID",
    "StudyComments",
    "StudyDescription",  # free text, often contains names
    "SeriesDescription",
    "StudyTime",
    "SeriesDate",
    "SeriesTime",
    "AcquisitionDate",
    "AcquisitionTime",
    "ContentDate",
    "ContentTime",
)

MAX_UPLOAD_FILES = 1500
MAX_ZIP_RATIO = 50.0


@dataclass
class VolumeStudy:
    study_id: str
    volume_hu: np.ndarray  # float32, shape (Z, Y, X)
    spacing_mm: tuple[float, float, float]  # (dz, dy, dx)
    metadata: dict[str, Any]
    deid_audit: list[dict[str, str]]
    default_seeds: list[dict[str, Any]]
    mask: np.ndarray | None = None  # latest segmentation, bool, same shape as volume_hu
    latest_analysis: dict[str, Any] | None = None


MAX_UPLOAD_BYTES = 250 * 1024 * 1024  # 250 MB raw/decompressed upload safety cap


# Used when MEDQUANT_DEID_SALT is not set: safe, but pseudonyms change on every restart
_RANDOM_SALT = secrets.token_hex(16)


def _salted_sha256(value: str) -> bytes:
    salt = os.getenv("MEDQUANT_DEID_SALT") or _RANDOM_SALT
    return hashlib.sha256(f"{salt}:{value}".encode("utf-8")).digest()


def _pseudo_hash(value: str) -> str:
    return _salted_sha256(value).hex()[:10].upper()


def pseudo_uid(raw_uid: str) -> str:
    digest = _salted_sha256(f"uid:{raw_uid}")
    return f"2.25.{int.from_bytes(digest[:16], 'big')}"


def deidentify_dataset(ds: pydicom.Dataset) -> list[dict[str, str]]:
    """Apply DICOM PS3.15 Basic Confidentiality Profile in-place and return audit entries."""
    audit: list[dict[str, str]] = []

    raw_pid = str(getattr(ds, "PatientID", "UNKNOWN"))
    anon_pid = f"SUBJ-{_pseudo_hash(raw_pid)}"
    ds.PatientID = anon_pid
    audit.append({"tag": "(0010,0020)", "keyword": "PatientID", "action": f"pseudonymized -> {anon_pid}"})

    if hasattr(ds, "PatientName"):
        ds.PatientName = f"ANON^{anon_pid}"
        audit.append({"tag": "(0010,0010)", "keyword": "PatientName", "action": "replaced with anonymous token"})

    for kw in PHI_CLEAR_TAGS:
        if hasattr(ds, kw) and str(getattr(ds, kw, "")).strip():
            tag_str = str(ds.data_element(kw).tag)
            setattr(ds, kw, "")
            audit.append({"tag": tag_str, "keyword": kw, "action": "removed (HIPAA Safe Harbor)"})

    if hasattr(ds, "StudyDate") and str(ds.StudyDate).strip():
        year = str(ds.StudyDate)[:4]
        ds.StudyDate = f"{year}0101" if year.isdigit() else ""
        audit.append({"tag": "(0008,0020)", "keyword": "StudyDate", "action": f"generalized to year ({ds.StudyDate})"})

    for uid_kw in ("StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID", "FrameOfReferenceUID"):
        if hasattr(ds, uid_kw):
            setattr(ds, uid_kw, pseudo_uid(str(getattr(ds, uid_kw))))
            audit.append({"tag": str(ds.data_element(uid_kw).tag), "keyword": uid_kw, "action": "remapped deterministically"})

    # DICOM PS3.15 requires stripping vendor private tags (often contain embedded PHI)
    private_count = sum(1 for elem in ds if elem.tag.is_private)
    if private_count > 0:
        ds.remove_private_tags()
        audit.append({"tag": "(odd,xxxx)", "keyword": "PrivateTags", "action": f"removed {private_count} private tags"})

    if str(getattr(ds, "BurnedInAnnotation", "")).upper() == "YES":
        audit.append({"tag": "(0028,0301)", "keyword": "BurnedInAnnotation", "action": "WARNING: pixel data may contain burned-in PHI"})

    ds.PatientIdentityRemoved = "YES"
    ds.DeidentificationMethod = "DICOM PS3.15 Basic Profile / HIPAA Safe Harbor"
    return audit


def generate_ct_phantom_series(out_dir: Path, seed: int = 42) -> tuple[list[Path], list[dict[str, Any]]]:
    """Generate a realistic 64-slice 3D thoracic CT DICOM series with calibrated HU and 2 pulmonary nodules."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    nz, ny, nx = 64, 128, 128
    dz, dy, dx = 2.0, 1.2, 1.2  # mm

    z, y, x = np.ogrid[:nz, :ny, :nx]
    cy, cx = ny / 2.0, nx / 2.0

    # Background air (-1000 HU)
    vol = np.full((nz, ny, nx), -1000.0, dtype=np.float32)

    # Thoracic body contour (ellipse)
    body_r2 = ((y - cy) / 42.0) ** 2 + ((x - cx) / 54.0) ** 2
    body_mask_2d = (body_r2 <= 1.0)[0]
    subcut_fat_2d = ((body_r2 <= 1.0) & (body_r2 > 0.84))[0]
    vol[:, body_mask_2d] = 45.0
    vol[:, subcut_fat_2d] = -95.0

    # Left and right lung parenchyma (-760 HU)
    right_lung = (((y - (cy - 1.0)) / 27.0) ** 2 + ((x - (cx - 21.0)) / 19.0) ** 2 + ((z - 32.0) / 29.0) ** 2) <= 1.0
    left_lung = (((y - (cy - 1.0)) / 27.0) ** 2 + ((x - (cx + 21.0)) / 19.0) ** 2 + ((z - 32.0) / 29.0) ** 2) <= 1.0
    lungs = right_lung | left_lung
    vol[lungs] = -760.0

    # Mediastinum / heart (+55 HU)
    heart = (((y - (cy - 7.0)) / 16.0) ** 2 + ((x - (cx + 5.0)) / 14.0) ** 2 + ((z - 34.0) / 20.0) ** 2) <= 1.0
    vol[heart] = 55.0

    # Thoracic spine & vertebral body (+680 HU) + spinal canal (+35 HU)
    spine_2d = ((((y - (cy + 21.0)) / 8.5) ** 2 + ((x - cx) / 9.5) ** 2) <= 1.0)[0]
    canal_2d = ((((y - (cy + 24.0)) / 3.8) ** 2 + ((x - cx) / 4.2) ** 2) <= 1.0)[0]
    vol[:, spine_2d] = 680.0
    vol[:, canal_2d] = 35.0

    # Ribs (periodic along Z along outer lung boundary)
    rib_ring = (body_r2 > 0.72) & (body_r2 <= 0.83)
    rib_z = (np.sin(z * np.pi / 6.0) > 0.55)
    vol[rib_ring & rib_z] = 620.0

    # Lesion 1: Right lung heterogeneous spiculated pulmonary nodule (malignant-like morphology)
    n1_z, n1_y, n1_x = 32.0, 58.0, 42.0
    dz1 = (z - n1_z) * dz
    dy1 = (y - n1_y) * dy
    dx1 = (x - n1_x) * dx
    r1 = np.sqrt(dz1**2 + dy1**2 + dx1**2)
    theta1 = np.arctan2(dy1, dx1)
    phi1 = np.arctan2(dz1, np.sqrt(dy1**2 + dx1**2) + 1e-6)
    spiculated_radius = 10.5 * (1.0 + 0.16 * np.cos(5.0 * theta1) * np.cos(3.0 * phi1) + 0.08 * np.sin(3.0 * theta1))
    nodule1 = r1 <= spiculated_radius
    # Heterogeneous attenuation: solid rim (+45 HU), subtle central necrosis (-15 HU), focal hyperdensity (+95 HU)
    het_pattern = 42.0 + 35.0 * np.sin(dx1 * 0.45) * np.cos(dy1 * 0.45) - 30.0 * np.exp(-((r1 / 4.2) ** 2))
    vol[nodule1] = het_pattern[nodule1]

    # Lesion 2: Left lung small smooth calcified granuloma (benign-like morphology)
    n2_z, n2_y, n2_x = 28.0, 62.0, 91.0
    r2 = np.sqrt(((z - n2_z) * dz) ** 2 + ((y - n2_y) * dy) ** 2 + ((x - n2_x) * dx) ** 2)
    nodule2 = r2 <= 5.8
    vol[nodule2] = 215.0 - 15.0 * (r2[nodule2] / 5.8)

    # Realistic CT quantum noise (higher in soft tissue/lungs, low in air)
    noise = rng.normal(0.0, 14.0, size=vol.shape).astype(np.float32)
    vol = np.where(vol > -980.0, vol + noise, -1000.0)
    vol = np.clip(vol, -1024.0, 3071.0)

    # Convert HU -> stored int16 with RescaleIntercept = -1024, RescaleSlope = 1
    intercept = -1024.0
    slope = 1.0
    stored = np.round((vol - intercept) / slope).astype(np.int16)

    study_uid = generate_uid()
    series_uid = generate_uid()
    paths: list[Path] = []

    for i in range(nz):
        file_meta = FileMetaDataset()
        file_meta.MediaStorageSOPClassUID = CTImageStorage
        file_meta.MediaStorageSOPInstanceUID = generate_uid()
        file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        file_meta.ImplementationClassUID = generate_uid()

        ds = FileDataset(str(out_dir / f"slice_{i:03d}.dcm"), {}, file_meta=file_meta, preamble=b"\0" * 128)
        ds.SOPClassUID = CTImageStorage
        ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
        ds.StudyInstanceUID = study_uid
        ds.SeriesInstanceUID = series_uid
        ds.Modality = "CT"
        ds.SeriesDescription = "THORAX 2.0mm B40f LUNG PHANTOM"
        ds.StudyDescription = "CT CHEST QUANTITATIVE NODULE STUDY"
        # Mock PHI intentionally populated so HIPAA de-identification is demonstrated end-to-end
        ds.PatientName = "DOE^JANE"
        ds.PatientID = "MRN-8842190"
        ds.PatientBirthDate = "19640512"
        ds.PatientSex = "F"
        ds.InstitutionName = "Academic Medical Center Radiology"
        ds.ReferringPhysicianName = "SMITH^ROBERT^MD"
        ds.AccessionNumber = "ACC-2026-00941"
        ds.StudyDate = "20261114"

        ds.InstanceNumber = i + 1
        ds.SliceThickness = str(dz)
        ds.PixelSpacing = [str(dy), str(dx)]
        ds.ImagePositionPatient = ["0.0", "0.0", f"{i * dz:.2f}"]
        ds.ImageOrientationPatient = ["1", "0", "0", "0", "1", "0"]
        ds.Rows = ny
        ds.Columns = nx
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 1
        ds.RescaleIntercept = str(intercept)
        ds.RescaleSlope = str(slope)
        ds.WindowCenter = "-600"
        ds.WindowWidth = "1500"
        ds.PixelData = stored[i].tobytes()

        p = out_dir / f"slice_{i:03d}.dcm"
        ds.save_as(p, enforce_file_format=True)
        paths.append(p)

    default_seeds = [
        {
            "label": "Right Lung Spiculated Nodule (Suspicious)",
            "z": int(n1_z),
            "y": int(n1_y),
            "x": int(n1_x),
            "lower_hu": -250.0,
            "upper_hu": 250.0,
        },
        {
            "label": "Left Lung Calcified Granuloma (Benign-like)",
            "z": int(n2_z),
            "y": int(n2_y),
            "x": int(n2_x),
            "lower_hu": 100.0,
            "upper_hu": 400.0,
        },
    ]
    return paths, default_seeds


def _safe_float(val: Any, default: float) -> float:
    try:
        s = str(val).strip()
        return float(s) if s else default
    except (TypeError, ValueError):
        return default


def _image_axes(ds: pydicom.Dataset) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Row direction, column direction and unit slice normal (row x column) from ImageOrientationPatient."""
    iop = getattr(ds, "ImageOrientationPatient", None)
    if iop is None or len(iop) < 6:
        return None
    row_dir, col_dir = np.array([_safe_float(v, float("nan")) for v in iop[:6]]).reshape(2, 3)
    normal = np.cross(row_dir, col_dir)
    norm = float(np.linalg.norm(normal))
    if not norm > 1e-6:  # also true for NaN
        return None
    return row_dir, col_dir, normal / norm


def _slice_normal_vector(ds: pydicom.Dataset) -> np.ndarray:
    axes = _image_axes(ds)
    return axes[2] if axes else np.array([0.0, 0.0, 1.0])


def _orientation_labels(ds: pydicom.Dataset) -> dict[str, dict[str, str]] | None:
    """Patient side at each viewport edge. DICOM axes: +x = Left, +y = Posterior, +z = Superior."""
    axes = _image_axes(ds)
    if axes is None:
        return None

    def ends(direction: np.ndarray) -> tuple[str, str]:
        i = int(np.argmax(np.abs(direction)))
        start, end = ("RL", "AP", "IS")[i]
        return (start, end) if direction[i] > 0 else (end, start)

    (row_start, row_end), (col_start, col_end), (first_slice, last_slice) = map(ends, axes)
    # Coronal and sagittal views are drawn with the last slice at the top
    return {
        "axial": {"left": row_start, "right": row_end, "top": col_start, "bottom": col_end},
        "coronal": {"left": row_start, "right": row_end, "top": last_slice, "bottom": first_slice},
        "sagittal": {"left": col_start, "right": col_end, "top": last_slice, "bottom": first_slice},
    }


def _slice_position_along_normal(ds: pydicom.Dataset, normal: np.ndarray) -> float | None:
    ipp = getattr(ds, "ImagePositionPatient", None)
    if ipp is not None and len(ipp) >= 3:
        vals = [_safe_float(v, float("nan")) for v in ipp[:3]]
        if not any(np.isnan(vals)):
            return float(np.dot(np.array(vals, dtype=np.float64), normal))
    return None


def sort_dicom_datasets(datasets: list[pydicom.Dataset]) -> list[pydicom.Dataset]:
    """Sort CT DICOM slices along the true ImageOrientationPatient slice normal -> SliceLocation -> InstanceNumber."""
    if not datasets:
        return []
    normal = _slice_normal_vector(datasets[0])

    def _slice_sort_key(ds: pydicom.Dataset) -> float:
        proj = _slice_position_along_normal(ds, normal)
        if proj is not None:
            return proj
        if hasattr(ds, "SliceLocation"):
            loc = _safe_float(ds.SliceLocation, float("nan"))
            if not np.isnan(loc):
                return loc
        return _safe_float(getattr(ds, "InstanceNumber", 0), 0.0)

    return sorted(datasets, key=_slice_sort_key)


def _read_dcm_blobs(blobs: list[tuple[str, bytes]], max_total_bytes: int = MAX_UPLOAD_BYTES) -> list[pydicom.Dataset]:
    datasets: list[pydicom.Dataset] = []
    total_bytes = 0
    file_count = 0
    for name, raw in blobs:
        safe_name = Path(name).name
        if safe_name.lower().endswith(".zip"):
            try:
                zf = zipfile.ZipFile(io.BytesIO(raw))
            except zipfile.BadZipFile as exc:
                raise ValueError(f"Invalid ZIP archive: {safe_name}") from exc
            with zf:
                for info in zf.infolist():
                    if info.is_dir() or "__MACOSX" in info.filename:
                        continue
                    file_count += 1
                    if file_count > MAX_UPLOAD_FILES:
                        raise ValueError(f"Archive exceeds maximum file limit ({MAX_UPLOAD_FILES}).")
                    if info.file_size > 1024 * 1024 and info.compress_size > 0:
                        if (info.file_size / info.compress_size) > MAX_ZIP_RATIO:
                            raise ValueError(f"Suspicious ZIP compression ratio in {Path(info.filename).name}.")
                    total_bytes += info.file_size
                    if total_bytes > max_total_bytes:
                        raise ValueError(f"Decompressed DICOM archive exceeds {max_total_bytes // (1024 * 1024)} MB limit.")
                    try:
                        data = zf.read(info)  # by entry, not by name: names can repeat
                    except Exception as exc:
                        raise ValueError(
                            f"Cannot read {Path(info.filename).name} from the ZIP (password-protected or damaged)."
                        ) from exc
                    try:
                        datasets.append(pydicom.dcmread(io.BytesIO(data), force=True))
                    except Exception:
                        continue
        else:
            file_count += 1
            if file_count > MAX_UPLOAD_FILES:
                raise ValueError(f"Upload exceeds maximum file limit ({MAX_UPLOAD_FILES}).")
            total_bytes += len(raw)
            if total_bytes > max_total_bytes:
                raise ValueError(f"Uploaded DICOM data exceeds {max_total_bytes // (1024 * 1024)} MB limit.")
            try:
                datasets.append(pydicom.dcmread(io.BytesIO(raw), force=True))
            except Exception:
                continue
    return [ds for ds in datasets if hasattr(ds, "PixelData")]


def select_primary_slices(datasets: list[pydicom.Dataset]) -> tuple[list[pydicom.Dataset], list[str]]:
    """Return the largest series, sorted and without duplicate or co-located slices, plus warnings.

    Index i of the result is slice i of the loaded volume.
    """
    geometry_warnings: list[str] = []

    # If upload contains multiple series (e.g., scout/localizer + primary CT), select the largest series
    by_series: dict[str, list[pydicom.Dataset]] = {}
    for ds in datasets:
        suid = str(getattr(ds, "SeriesInstanceUID", "default"))
        by_series.setdefault(suid, []).append(ds)
    if len(by_series) > 1:
        primary_uid, datasets = max(by_series.items(), key=lambda kv: len(kv[1]))
        geometry_warnings.append(
            f"Multiple DICOM series detected ({len(by_series)}); selected largest series ({len(datasets)} slices)."
        )

    # Deduplicate identical SOPInstanceUIDs before sorting
    seen_sops: set[str] = set()
    unique_datasets: list[pydicom.Dataset] = []
    for ds in datasets:
        sop = str(getattr(ds, "SOPInstanceUID", "")).strip()
        if sop and sop in seen_sops:
            continue
        if sop:
            seen_sops.add(sop)
        unique_datasets.append(ds)
    if len(unique_datasets) < len(datasets):
        geometry_warnings.append(f"Removed {len(datasets) - len(unique_datasets)} duplicate SOPInstanceUID slices.")
    datasets = sort_dicom_datasets(unique_datasets)

    # Compute slice normal & deduplicate co-located slices along normal
    normal = _slice_normal_vector(datasets[0])
    positions = [_slice_position_along_normal(ds, normal) for ds in datasets]
    if all(p is not None for p in positions) and len(datasets) >= 2:
        deduped: list[pydicom.Dataset] = [datasets[0]]
        last_pos = float(positions[0])  # type: ignore[arg-type]
        for ds, pos in zip(datasets[1:], positions[1:]):
            p_val = float(pos)  # type: ignore[arg-type]
            if abs(p_val - last_pos) >= 1e-3:
                deduped.append(ds)
                last_pos = p_val
        if len(deduped) < len(datasets):
            geometry_warnings.append(f"Removed {len(datasets) - len(deduped)} co-located slices.")
        datasets = deduped
    return datasets, geometry_warnings


def _decode_pixels(ds: pydicom.Dataset) -> np.ndarray:
    try:
        return ds.pixel_array.astype(np.float32)
    except Exception as exc:
        raise ValueError(
            "Cannot decode the pixel data. Convert compressed DICOM (for example JPEG Lossless) to uncompressed first."
        ) from exc


def load_dicom_blobs(
    blobs: list[tuple[str, bytes]],
    study_id: str,
    default_seeds: list[dict[str, Any]] | None = None,
) -> VolumeStudy:
    """Ingest raw DICOM files (or ZIP), select primary series, deduplicate, de-identify, sort along normal, and calibrate to HU."""
    datasets = _read_dcm_blobs(blobs)
    if not datasets:
        raise ValueError("No valid DICOM slices with PixelData found.")
    datasets, geometry_warnings = select_primary_slices(datasets)

    # A small compressed or 1-bit file can decode to gigabytes, so check the declared size before decoding.
    # Count 2 bytes per pixel, as in a normal CT, whatever bit depth the file declares
    try:
        decoded_bytes = sum(2 * get_expected_length(ds, unit="pixels") for ds in datasets)
    except (AttributeError, TypeError) as exc:
        raise ValueError("DICOM slice without image dimensions.") from exc
    if decoded_bytes > MAX_UPLOAD_BYTES:
        raise ValueError(f"Decoded pixel data exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.")

    normal = _slice_normal_vector(datasets[0])
    positions = [_slice_position_along_normal(ds, normal) for ds in datasets]
    pos_arr = np.array([] if None in positions else positions, dtype=np.float64)

    # Audit log from representative first slice; de-identify all slices
    deid_audit = deidentify_dataset(datasets[0])
    for ds in datasets[1:]:
        deidentify_dataset(ds)

    first = datasets[0]
    slices: list[np.ndarray] = []
    expected_shape: tuple[int, int] | None = None
    for ds in datasets:
        arr = _decode_pixels(ds)
        if arr.ndim != 2:
            raise ValueError(f"Only 2D single-frame grayscale DICOM slices are supported (got {arr.ndim}D).")
        if not np.all(np.isfinite(arr)):
            raise ValueError("DICOM pixel data contains NaN or Inf values.")
        if expected_shape is None:
            expected_shape = arr.shape
        elif arr.shape != expected_shape:
            raise ValueError(f"Mismatched slice dimensions in series: expected {expected_shape}, got {arr.shape}.")
        # MONOCHROME1 only inverts the display; the rescale to HU uses the stored values as they are
        slope = _safe_float(getattr(ds, "RescaleSlope", 1.0), 1.0)
        intercept = _safe_float(getattr(ds, "RescaleIntercept", 0.0), 0.0)
        slices.append(arr * slope + intercept)

    volume_hu = np.stack(slices, axis=0)

    ps = getattr(first, "PixelSpacing", None) or []
    if len(ps) < 2:
        geometry_warnings.append("PixelSpacing is missing; assuming 1 mm pixels, so sizes in mm are not reliable.")
        ps = [1.0, 1.0]
    dy = max(_safe_float(ps[0], 1.0), 1e-3)
    dx = max(_safe_float(ps[1], 1.0), 1e-3)

    uniform_spacing = True
    spacing_std_mm = 0.0
    if len(pos_arr) >= 2:
        diffs = np.abs(np.diff(pos_arr))
        med_dz = float(np.median(diffs))
        dz = med_dz if med_dz > 1e-4 else max(_safe_float(getattr(first, "SliceThickness", 1.0), 1.0), 1e-3)
        spacing_std_mm = float(np.std(diffs))
        if np.any(np.abs(diffs - dz) > max(0.15 * dz, 0.05)):
            uniform_spacing = False
            geometry_warnings.append(
                f"Non-uniform slice spacing detected (median {dz:.2f} mm, min {diffs.min():.2f} mm, max {diffs.max():.2f} mm)."
            )
    else:
        if not getattr(first, "SliceThickness", None):
            geometry_warnings.append("Slice spacing is unknown; assuming 1 mm, so volumes are not reliable.")
        dz = max(_safe_float(getattr(first, "SliceThickness", 1.0), 1.0), 1e-3)

    orientation = _orientation_labels(first)
    if orientation is None:
        geometry_warnings.append("ImageOrientationPatient is missing; patient left and right are unknown.")
    elif orientation["coronal"]["top"] not in "SI":
        geometry_warnings.append("Series was not acquired axially; the axial view shows the acquisition plane.")

    gantry_tilt = _safe_float(getattr(first, "GantryDetectorTilt", 0.0), 0.0)
    if abs(gantry_tilt) > 0.5:
        geometry_warnings.append(f"Gantry tilt of {gantry_tilt:.1f} deg detected; oblique shear correction not applied.")

    ipp0 = getattr(first, "ImagePositionPatient", None)
    origin_mm = (
        [round(_safe_float(v, 0.0), 3) for v in ipp0[:3]]
        if ipp0 is not None and len(ipp0) >= 3
        else [0.0, 0.0, 0.0]
    )

    metadata = {
        "study_id": study_id,
        "patient_id": str(getattr(first, "PatientID", "ANON")),
        "patient_sex": str(getattr(first, "PatientSex", "O")),
        "modality": str(getattr(first, "Modality", "CT")),
        "study_date": str(getattr(first, "StudyDate", "")),
        "study_instance_uid": str(getattr(first, "StudyInstanceUID", "")),
        "series_instance_uid": str(getattr(first, "SeriesInstanceUID", "")),
        "deidentification_method": str(getattr(first, "DeidentificationMethod", "PS3.15")),
        "shape": [int(v) for v in volume_hu.shape],  # [Z, Y, X]
        "spacing_mm": [round(dz, 4), round(dy, 4), round(dx, 4)],
        "hu_range": [round(float(volume_hu.min()), 1), round(float(volume_hu.max()), 1)],
        "slice_count": int(volume_hu.shape[0]),
        "geometry": {
            "origin_mm": origin_mm,
            "slice_normal": [round(float(v), 4) for v in normal],
            "orientation": orientation,
            "uniform_spacing": uniform_spacing,
            "slice_spacing_std_mm": round(spacing_std_mm, 4),
            "gantry_tilt_deg": round(gantry_tilt, 2),
            "warnings": geometry_warnings,
        },
    }

    return VolumeStudy(
        study_id=study_id,
        volume_hu=volume_hu,
        spacing_mm=(dz, dy, dx),
        metadata=metadata,
        deid_audit=deid_audit,
        default_seeds=default_seeds or [],
    )


def extract_mpr_slice(
    volume_hu: np.ndarray,
    plane: str,
    index: int,
    mip_slab: int = 1,
) -> tuple[np.ndarray, int]:
    """Return 2D HU slice (or sliding-slab Maximum Intensity Projection when mip_slab > 1) and clamped index."""
    nz, ny, nx = volume_hu.shape
    slab = max(1, int(mip_slab))
    half = slab // 2
    if plane == "axial":
        idx = int(np.clip(index, 0, nz - 1))
        if slab == 1:
            return volume_hu[idx, :, :], idx
        lo, hi = max(0, idx - half), min(nz, idx + half + 1)
        return np.max(volume_hu[lo:hi, :, :], axis=0), idx
    if plane == "coronal":
        idx = int(np.clip(index, 0, ny - 1))
        if slab == 1:
            return np.flipud(volume_hu[:, idx, :]), idx
        lo, hi = max(0, idx - half), min(ny, idx + half + 1)
        return np.flipud(np.max(volume_hu[:, lo:hi, :], axis=1)), idx
    if plane == "sagittal":
        idx = int(np.clip(index, 0, nx - 1))
        if slab == 1:
            return np.flipud(volume_hu[:, :, idx]), idx
        lo, hi = max(0, idx - half), min(nx, idx + half + 1)
        return np.flipud(np.max(volume_hu[:, :, lo:hi], axis=2)), idx
    raise ValueError(f"Unsupported plane: {plane}")


def render_mpr_png(
    volume_hu: np.ndarray,
    plane: str,
    index: int,
    window_width: float = 1500.0,
    window_level: float = -600.0,
    mask_3d: np.ndarray | None = None,
    overlay_alpha: float = 0.35,
    mip_slab: int = 1,
) -> bytes:
    """Apply CT Window/Level (with optional MIP slab) and 3D segmentation mask contour/fill overlay, returning PNG bytes."""
    sl, idx = extract_mpr_slice(volume_hu, plane, index, mip_slab=mip_slab)
    w = max(float(window_width), 1.0)
    low = float(window_level) - w / 2.0
    norm = np.clip((sl - low) / w, 0.0, 1.0)
    gray = (norm * 255.0).astype(np.uint8)
    rgb = np.stack([gray, gray, gray], axis=-1)

    if mask_3d is not None and mask_3d.shape == volume_hu.shape:
        if plane == "axial":
            m2d = mask_3d[idx, :, :]
        elif plane == "coronal":
            m2d = np.flipud(mask_3d[:, idx, :])
        else:
            m2d = np.flipud(mask_3d[:, :, idx])

        if np.any(m2d):
            alpha = float(np.clip(overlay_alpha, 0.0, 0.9))
            # Translucent cyan/emerald fill
            fill_color = np.array([16.0, 210.0, 185.0], dtype=np.float32)
            rgb_f = rgb.astype(np.float32)
            rgb_f[m2d] = (1.0 - alpha) * rgb_f[m2d] + alpha * fill_color

            # Crisp 1-pixel boundary contour in bright cyan
            padded = np.pad(m2d, 1, mode="constant", constant_values=False)
            eroded = (
                padded[1:-1, 1:-1]
                & padded[:-2, 1:-1]
                & padded[2:, 1:-1]
                & padded[1:-1, :-2]
                & padded[1:-1, 2:]
            )
            edge = m2d & ~eroded
            rgb_f[edge] = np.array([56.0, 255.0, 232.0], dtype=np.float32)
            rgb = np.clip(rgb_f, 0, 255).astype(np.uint8)

    img = Image.fromarray(rgb)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
