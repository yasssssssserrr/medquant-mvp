"""Dataset loaders for LIDC-IDRI (DICOM+XML), LUNA16 (MetaImage+CSV), NSCLC-Radiomics (DICOM+SEG), and Synthea (FHIR R4)."""

from __future__ import annotations

import csv
import io
import json
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pydicom
import SimpleITK as sitk
from PIL import Image, ImageDraw

from app.dicom_engine import VolumeStudy, load_dicom_blobs, select_primary_slices

TCIA_NBIA_BASE = "https://services.cancerimagingarchive.net/nbia-api/services/v1"


@dataclass
class LidcCase:
    case_id: str
    study: VolumeStudy
    raw_datasets: list[pydicom.Dataset]
    nodule_masks: list[dict[str, Any]]  # each: {nodule_id, mask, centroid_zyx, voxel_count}


@dataclass
class Luna16Case:
    series_uid: str
    volume_hu: np.ndarray  # (Z, Y, X) float32
    spacing_mm: tuple[float, float, float]  # (dz, dy, dx)
    is_dicom: bool  # always False for LUNA16 MetaImage
    annotations: list[dict[str, Any]]  # each: {world_xyz, voxel_zyx, diameter_mm, ref_volume_mm3}


@dataclass
class NsclcCase:
    case_id: str
    study: VolumeStudy
    raw_datasets: list[pydicom.Dataset]
    tumor_mask: np.ndarray  # (Z, Y, X) bool
    mask_source: str


@dataclass
class SyntheaCase:
    file_name: str
    patient_id: str
    patient_resource: dict[str, Any]
    condition_count: int
    raw_bundle: dict[str, Any]


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def parse_lidc_xml_masks(
    xml_paths: list[Path],
    sorted_datasets: list[pydicom.Dataset],
    volume_shape: tuple[int, int, int],
    min_inclusion_points: int = 3,
) -> list[dict[str, Any]]:
    """Parse LIDC-IDRI radiologist XML annotations and rasterize ROI polygons into 3D boolean masks."""
    nz, ny, nx = volume_shape

    # Map original SOPInstanceUID and ImagePositionPatient[2] -> sorted slice index z
    uid_to_z: dict[str, int] = {}
    z_coords: list[float] = []
    for idx, ds in enumerate(sorted_datasets):
        uid = str(getattr(ds, "SOPInstanceUID", "")).strip()
        if uid:
            uid_to_z[uid] = idx
        ipp = getattr(ds, "ImagePositionPatient", None)
        if ipp is not None and len(ipp) >= 3:
            try:
                z_coords.append(float(ipp[2]))
            except (TypeError, ValueError):
                z_coords.append(float(idx))
        else:
            z_coords.append(float(idx))
    z_arr = np.asarray(z_coords, dtype=np.float64)

    nodules: list[dict[str, Any]] = []
    for xml_path in xml_paths:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        for elem in root.iter():
            if _local_tag(elem.tag) != "unblindedReadNodule":
                continue

            nodule_id = ""
            inc_mask = np.zeros((nz, ny, nx), dtype=bool)
            exc_mask = np.zeros((nz, ny, nx), dtype=bool)
            for child in elem:
                ctag = _local_tag(child.tag)
                if ctag == "noduleID" and child.text:
                    nodule_id = child.text.strip()
                elif ctag == "roi":
                    roi_uid = ""
                    roi_z_pos: float | None = None
                    inclusion = True
                    pts: list[tuple[int, int]] = []
                    for rchild in child:
                        rtag = _local_tag(rchild.tag)
                        if rtag == "imageSOP_UID" and rchild.text:
                            roi_uid = rchild.text.strip()
                        elif rtag == "imageZposition" and rchild.text:
                            try:
                                roi_z_pos = float(rchild.text.strip())
                            except ValueError:
                                pass
                        elif rtag == "inclusion" and rchild.text:
                            inclusion = rchild.text.strip().upper() != "FALSE"
                        elif rtag == "edgeMap":
                            x_val: int | None = None
                            y_val: int | None = None
                            for pt_el in rchild:
                                ptag = _local_tag(pt_el.tag)
                                if ptag == "xCoord" and pt_el.text:
                                    x_val = int(round(float(pt_el.text.strip())))
                                elif ptag == "yCoord" and pt_el.text:
                                    y_val = int(round(float(pt_el.text.strip())))
                            if x_val is not None and y_val is not None:
                                pts.append((x_val, y_val))

                    if len(pts) < min_inclusion_points:
                        continue

                    z_idx: int | None = uid_to_z.get(roi_uid)
                    if z_idx is None and roi_z_pos is not None and len(z_arr) > 0:
                        nearest = int(np.argmin(np.abs(z_arr - roi_z_pos)))
                        if abs(z_arr[nearest] - roi_z_pos) <= 5.0:
                            z_idx = nearest
                    if z_idx is None or not (0 <= z_idx < nz):
                        continue

                    canvas = Image.new("L", (nx, ny), 0)
                    ImageDraw.Draw(canvas).polygon(pts, outline=1, fill=1)
                    poly_mask = np.asarray(canvas, dtype=bool)
                    if inclusion:
                        inc_mask[z_idx] |= poly_mask
                    else:
                        exc_mask[z_idx] |= poly_mask

            mask = inc_mask & ~exc_mask
            vox = int(mask.sum())
            if vox > 0:
                coords = np.argwhere(mask)
                nodules.append(
                    {
                        "nodule_id": nodule_id or f"nodule-{len(nodules) + 1}",
                        "mask": mask,
                        "centroid_zyx": [round(float(c), 2) for c in coords.mean(axis=0)],
                        "voxel_count": vox,
                        "reader_count": 1,
                    }
                )
    return _cluster_lidc_consensus(nodules)


def _cluster_lidc_consensus(raw_nodules: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Cluster overlapping multi-reader LIDC-IDRI annotations into 50% consensus masks."""
    if len(raw_nodules) <= 1:
        return raw_nodules

    groups: list[list[dict[str, Any]]] = []
    for nod in raw_nodules:
        placed = False
        for grp in groups:
            if any(np.any(nod["mask"] & existing["mask"]) for existing in grp):
                grp.append(nod)
                placed = True
                break
        if not placed:
            groups.append([nod])

    consensus: list[dict[str, Any]] = []
    for idx, grp in enumerate(groups):
        n_readers = len(grp)
        if n_readers == 1:
            consensus.append(grp[0])
            continue
        vote_sum = np.sum([g["mask"].astype(np.uint8) for g in grp], axis=0)
        threshold = int(np.ceil(n_readers / 2.0))  # >= 50% radiologist agreement
        c_mask = vote_sum >= threshold
        if not np.any(c_mask):
            c_mask = vote_sum >= 1
        coords = np.argwhere(c_mask)
        consensus.append(
            {
                "nodule_id": f"consensus-{idx + 1} ({n_readers} readers)",
                "mask": c_mask,
                "centroid_zyx": [round(float(c), 2) for c in coords.mean(axis=0)],
                "voxel_count": int(c_mask.sum()),
                "reader_count": n_readers,
            }
        )
    return consensus


def load_lidc_case(case_dir: Path, case_id: str | None = None) -> LidcCase:
    """Load an LIDC-IDRI patient/series directory containing CT .dcm slices and optional XML annotations."""
    dcm_paths = sorted(case_dir.rglob("*.dcm"))
    if not dcm_paths:
        raise ValueError(f"No .dcm files found under {case_dir}")

    raw_datasets: list[pydicom.Dataset] = []
    blobs: list[tuple[str, bytes]] = []
    for p in dcm_paths:
        raw = p.read_bytes()
        try:
            ds = pydicom.dcmread(io.BytesIO(raw), force=True)
        except Exception:
            continue
        if not hasattr(ds, "PixelData") or str(getattr(ds, "Modality", "CT")).upper() != "CT":
            continue
        raw_datasets.append(ds)
        blobs.append((p.name, raw))

    if not raw_datasets:
        raise ValueError(f"No valid CT DICOM slices found under {case_dir}")

    raw_datasets, _ = select_primary_slices(raw_datasets)  # same slices, same order as the volume
    cid = case_id or case_dir.name
    study = load_dicom_blobs(blobs, study_id=f"lidc-{cid}")

    xml_paths = sorted(case_dir.rglob("*.xml"))
    nodules = parse_lidc_xml_masks(xml_paths, raw_datasets, study.volume_hu.shape) if xml_paths else []

    return LidcCase(case_id=cid, study=study, raw_datasets=raw_datasets, nodule_masks=nodules)


def download_lidc_subset(out_dir: Path, max_patients: int = 3) -> list[Path]:
    """Explicitly download a small LIDC-IDRI CT series subset (<= 5 patients) from TCIA NBIA API."""
    cap = min(max(1, int(max_patients)), 5)
    out_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []

    with httpx.Client(timeout=60.0, follow_redirects=True) as client:
        resp = client.get(f"{TCIA_NBIA_BASE}/getSeries", params={"Collection": "LIDC-IDRI", "Modality": "CT"})
        resp.raise_for_status()
        series_list = resp.json()
        # Pick smallest CT series (by ImageCount) for fast validation downloads
        series_list = [s for s in series_list if int(s.get("ImageCount", 0)) >= 20]
        series_list.sort(key=lambda s: int(s.get("ImageCount", 99999)))

        seen_patients: set[str] = set()
        for item in series_list:
            pid = str(item.get("PatientID", "unknown"))
            uid = str(item.get("SeriesInstanceUID", ""))
            if not uid or pid in seen_patients:
                continue
            seen_patients.add(pid)
            case_dir = out_dir / pid
            case_dir.mkdir(parents=True, exist_ok=True)

            zresp = client.get(f"{TCIA_NBIA_BASE}/getImage", params={"SeriesInstanceUID": uid})
            zresp.raise_for_status()
            case_root = case_dir.resolve()
            with zipfile.ZipFile(io.BytesIO(zresp.content)) as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    target = (case_root / info.filename).resolve()
                    if not target.is_relative_to(case_root):
                        raise ValueError(f"Unsafe path in downloaded archive: {info.filename}")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(zf.read(info.filename))
            downloaded.append(case_dir)
            if len(downloaded) >= cap:
                break

    return downloaded


def load_luna16_case(mhd_path: Path, annotations_csv: Path | None = None) -> Luna16Case:
    """Load a LUNA16 MetaImage (.mhd/.raw) CT scan and map annotations.csv world coordinates to voxel ZYX."""
    if not mhd_path.exists():
        raise ValueError(f"MetaImage file not found: {mhd_path}")

    img = sitk.ReadImage(str(mhd_path))
    vol_hu = sitk.GetArrayFromImage(img).astype(np.float32)  # (Z, Y, X)
    sx, sy, sz = img.GetSpacing()
    spacing_mm = (float(sz), float(sy), float(sx))
    series_uid = mhd_path.stem

    annotations: list[dict[str, Any]] = []
    if annotations_csv is not None and annotations_csv.exists():
        with annotations_csv.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("seriesuid", "").strip() != series_uid:
                    continue
                wx, wy, wz = float(row["coordX"]), float(row["coordY"]), float(row["coordZ"])
                diam_mm = float(row["diameter_mm"])
                # SimpleITK returns continuous index in (x, y, z) order
                ix, iy, iz = img.TransformPhysicalPointToContinuousIndex((wx, wy, wz))
                ref_vol = (4.0 / 3.0) * np.pi * ((diam_mm / 2.0) ** 3)
                annotations.append(
                    {
                        "world_xyz": [round(wx, 3), round(wy, 3), round(wz, 3)],
                        "voxel_zyx": [round(float(iz), 2), round(float(iy), 2), round(float(ix), 2)],
                        "diameter_mm": round(diam_mm, 3),
                        "ref_volume_mm3": round(float(ref_vol), 2),
                    }
                )

    return Luna16Case(
        series_uid=series_uid,
        volume_hu=vol_hu,
        spacing_mm=spacing_mm,
        is_dicom=False,
        annotations=annotations,
    )


def _decode_dicom_seg(
    seg_ds: pydicom.Dataset,
    sorted_ct: list[pydicom.Dataset],
    volume_shape: tuple[int, int, int],
) -> np.ndarray:
    """Decode a DICOM-SEG dataset onto the CT volume's (Z, Y, X) grid."""
    nz, ny, nx = volume_shape
    mask = np.zeros((nz, ny, nx), dtype=bool)
    frames = seg_ds.pixel_array
    if frames.ndim == 2:
        frames = frames[np.newaxis, :, :]

    uid_to_z = {str(getattr(ds, "SOPInstanceUID", "")): i for i, ds in enumerate(sorted_ct)}
    z_coords = np.asarray(
        [float(ds.ImagePositionPatient[2]) if hasattr(ds, "ImagePositionPatient") else float(i) for i, ds in enumerate(sorted_ct)],
        dtype=np.float64,
    )

    pffgs = getattr(seg_ds, "PerFrameFunctionalGroupsSequence", None)
    for fi in range(frames.shape[0]):
        target_z: int | None = None
        if pffgs is not None and fi < len(pffgs):
            fg = pffgs[fi]
            # Try ReferencedSOPInstanceUID first
            if hasattr(fg, "DerivationImageSequence") and fg.DerivationImageSequence:
                src_seq = getattr(fg.DerivationImageSequence[0], "SourceImageSequence", None)
                if src_seq:
                    ref_uid = str(getattr(src_seq[0], "ReferencedSOPInstanceUID", ""))
                    target_z = uid_to_z.get(ref_uid)
            # Fall back to PlanePositionSequence ImagePositionPatient[2]
            if target_z is None and hasattr(fg, "PlanePositionSequence") and fg.PlanePositionSequence:
                ipp = getattr(fg.PlanePositionSequence[0], "ImagePositionPatient", None)
                if ipp is not None and len(ipp) >= 3:
                    target_z = int(np.argmin(np.abs(z_coords - float(ipp[2]))))
        elif fi < nz:
            target_z = fi

        if target_z is not None and 0 <= target_z < nz and frames[fi].shape == (ny, nx):
            mask[target_z] |= frames[fi].astype(bool)

    return mask


def load_nsclc_case(case_dir: Path, case_id: str | None = None) -> NsclcCase:
    """Load an NSCLC-Radiomics patient folder (CT DICOM series + DICOM-SEG or NIfTI/MHD/NPY tumor mask)."""
    ct_datasets: list[pydicom.Dataset] = []
    ct_blobs: list[tuple[str, bytes]] = []
    seg_datasets: list[pydicom.Dataset] = []

    for p in sorted(case_dir.rglob("*.dcm")):
        raw = p.read_bytes()
        try:
            ds = pydicom.dcmread(io.BytesIO(raw), force=True)
        except Exception:
            continue
        if not hasattr(ds, "PixelData"):
            continue
        mod = str(getattr(ds, "Modality", "CT")).upper()
        if mod == "SEG":
            seg_datasets.append(ds)
        elif mod == "CT":
            ct_datasets.append(ds)
            ct_blobs.append((p.name, raw))

    if not ct_datasets:
        raise ValueError(f"No CT DICOM slices found under {case_dir}")

    ct_datasets, _ = select_primary_slices(ct_datasets)  # same slices, same order as the volume
    cid = case_id or case_dir.name
    study = load_dicom_blobs(ct_blobs, study_id=f"nsclc-{cid}")

    tumor_mask: np.ndarray | None = None
    mask_source = ""
    if seg_datasets:
        tumor_mask = _decode_dicom_seg(seg_datasets[0], ct_datasets, study.volume_hu.shape)
        mask_source = "DICOM-SEG"
    else:
        for pattern in ("*.nii.gz", "*.nii", "*.mhd", "*.nrrd", "*.npy"):
            matches = sorted(case_dir.rglob(pattern))
            if matches:
                mpath = matches[0]
                if pattern == "*.npy":
                    arr = np.load(mpath)
                else:
                    arr = sitk.GetArrayFromImage(sitk.ReadImage(str(mpath)))
                if arr.shape != study.volume_hu.shape:
                    raise ValueError(f"NSCLC mask shape {arr.shape} != CT shape {study.volume_hu.shape}")
                tumor_mask = arr.astype(bool)
                mask_source = mpath.name
                break

    if tumor_mask is None or not np.any(tumor_mask):
        raise ValueError(f"No non-empty tumor segmentation mask found under {case_dir}")

    return NsclcCase(
        case_id=cid,
        study=study,
        raw_datasets=ct_datasets,
        tumor_mask=tumor_mask,
        mask_source=mask_source,
    )


def load_synthea_patient_bundle(json_path: Path) -> SyntheaCase:
    """Load a Synthea HL7 FHIR R4 patient Bundle JSON and extract Patient and Condition context."""
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    if raw.get("resourceType") != "Bundle":
        raise ValueError(f"{json_path.name} is not a FHIR Bundle.")

    patient_res: dict[str, Any] | None = None
    cond_count = 0
    for entry in raw.get("entry", []):
        res = entry.get("resource", {})
        rt = res.get("resourceType")
        if rt == "Patient" and patient_res is None:
            patient_res = res
        elif rt == "Condition":
            cond_count += 1

    if patient_res is None or not patient_res.get("id"):
        raise ValueError(f"No Patient resource with id found in Synthea bundle {json_path.name}")

    return SyntheaCase(
        file_name=json_path.name,
        patient_id=str(patient_res["id"]),
        patient_resource=patient_res,
        condition_count=cond_count,
        raw_bundle=raw,
    )
