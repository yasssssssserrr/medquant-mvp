"""Quantitative validation metrics for segmentation, volume, localization, DICOM, radiomics, and FHIR R4."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pydicom
import SimpleITK as sitk

from app.dicom_engine import VolumeStudy


def segmentation_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray) -> dict[str, Any]:
    """Compute Dice Similarity Coefficient (DSC) and Intersection over Union (IoU / Jaccard)."""
    p = pred_mask.astype(bool)
    g = gt_mask.astype(bool)
    if p.shape != g.shape:
        raise ValueError(f"Mask shape mismatch: pred {p.shape} vs gt {g.shape}")

    inter = int(np.sum(p & g))
    union = int(np.sum(p | g))
    p_sum = int(np.sum(p))
    g_sum = int(np.sum(g))

    dice = (2.0 * inter / (p_sum + g_sum)) if (p_sum + g_sum) > 0 else 1.0
    iou = (inter / union) if union > 0 else 1.0
    return {
        "dice": round(float(dice), 4),
        "iou": round(float(iou), 4),
        "pred_voxels": p_sum,
        "gt_voxels": g_sum,
        "intersection_voxels": inter,
    }


def volume_error_metrics(pred_vol_mm3: float, ref_vol_mm3: float) -> dict[str, float]:
    """Compute absolute (mm3) and relative (%) volume error against reference."""
    abs_err = abs(float(pred_vol_mm3) - float(ref_vol_mm3))
    rel_err = (abs_err / float(ref_vol_mm3) * 100.0) if ref_vol_mm3 > 1e-9 else 0.0
    return {
        "pred_volume_mm3": round(float(pred_vol_mm3), 2),
        "ref_volume_mm3": round(float(ref_vol_mm3), 2),
        "abs_error_mm3": round(abs_err, 2),
        "rel_error_pct": round(rel_err, 2),
    }


def localization_error_mm(
    pred_centroid_zyx: tuple[float, float, float] | list[float],
    gt_centroid_zyx: tuple[float, float, float] | list[float],
    spacing_mm: tuple[float, float, float],
) -> float:
    """Compute 3D physical Euclidean distance (mm) between predicted and ground-truth centroids."""
    diff = (np.asarray(pred_centroid_zyx, dtype=np.float64) - np.asarray(gt_centroid_zyx, dtype=np.float64)) * np.asarray(
        spacing_mm, dtype=np.float64
    )
    return round(float(np.linalg.norm(diff)), 3)


def validate_dicom_ingestion(
    study: VolumeStudy,
    raw_datasets: list[pydicom.Dataset] | None = None,
) -> dict[str, Any]:
    """Validate DICOM metadata consistency, slice z-ordering monotonicity, HU range, and PS3.15 de-ID."""
    issues: list[str] = []
    meta = study.metadata
    dz, dy, dx = study.spacing_mm

    spacing_positive = all(s > 0 for s in (dz, dy, dx))
    if not spacing_positive:
        issues.append(f"Non-positive voxel spacing: {study.spacing_mm}")

    # Real clinical CT scanners use -2048/-3024 for circular FOV padding and >6000 HU for metal implants.
    # Validate physical calibration using robust percentiles alongside extended CT bounds.
    hu_min, hu_max = float(study.volume_hu.min()), float(study.volume_hu.max())
    p5, p99 = [float(v) for v in np.percentile(study.volume_hu, [5, 99])]
    hu_calibrated = (-4096.0 <= hu_min <= 500.0) and (-200.0 <= p99 <= 6000.0) and (p5 <= 200.0) and (hu_max <= 32768.0)
    if not hu_calibrated:
        issues.append(f"Unexpected HU calibration: min={hu_min:.1f}, p5={p5:.1f}, p99={p99:.1f}, max={hu_max:.1f}")

    phi_removed = str(meta.get("patient_id", "")).startswith("SUBJ-") and len(study.deid_audit) > 0
    if not phi_removed:
        issues.append("PS3.15 de-identification audit missing or PatientID not pseudonymized.")

    slice_ordering_monotonic = True
    if raw_datasets and len(raw_datasets) >= 2:
        z_positions: list[float] = []
        for ds in raw_datasets:
            ipp = getattr(ds, "ImagePositionPatient", None)
            if ipp is not None and len(ipp) >= 3:
                try:
                    z_positions.append(float(ipp[2]))
                except (TypeError, ValueError):
                    pass
        if len(z_positions) >= 2:
            diffs = np.diff(z_positions)
            slice_ordering_monotonic = bool(np.all(diffs >= -1e-4) or np.all(diffs <= 1e-4))
            if not slice_ordering_monotonic:
                issues.append("Slice ImagePositionPatient[2] values are not monotonic.")

    return {
        "passed": len(issues) == 0,
        "slice_count": int(study.volume_hu.shape[0]),
        "spacing_positive": spacing_positive,
        "hu_calibrated": hu_calibrated,
        "phi_removed": phi_removed,
        "slice_ordering_monotonic": slice_ordering_monotonic,
        "issues": issues,
    }


def _extract_reference_pyradiomics(
    volume_hu: np.ndarray,
    mask: np.ndarray,
    spacing_mm: tuple[float, float, float],
    bin_width_hu: float = 25.0,
) -> dict[str, float] | None:
    """Use PyRadiomics as independent reference when installed (Python 3.9-3.11)."""
    try:
        from radiomics import featureextractor  # type: ignore
    except Exception:
        return None

    img = sitk.GetImageFromArray(volume_hu.astype(np.float32))
    msk = sitk.GetImageFromArray(mask.astype(np.uint8))
    # SimpleITK spacing order is (dx, dy, dz)
    sitk_spacing = (float(spacing_mm[2]), float(spacing_mm[1]), float(spacing_mm[0]))
    img.SetSpacing(sitk_spacing)
    msk.SetSpacing(sitk_spacing)

    extractor = featureextractor.RadiomicsFeatureExtractor(binWidth=bin_width_hu)
    extractor.disableAllFeatures()
    extractor.enableFeatureClassByName("firstorder")
    extractor.enableFeatureClassByName("shape")
    extractor.enableFeatureClassByName("glcm")
    res = extractor.execute(img, msk)

    return {
        "mean_hu": float(res["original_firstorder_Mean"]),
        "median_hu": float(res["original_firstorder_Median"]),
        "variance_hu": float(res["original_firstorder_Variance"]),
        "p10_hu": float(res["original_firstorder_10Percentile"]),
        "p90_hu": float(res["original_firstorder_90Percentile"]),
        "skewness": float(res["original_firstorder_Skewness"]),
        "entropy_bits": float(res["original_firstorder_Entropy"]),
        "volume_mm3": float(res["original_shape_VoxelVolume"]),
        "sphericity": float(res["original_shape_Sphericity"]),
        "max_3d_diameter_mm": float(res["original_shape_Maximum3DDiameter"]),
        "glcm_contrast": float(res["original_glcm_Contrast"]),
    }


def _extract_reference_simpleitk(
    volume_hu: np.ndarray,
    mask: np.ndarray,
    spacing_mm: tuple[float, float, float],
) -> dict[str, float]:
    """Independent C++ ITK reference via SimpleITK LabelIntensityStatistics + LabelShapeStatistics."""
    img = sitk.GetImageFromArray(volume_hu.astype(np.float32))
    msk = sitk.GetImageFromArray(mask.astype(np.uint8))
    sitk_spacing = (float(spacing_mm[2]), float(spacing_mm[1]), float(spacing_mm[0]))
    img.SetSpacing(sitk_spacing)
    msk.SetSpacing(sitk_spacing)

    intensity = sitk.LabelIntensityStatisticsImageFilter()
    intensity.SetNumberOfBins(4096)  # ITK reads the median from a histogram
    intensity.Execute(msk, img)

    shape = sitk.LabelShapeStatisticsImageFilter()
    shape.ComputeFeretDiameterOn()
    shape.Execute(msk)

    n = int(mask.sum())
    # ITK divides by n - 1, MedQuant by n
    variance = float(intensity.GetVariance(1)) * (n - 1) / n
    skewness = float(intensity.GetSkewness(1)) * (n / (n - 1)) ** 1.5 if variance > 1e-9 else 0.0
    return {
        "mean_hu": float(intensity.GetMean(1)),
        "median_hu": float(intensity.GetMedian(1)),
        "variance_hu": variance,
        "skewness": skewness,
        "volume_mm3": float(shape.GetPhysicalSize(1)),
        "equivalent_diameter_mm": float(2.0 * shape.GetEquivalentSphericalRadius(1)),
        "max_3d_diameter_mm": float(shape.GetFeretDiameter(1)),
    }


def compare_radiomics_reference(
    volume_hu: np.ndarray,
    mask: np.ndarray,
    spacing_mm: tuple[float, float, float],
    medquant_radiomics: dict[str, Any],
) -> dict[str, Any]:
    """Compare MedQuant radiomics against PyRadiomics (if available) or SimpleITK ITK C++ reference."""
    ref = _extract_reference_pyradiomics(volume_hu, mask, spacing_mm)
    backend = "pyradiomics"
    if ref is None:
        ref = _extract_reference_simpleitk(volume_hu, mask, spacing_mm)
        backend = "simpleitk_itk"

    mq_flat = {
        "mean_hu": float(medquant_radiomics["first_order"]["mean_hu"]),
        "median_hu": float(medquant_radiomics["first_order"]["median_hu"]),
        "variance_hu": float(medquant_radiomics["first_order"]["variance_hu"]),
        "p10_hu": float(medquant_radiomics["first_order"]["p10_hu"]),
        "p90_hu": float(medquant_radiomics["first_order"]["p90_hu"]),
        "skewness": float(medquant_radiomics["first_order"]["skewness"]),
        "entropy_bits": float(medquant_radiomics["first_order"]["entropy_bits"]),
        "volume_mm3": float(medquant_radiomics["shape_3d"]["volume_mm3"]),
        "sphericity": float(medquant_radiomics["shape_3d"]["sphericity"]),
        "equivalent_diameter_mm": float(medquant_radiomics["shape_3d"]["equivalent_diameter_mm"]),
        "max_3d_diameter_mm": float(medquant_radiomics["shape_3d"]["max_3d_diameter_mm"]),
        "glcm_contrast": float(medquant_radiomics["glcm_3d"]["contrast"]),
    }

    # These can be close to 0, where a tiny difference would look like a huge relative error
    roi_std = ref["variance_hu"] ** 0.5
    min_scale = {"mean_hu": roi_std, "median_hu": roi_std, "p10_hu": roi_std, "p90_hu": roi_std, "skewness": 1.0}

    comparisons: dict[str, dict[str, float]] = {}
    for feat, ref_val in ref.items():
        if feat not in mq_flat:
            continue
        mq_val = mq_flat[feat]
        ae = abs(mq_val - ref_val)
        scale = max(abs(ref_val), min_scale.get(feat, 0.0))
        re_pct = (ae / scale * 100.0) if scale > 1e-6 else (0.0 if ae < 1e-6 else 100.0)
        comparisons[feat] = {
            "medquant": round(mq_val, 4),
            "reference": round(ref_val, 4),
            "abs_error": round(ae, 4),
            "rel_error_pct": round(re_pct, 2),
        }

    return {
        "reference_backend": backend,
        "features_compared": len(comparisons),
        # Worst single feature: an average or correlation over mixed units (mm3, HU, ratios) hides small features
        "max_rel_error_pct": max(c["rel_error_pct"] for c in comparisons.values()),
        "features": comparisons,
    }


def validate_fhir_r4_bundle(
    bundle: dict[str, Any],
    expected_patient_id: str | None = None,
) -> dict[str, Any]:
    """Validate HL7 FHIR R4 Bundle schema compliance, required fields, coding systems, and reference integrity."""
    errors: list[str] = []

    if bundle.get("resourceType") != "Bundle":
        errors.append("Root resourceType must be 'Bundle'.")
    if bundle.get("type") not in ("collection", "document", "transaction", "searchset"):
        errors.append(f"Invalid Bundle.type: {bundle.get('type')}")

    entries = bundle.get("entry")
    if not isinstance(entries, list) or not entries:
        errors.append("Bundle.entry must be a non-empty list.")
        return {"valid": False, "resource_counts": {}, "errors": errors}

    if "total" in bundle and bundle.get("type") not in ("searchset", "history"):
        errors.append("Bundle.total is only allowed in searchset and history bundles (bdl-1).")

    resource_ids: set[str] = set()
    counts: dict[str, int] = {}
    date_re = re.compile(r"^\d{4}(-\d{2}(-\d{2})?)?$")

    for idx, entry in enumerate(entries):
        res = entry.get("resource") if isinstance(entry, dict) else None
        if not isinstance(res, dict) or not res.get("resourceType"):
            errors.append(f"Entry {idx} missing valid resource object.")
            continue
        rt = str(res["resourceType"])
        counts[rt] = counts.get(rt, 0) + 1
        if res.get("id"):
            resource_ids.add(f"{rt}/{res['id']}")

    for required_rt in ("ImagingStudy", "DiagnosticReport", "Observation"):
        if counts.get(required_rt, 0) < 1:
            errors.append(f"Missing required resourceType: {required_rt}")

    for entry in entries:
        res = entry.get("resource", {})
        rt = res.get("resourceType")

        if rt == "ImagingStudy":
            if res.get("status") not in ("registered", "available", "cancelled", "entered-in-error", "unknown"):
                errors.append(f"Invalid ImagingStudy.status: {res.get('status')}")
            started = str(res.get("started", ""))
            if started and not date_re.match(started[:10]):
                errors.append(f"Invalid ImagingStudy.started date: {started}")
            subj_ref = res.get("subject", {}).get("reference", "")
            if expected_patient_id and subj_ref != f"Patient/{expected_patient_id}":
                errors.append(f"ImagingStudy.subject ({subj_ref}) != Patient/{expected_patient_id}")

        elif rt == "Observation":
            if not res.get("code", {}).get("coding"):
                errors.append(f"Observation {res.get('id')} missing code.coding.")
            vq = res.get("valueQuantity", {})
            if vq.get("system") != "http://unitsofmeasure.org" or "value" not in vq or not vq.get("code"):
                errors.append(f"Observation {res.get('id')} missing valid UCUM valueQuantity.")
            for ref_obj in res.get("derivedFrom", []):
                ref = ref_obj.get("reference", "")
                if ref and ref not in resource_ids:
                    errors.append(f"Observation {res.get('id')} broken derivedFrom reference: {ref}")

        elif rt == "DiagnosticReport":
            if not res.get("code", {}).get("coding"):
                errors.append("DiagnosticReport missing code.coding.")
            for ref_obj in res.get("result", []):
                ref = ref_obj.get("reference", "")
                if ref not in resource_ids:
                    errors.append(f"DiagnosticReport broken result reference: {ref}")
            for ref_obj in res.get("imagingStudy", []):
                ref = ref_obj.get("reference", "")
                if ref not in resource_ids:
                    errors.append(f"DiagnosticReport broken imagingStudy reference: {ref}")

    return {
        "valid": len(errors) == 0,
        "resource_counts": counts,
        "errors": errors,
    }
