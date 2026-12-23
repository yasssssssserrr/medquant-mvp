"""Reusable validation runner for LIDC-IDRI, LUNA16, NSCLC-Radiomics, and Synthea datasets.

Usage (from backend/):
    python -m validation.runner --dataset lidc --data-dir C:/external/lidc --out-dir C:/external/reports --max-patients 5
    python -m validation.runner --dataset luna16 --data-dir C:/external/luna16 --out-dir C:/external/reports
    python -m validation.runner --dataset nsclc --data-dir C:/external/nsclc --out-dir C:/external/reports
    python -m validation.runner --dataset synthea --data-dir C:/external/synthea --out-dir C:/external/reports
    python -m validation.runner --dataset lidc --download --data-dir C:/external/lidc --max-patients 3
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from app.dicom_engine import pseudo_uid
from app.fhir_export import build_fhir_r4_bundle
from app.radiomics_engine import extract_radiomics, segment_lesion_3d
from validation.datasets import (
    download_lidc_subset,
    load_lidc_case,
    load_luna16_case,
    load_nsclc_case,
    load_synthea_patient_bundle,
)
from validation.metrics import (
    compare_radiomics_reference,
    localization_error_mm,
    segmentation_metrics,
    validate_dicom_ingestion,
    validate_fhir_r4_bundle,
    volume_error_metrics,
)


def validate_lidc_directory(data_dir: Path, max_patients: int = 5) -> list[dict[str, Any]]:
    """Validate LIDC-IDRI DICOM ingestion, 3D reconstruction, XML nodule segmentation, radiomics, and FHIR."""
    case_dirs = [p for p in sorted(data_dir.iterdir()) if p.is_dir()][:max_patients]
    if not case_dirs and list(data_dir.glob("*.dcm")):
        case_dirs = [data_dir]

    results: list[dict[str, Any]] = []
    for cdir in case_dirs:
        case = load_lidc_case(cdir)
        dicom_check = validate_dicom_ingestion(case.study, case.raw_datasets)

        nodule_reports: list[dict[str, Any]] = []
        for nod in case.nodule_masks:
            gt_mask = nod["mask"]
            gt_centroid = nod["centroid_zyx"]
            seed = (int(round(gt_centroid[0])), int(round(gt_centroid[1])), int(round(gt_centroid[2])))

            pred_mask, seg_info = segment_lesion_3d(case.study.volume_hu, case.study.spacing_mm, seed_zyx=seed)
            seg_m = segmentation_metrics(pred_mask, gt_mask)
            loc_err = localization_error_mm(seg_info["centroid_zyx"], gt_centroid, case.study.spacing_mm)

            gt_rad = extract_radiomics(case.study.volume_hu, gt_mask, case.study.spacing_mm)
            pred_rad = extract_radiomics(case.study.volume_hu, pred_mask, case.study.spacing_mm)
            vol_err = volume_error_metrics(pred_rad["shape_3d"]["volume_mm3"], gt_rad["shape_3d"]["volume_mm3"])
            ref_cmp = compare_radiomics_reference(case.study.volume_hu, gt_mask, case.study.spacing_mm, gt_rad)

            fhir = build_fhir_r4_bundle(case.study.metadata, seg_info, pred_rad)
            fhir_check = validate_fhir_r4_bundle(fhir, expected_patient_id=case.study.metadata["patient_id"])

            nodule_reports.append(
                {
                    "nodule_id": nod["nodule_id"],
                    "segmentation": seg_m,
                    "localization_error_mm": loc_err,
                    "volume_error": vol_err,
                    "radiomics_reference": ref_cmp,
                    "fhir_validation": fhir_check,
                }
            )

        results.append(
            {
                "dataset": "LIDC-IDRI",
                "case_id": case.case_id,
                "is_dicom": True,
                "dicom_validation": dicom_check,
                "nodule_count": len(nodule_reports),
                "nodules": nodule_reports,
            }
        )
    return results


def validate_luna16_directory(data_dir: Path, max_patients: int = 5) -> list[dict[str, Any]]:
    """Validate LUNA16 MetaImage (.mhd/.raw) 3D processing, localization, volume, and radiomics (non-DICOM)."""
    mhd_files = sorted(data_dir.rglob("*.mhd"))[:max_patients]
    csv_candidates = list(data_dir.rglob("annotations.csv"))
    ann_csv = csv_candidates[0] if csv_candidates else None

    results: list[dict[str, Any]] = []
    for mhd in mhd_files:
        case = load_luna16_case(mhd, annotations_csv=ann_csv)
        ann_reports: list[dict[str, Any]] = []

        for idx, ann in enumerate(case.annotations):
            vz, vy, vx = ann["voxel_zyx"]
            seed = (int(round(vz)), int(round(vy)), int(round(vx)))
            pred_mask, seg_info = segment_lesion_3d(
                case.volume_hu,
                case.spacing_mm,
                seed_zyx=seed,
                max_radius_mm=max(float(ann["diameter_mm"]) * 1.5, 12.0),
            )
            loc_err = localization_error_mm(seg_info["centroid_zyx"], ann["voxel_zyx"], case.spacing_mm)
            rad = extract_radiomics(case.volume_hu, pred_mask, case.spacing_mm)
            vol_err = volume_error_metrics(rad["shape_3d"]["volume_mm3"], ann["ref_volume_mm3"])
            ref_cmp = compare_radiomics_reference(case.volume_hu, pred_mask, case.spacing_mm, rad)

            ann_reports.append(
                {
                    "annotation_index": idx,
                    "ref_diameter_mm": ann["diameter_mm"],
                    "pred_recist_mm": rad["shape_3d"]["recist_axial_diameter_mm"],
                    "localization_error_mm": loc_err,
                    "volume_error": vol_err,
                    "radiomics_reference": ref_cmp,
                }
            )

        results.append(
            {
                "dataset": "LUNA16",
                "case_id": case.series_uid,
                "is_dicom": False,
                "shape": list(case.volume_hu.shape),
                "spacing_mm": [round(s, 4) for s in case.spacing_mm],
                "annotation_count": len(ann_reports),
                "annotations": ann_reports,
            }
        )
    return results


def validate_nsclc_directory(data_dir: Path, max_patients: int = 5) -> list[dict[str, Any]]:
    """Validate NSCLC-Radiomics DICOM CT + real tumor masks for shape, first-order, and GLCM reproducibility."""
    case_dirs = [p for p in sorted(data_dir.iterdir()) if p.is_dir()][:max_patients]
    if not case_dirs and list(data_dir.glob("*.dcm")):
        case_dirs = [data_dir]

    results: list[dict[str, Any]] = []
    for cdir in case_dirs:
        case = load_nsclc_case(cdir)
        dicom_check = validate_dicom_ingestion(case.study, case.raw_datasets)
        rad1 = extract_radiomics(case.study.volume_hu, case.tumor_mask, case.study.spacing_mm)
        rad2 = extract_radiomics(case.study.volume_hu, case.tumor_mask, case.study.spacing_mm)
        reproducible = rad1 == rad2
        ref_cmp = compare_radiomics_reference(case.study.volume_hu, case.tumor_mask, case.study.spacing_mm, rad1)

        coords = np.argwhere(case.tumor_mask)
        centroid = [round(float(c), 2) for c in coords.mean(axis=0)]
        seg_info = {"seed_zyx": [int(round(c)) for c in centroid], "voxel_count": int(case.tumor_mask.sum())}
        fhir = build_fhir_r4_bundle(case.study.metadata, seg_info, rad1)
        fhir_check = validate_fhir_r4_bundle(fhir, expected_patient_id=case.study.metadata["patient_id"])

        results.append(
            {
                "dataset": "NSCLC-Radiomics",
                "case_id": case.case_id,
                "is_dicom": True,
                "mask_source": case.mask_source,
                "dicom_validation": dicom_check,
                "reproducible": reproducible,
                "shape_3d": rad1["shape_3d"],
                "first_order_summary": {
                    "mean_hu": rad1["first_order"]["mean_hu"],
                    "entropy_bits": rad1["first_order"]["entropy_bits"],
                },
                "glcm_3d": rad1["glcm_3d"],
                "radiomics_reference": ref_cmp,
                "fhir_validation": fhir_check,
            }
        )
    return results


def validate_synthea_directory(data_dir: Path, max_patients: int = 5) -> list[dict[str, Any]]:
    """Validate MedQuant HL7 FHIR R4 Bundle generation & Patient/DiagnosticReport integration with Synthea."""
    json_files = sorted(data_dir.rglob("*.json"))[:max_patients]
    results: list[dict[str, Any]] = []

    # Representative quantitative measurements used to test FHIR integration with real Synthea Patient records
    sample_rad = {
        "first_order": {"mean_hu": 38.2, "entropy_bits": 2.41},
        "shape_3d": {"voxel_count": 1740, "volume_mm3": 5011.2, "volume_ml": 5.011, "recist_axial_diameter_mm": 23.67, "sphericity": 0.8313},
        "glcm_3d": {"contrast": 2.18, "homogeneity": 0.612},
        "risk_assessment": {
            "score_0_to_100": 77.0,
            "category": "High Suspicion",
            "lung_rads_analog": "Lung-RADS 4B (Research Analog)",
            "disclaimer": "Research-only quantitative radiomics prototype; NOT cleared for clinical diagnosis.",
        },
    }

    for jf in json_files:
        scase = load_synthea_patient_bundle(jf)
        study_meta = {
            "study_id": f"synthea-{scase.patient_id[:12]}",
            "patient_id": scase.patient_id,
            "modality": "CT",
            "study_description": "CT CHEST QUANTITATIVE VALIDATION",
            "series_description": "SYNTHEA FHIR INTEGRATION",
            "study_date": "20260101",
            "study_instance_uid": pseudo_uid(scase.patient_id),
            "series_instance_uid": pseudo_uid(f"{scase.patient_id}-series"),
            "slice_count": 64,
        }
        bundle = build_fhir_r4_bundle(study_meta, {"seed_zyx": [32, 58, 42]}, sample_rad)
        # Embed Synthea Patient resource into the integrated bundle
        bundle["entry"].insert(0, {"fullUrl": f"urn:uuid:{scase.patient_id}", "resource": scase.patient_resource})
        bundle["total"] = len(bundle["entry"])

        fhir_check = validate_fhir_r4_bundle(bundle, expected_patient_id=scase.patient_id)
        results.append(
            {
                "dataset": "Synthea",
                "case_id": scase.patient_id,
                "source_file": scase.file_name,
                "synthea_conditions": scase.condition_count,
                "fhir_validation": fhir_check,
            }
        )
    return results


def write_validation_reports(report: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    """Write structured JSON and flat CSV benchmark reports."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "validation_report.json"
    csv_path = out_dir / "validation_summary.csv"

    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    rows: list[dict[str, Any]] = []
    for item in report.get("cases", []):
        ds = item["dataset"]
        cid = item["case_id"]
        if ds == "LIDC-IDRI":
            for nod in item.get("nodules", []):
                rows.append(
                    {
                        "dataset": ds,
                        "case_id": cid,
                        "sub_id": nod["nodule_id"],
                        "dicom_passed": item["dicom_validation"]["passed"],
                        "dice": nod["segmentation"]["dice"],
                        "iou": nod["segmentation"]["iou"],
                        "loc_error_mm": nod["localization_error_mm"],
                        "vol_rel_error_pct": nod["volume_error"]["rel_error_pct"],
                        "radiomics_ref": nod["radiomics_reference"]["reference_backend"],
                        "radiomics_mae": nod["radiomics_reference"]["mae"],
                        "radiomics_pearson_r": nod["radiomics_reference"]["pearson_r"],
                        "fhir_valid": nod["fhir_validation"]["valid"],
                    }
                )
        elif ds == "LUNA16":
            for ann in item.get("annotations", []):
                rows.append(
                    {
                        "dataset": ds,
                        "case_id": cid,
                        "sub_id": f"ann-{ann['annotation_index']}",
                        "dicom_passed": "N/A (MetaImage)",
                        "dice": "",
                        "iou": "",
                        "loc_error_mm": ann["localization_error_mm"],
                        "vol_rel_error_pct": ann["volume_error"]["rel_error_pct"],
                        "radiomics_ref": ann["radiomics_reference"]["reference_backend"],
                        "radiomics_mae": ann["radiomics_reference"]["mae"],
                        "radiomics_pearson_r": ann["radiomics_reference"]["pearson_r"],
                        "fhir_valid": "",
                    }
                )
        elif ds == "NSCLC-Radiomics":
            rows.append(
                {
                    "dataset": ds,
                    "case_id": cid,
                    "sub_id": item.get("mask_source", "mask"),
                    "dicom_passed": item["dicom_validation"]["passed"],
                    "dice": "",
                    "iou": "",
                    "loc_error_mm": "",
                    "vol_rel_error_pct": "",
                    "radiomics_ref": item["radiomics_reference"]["reference_backend"],
                    "radiomics_mae": item["radiomics_reference"]["mae"],
                    "radiomics_pearson_r": item["radiomics_reference"]["pearson_r"],
                    "fhir_valid": item["fhir_validation"]["valid"],
                }
            )
        elif ds == "Synthea":
            rows.append(
                {
                    "dataset": ds,
                    "case_id": cid,
                    "sub_id": item.get("source_file", ""),
                    "dicom_passed": "N/A (FHIR)",
                    "dice": "",
                    "iou": "",
                    "loc_error_mm": "",
                    "vol_rel_error_pct": "",
                    "radiomics_ref": "",
                    "radiomics_mae": "",
                    "radiomics_pearson_r": "",
                    "fhir_valid": item["fhir_validation"]["valid"],
                }
            )

    fieldnames = [
        "dataset",
        "case_id",
        "sub_id",
        "dicom_passed",
        "dice",
        "iou",
        "loc_error_mm",
        "vol_rel_error_pct",
        "radiomics_ref",
        "radiomics_mae",
        "radiomics_pearson_r",
        "fhir_valid",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return json_path, csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description="MedQuant Real-World Medical Dataset Validation Runner")
    parser.add_argument("--dataset", required=True, choices=["lidc", "luna16", "nsclc", "synthea"])
    parser.add_argument("--data-dir", required=True, type=Path, help="External dataset directory (outside repo)")
    parser.add_argument("--out-dir", required=True, type=Path, help="Output directory for JSON/CSV reports")
    parser.add_argument("--max-patients", type=int, default=5, help="Maximum number of patients/cases to evaluate")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Explicitly download a small LIDC-IDRI subset (<=5 patients) from TCIA NBIA API before validating",
    )
    args = parser.parse_args()

    if args.download:
        if args.dataset != "lidc":
            raise SystemExit("--download is only supported for LIDC-IDRI (TCIA public NBIA API).")
        downloaded = download_lidc_subset(args.data_dir, max_patients=args.max_patients)
        print(f"Downloaded {len(downloaded)} LIDC-IDRI CT series to {args.data_dir}")

    if args.dataset == "lidc":
        cases = validate_lidc_directory(args.data_dir, max_patients=args.max_patients)
    elif args.dataset == "luna16":
        cases = validate_luna16_directory(args.data_dir, max_patients=args.max_patients)
    elif args.dataset == "nsclc":
        cases = validate_nsclc_directory(args.data_dir, max_patients=args.max_patients)
    else:
        cases = validate_synthea_directory(args.data_dir, max_patients=args.max_patients)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": args.dataset,
        "cases_evaluated": len(cases),
        "cases": cases,
    }
    json_path, csv_path = write_validation_reports(report, args.out_dir)
    print(f"Validation complete ({len(cases)} cases). Reports saved to:\n  JSON: {json_path}\n  CSV:  {csv_path}")


if __name__ == "__main__":
    main()
