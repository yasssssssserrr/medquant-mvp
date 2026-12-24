"""Automated tests for the real-world dataset validation pipeline (LIDC-IDRI, LUNA16, NSCLC-Radiomics, Synthea).

Note: These tests validate dataset parsers, metrics, reference comparators, and report generation using
standards-compliant fixture files (LIDC XML, MetaImage .mhd/.raw, DICOM-SEG, Synthea FHIR R4 JSON).
They are intentionally separated from synthetic app unit tests in test_medquant.py.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from app.dicom_engine import generate_ct_phantom_series
from app.radiomics_engine import extract_radiomics
from validation.metrics import (
    compare_radiomics_reference,
    localization_error_mm,
    segmentation_metrics,
    validate_fhir_r4_bundle,
    volume_error_metrics,
)
from validation.runner import (
    validate_lidc_directory,
    validate_luna16_directory,
    validate_nsclc_directory,
    validate_synthea_directory,
    write_validation_reports,
)


def test_quantitative_metrics_exactness() -> None:
    a = np.zeros((10, 10, 10), dtype=bool)
    b = np.zeros((10, 10, 10), dtype=bool)
    a[2:6, 2:6, 2:6] = True  # 64 voxels
    b[4:8, 2:6, 2:6] = True  # 64 voxels, overlap = 32 voxels

    seg = segmentation_metrics(a, b)
    assert seg["dice"] == 0.5
    assert round(seg["iou"], 4) == round(32 / 96, 4)

    vol = volume_error_metrics(1100.0, 1000.0)
    assert vol["abs_error_mm3"] == 100.0
    assert vol["rel_error_pct"] == 10.0

    dist = localization_error_mm((10.0, 20.0, 30.0), (13.0, 24.0, 30.0), (2.0, 1.5, 1.0))
    # dz=3*2=6, dy=4*1.5=6 -> sqrt(72) = 8.485
    assert abs(dist - 8.485) < 0.01


def test_lidc_idri_dicom_xml_validation_workflow(tmp_path: Path) -> None:
    case_dir = tmp_path / "LIDC-IDRI-0001"
    paths, seeds = generate_ct_phantom_series(case_dir, seed=42)
    n1 = seeds[0]  # right lung nodule centered at (z=32, y=58, x=42)

    # Read actual SOPInstanceUIDs from generated DICOM slices to build an authentic LIDC-IDRI XML
    rois_xml: list[str] = []
    for z_idx in range(n1["z"] - 4, n1["z"] + 5):
        ds = pydicom.dcmread(paths[z_idx])
        sop_uid = str(ds.SOPInstanceUID)
        z_pos = float(ds.ImagePositionPatient[2])
        dz_abs = abs(z_idx - n1["z"])
        r = 9 if dz_abs <= 1 else (7 if dz_abs <= 2 else 5)
        pts = [
            (n1["x"] + int(round(r * np.cos(a))), n1["y"] + int(round(r * np.sin(a))))
            for a in np.linspace(0, 2 * np.pi, 12, endpoint=False)
        ]
        edges = "\n".join(f"<edgeMap><xCoord>{px}</xCoord><yCoord>{py}</yCoord></edgeMap>" for px, py in pts)
        rois_xml.append(
            f"<roi><imageZposition>{z_pos}</imageZposition><imageSOP_UID>{sop_uid}</imageSOP_UID>"
            f"<inclusion>TRUE</inclusion>{edges}</roi>"
        )

    lidc_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<LidcReadMessage xmlns="http://www.nih.gov">\n'
        "  <readingSession>\n"
        "    <unblindedReadNodule>\n"
        "      <noduleID>Nodule 001 R1</noduleID>\n"
        + "\n".join(rois_xml)
        + "\n    </unblindedReadNodule>\n"
        "  </readingSession>\n"
        "  <readingSession>\n"
        "    <unblindedReadNodule>\n"
        "      <noduleID>Nodule 001 R2</noduleID>\n"
        + "\n".join(rois_xml)
        + "\n    </unblindedReadNodule>\n"
        "  </readingSession>\n"
        "</LidcReadMessage>\n"
    )
    (case_dir / "annotations.xml").write_text(lidc_xml, encoding="utf-8")

    results = validate_lidc_directory(tmp_path, max_patients=3)
    assert len(results) == 1
    case_res = results[0]
    assert case_res["is_dicom"] is True
    assert case_res["dicom_validation"]["passed"] is True
    # Two overlapping radiologist readings must cluster into 1 consensus nodule
    assert case_res["nodule_count"] == 1
    assert "2 readers" in case_res["nodules"][0]["nodule_id"]

    nod = case_res["nodules"][0]
    assert nod["segmentation"]["dice"] > 0.65
    assert nod["segmentation"]["iou"] > 0.50
    assert nod["localization_error_mm"] < 3.0
    assert nod["radiomics_reference"]["max_rel_error_pct"] < 5.0
    assert nod["fhir_validation"]["valid"] is True

    json_p, csv_p = write_validation_reports({"dataset": "lidc", "cases": results}, tmp_path / "reports")
    assert json_p.exists() and csv_p.exists()
    with csv_p.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["dataset"] == "LIDC-IDRI"


def test_luna16_metaimage_validation_workflow(tmp_path: Path) -> None:
    # Build a 3D MetaImage (.mhd/.raw) with non-zero physical origin and a 12mm spherical nodule
    vol = np.full((32, 64, 64), -780.0, dtype=np.int16)
    z, y, x = np.ogrid[:32, :64, :64]
    # spacing: dz=1.5, dy=1.0, dx=1.0; nodule at voxel (16, 30, 34), radius 6mm
    r_mm = np.sqrt(((z - 16) * 1.5) ** 2 + ((y - 30) * 1.0) ** 2 + ((x - 34) * 1.0) ** 2)
    vol[r_mm <= 6.0] = 45

    img = sitk.GetImageFromArray(vol)
    img.SetSpacing((1.0, 1.0, 1.5))  # (dx, dy, dz)
    img.SetOrigin((-100.0, -50.0, -200.0))
    series_uid = "1.3.6.1.4.1.14519.5.2.1.6279.6001.100001"
    mhd_path = tmp_path / f"{series_uid}.mhd"
    sitk.WriteImage(img, str(mhd_path))

    # World coordinates for voxel (x=34, y=30, z=16)
    wx, wy, wz = img.TransformContinuousIndexToPhysicalPoint((34.0, 30.0, 16.0))
    ann_csv = tmp_path / "annotations.csv"
    ann_csv.write_text(
        "seriesuid,coordX,coordY,coordZ,diameter_mm\n"
        f"{series_uid},{wx:.4f},{wy:.4f},{wz:.4f},12.0\n",
        encoding="utf-8",
    )

    results = validate_luna16_directory(tmp_path, max_patients=3)
    assert len(results) == 1
    assert results[0]["is_dicom"] is False
    ann = results[0]["annotations"][0]
    assert ann["localization_error_mm"] < 1.0
    assert ann["volume_error"]["rel_error_pct"] < 15.0
    assert ann["radiomics_reference"]["max_rel_error_pct"] < 5.0


def test_nsclc_dicom_seg_validation_workflow(tmp_path: Path) -> None:
    case_dir = tmp_path / "LUNG1-001"
    paths, seeds = generate_ct_phantom_series(case_dir, seed=19)
    n1 = seeds[0]

    # Create a real multi-frame DICOM-SEG file referencing 5 CT slices around the nodule
    seg_slices = range(n1["z"] - 2, n1["z"] + 3)
    frames = []
    fg_seq = Sequence()
    for zi in seg_slices:
        ct_ds = pydicom.dcmread(paths[zi])
        f2d = np.zeros((128, 128), dtype=np.uint8)
        yy, xx = np.ogrid[:128, :128]
        f2d[((yy - n1["y"]) ** 2 + (xx - n1["x"]) ** 2) <= 6**2] = 1
        frames.append(f2d)

        fg = Dataset()
        deriv = Dataset()
        src = Dataset()
        src.ReferencedSOPInstanceUID = ct_ds.SOPInstanceUID
        deriv.SourceImageSequence = Sequence([src])
        fg.DerivationImageSequence = Sequence([deriv])
        fg_seq.append(fg)

    stack = np.stack(frames, axis=0)
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.66.4"
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    seg_ds = FileDataset(str(case_dir / "tumor_seg.dcm"), {}, file_meta=file_meta, preamble=b"\0" * 128)
    seg_ds.Modality = "SEG"
    seg_ds.Rows = 128
    seg_ds.Columns = 128
    seg_ds.NumberOfFrames = str(stack.shape[0])
    seg_ds.SamplesPerPixel = 1
    seg_ds.PhotometricInterpretation = "MONOCHROME2"
    seg_ds.BitsAllocated = 8
    seg_ds.BitsStored = 8
    seg_ds.HighBit = 7
    seg_ds.PixelRepresentation = 0
    seg_ds.PerFrameFunctionalGroupsSequence = fg_seq
    seg_ds.PixelData = stack.tobytes()
    seg_ds.save_as(case_dir / "tumor_seg.dcm", enforce_file_format=True)

    results = validate_nsclc_directory(tmp_path, max_patients=3)
    assert len(results) == 1
    res = results[0]
    assert res["mask_source"] == "DICOM-SEG"
    assert res["dicom_validation"]["passed"] is True
    assert res["reproducible"] is True
    assert res["radiomics_reference"]["max_rel_error_pct"] < 5.0
    assert res["fhir_validation"]["valid"] is True


def test_synthea_fhir_r4_validation_workflow(tmp_path: Path) -> None:
    synthea_bundle = {
        "resourceType": "Bundle",
        "type": "transaction",
        "entry": [
            {
                "fullUrl": "urn:uuid:syn-pat-001",
                "resource": {
                    "resourceType": "Patient",
                    "id": "syn-pat-001",
                    "name": [{"family": "Kovacs", "given": ["Elena"]}],
                    "gender": "female",
                    "birthDate": "1968-04-19",
                },
            },
            {
                "fullUrl": "urn:uuid:syn-cond-001",
                "resource": {
                    "resourceType": "Condition",
                    "id": "syn-cond-001",
                    "code": {"coding": [{"system": "http://snomed.info/sct", "code": "427359005", "display": "Solitary nodule of lung"}]},
                    "subject": {"reference": "Patient/syn-pat-001"},
                },
            },
        ],
    }
    (tmp_path / "Elena_Kovacs_syn-pat-001.json").write_text(json.dumps(synthea_bundle), encoding="utf-8")

    results = validate_synthea_directory(tmp_path, max_patients=5)
    assert len(results) == 1
    assert results[0]["synthea_conditions"] == 1
    assert results[0]["fhir_validation"]["valid"] is True
    assert results[0]["fhir_validation"]["resource_counts"]["Patient"] == 1
    assert results[0]["fhir_validation"]["resource_counts"]["Observation"] == 7


def test_lidc_exclusion_cavity_and_three_reader_consensus(tmp_path: Path) -> None:
    """Verify <inclusion>FALSE</inclusion> subtracts internal cavities and 3-reader >=50% voting drops 1-reader outliers."""
    from validation.datasets import parse_lidc_xml_masks

    paths, _ = generate_ct_phantom_series(tmp_path / "dcm", seed=5)
    datasets = [pydicom.dcmread(p) for p in paths]
    ds0 = datasets[10]
    uid = str(ds0.SOPInstanceUID)

    def _rect_roi(x0: int, y0: int, x1: int, y1: int, inc: str = "TRUE") -> str:
        pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        edges = "".join(f"<edgeMap><xCoord>{px}</xCoord><yCoord>{py}</yCoord></edgeMap>" for px, py in pts)
        return f"<roi><imageSOP_UID>{uid}</imageSOP_UID><inclusion>{inc}</inclusion>{edges}</roi>"

    # R1 & R2 mark [20..40, 20..40] with an inner cavity [28..32, 28..32] (inclusion=FALSE).
    # R3 marks [20..40, 20..40] PLUS an extra outlier extension [20..50, 20..40] that only 1/3 readers agree on.
    xml = (
        '<LidcReadMessage xmlns="http://www.nih.gov">'
        f"<readingSession><unblindedReadNodule><noduleID>R1</noduleID>{_rect_roi(20, 20, 40, 40)}{_rect_roi(28, 28, 32, 32, 'FALSE')}</unblindedReadNodule></readingSession>"
        f"<readingSession><unblindedReadNodule><noduleID>R2</noduleID>{_rect_roi(20, 20, 40, 40)}{_rect_roi(28, 28, 32, 32, 'FALSE')}</unblindedReadNodule></readingSession>"
        f"<readingSession><unblindedReadNodule><noduleID>R3</noduleID>{_rect_roi(20, 20, 50, 40)}</unblindedReadNodule></readingSession>"
        "</LidcReadMessage>"
    )
    xml_path = tmp_path / "consensus.xml"
    xml_path.write_text(xml, encoding="utf-8")

    nodules = parse_lidc_xml_masks([xml_path], datasets, (64, 128, 128))
    assert len(nodules) == 1
    assert nodules[0]["reader_count"] == 3
    m = nodules[0]["mask"]
    assert bool(m[10, 22, 22]) is True   # 3/3 readers -> included
    assert bool(m[10, 30, 30]) is False  # 1/3 readers (R1 & R2 excluded cavity) -> excluded
    assert bool(m[10, 25, 48]) is False  # 1/3 readers (only R3 outlier) -> excluded by 50% consensus


def test_reference_comparison_notices_one_wrong_feature() -> None:
    z, y, x = np.ogrid[:30, :30, :30]
    mask = (z - 15) ** 2 + (y - 15) ** 2 + (x - 15) ** 2 <= 9**2
    noise = np.random.default_rng(0).gamma(2.0, 20.0, mask.shape)
    vol = np.where(mask, noise, -800.0).astype(np.float32)
    rad = extract_radiomics(vol, mask, (1.0, 1.0, 1.0))
    assert compare_radiomics_reference(vol, mask, (1.0, 1.0, 1.0), rad)["max_rel_error_pct"] < 5.0

    rad["first_order"]["skewness"] *= 2
    assert compare_radiomics_reference(vol, mask, (1.0, 1.0, 1.0), rad)["max_rel_error_pct"] > 90.0


def test_fhir_validator_rejects_total_on_a_collection() -> None:
    errors = validate_fhir_r4_bundle({"resourceType": "Bundle", "type": "collection", "total": 1, "entry": [{}]})["errors"]
    assert any("bdl-1" in e for e in errors)


def test_duplicate_and_extra_series_slices_do_not_shift_ground_truth(tmp_path: Path) -> None:
    from validation.datasets import load_lidc_case

    case_dir = tmp_path / "LIDC-IDRI-0002"
    paths, _ = generate_ct_phantom_series(case_dir, seed=8)
    # Slices below the nodule: a file stored twice, and one slice of a second CT series
    (case_dir / "copy.dcm").write_bytes(paths[0].read_bytes())
    other = pydicom.dcmread(paths[1])
    other.SeriesInstanceUID, other.SOPInstanceUID = generate_uid(), generate_uid()
    other.save_as(case_dir / "other_series.dcm", enforce_file_format=True)

    uid = pydicom.dcmread(paths[20]).SOPInstanceUID
    edges = "".join(f"<edgeMap><xCoord>{x}</xCoord><yCoord>{y}</yCoord></edgeMap>" for x, y in ((5, 5), (15, 5), (15, 15)))
    (case_dir / "a.xml").write_text(
        f"<r><unblindedReadNodule><noduleID>N</noduleID><roi><imageSOP_UID>{uid}</imageSOP_UID>{edges}</roi></unblindedReadNodule></r>",
        encoding="utf-8",
    )
    case = load_lidc_case(case_dir)
    assert case.study.volume_hu.shape[0] == len(case.raw_datasets) == 64
    assert case.nodule_masks[0]["centroid_zyx"][0] == 20


def test_reference_comparison_accepts_small_nodules_with_values_near_zero() -> None:
    mask = np.zeros((5, 6, 6), dtype=bool)
    mask[1:4, 1:4, 1:5] = True  # 36 voxels
    noise = np.random.default_rng(1).gamma(2.0, 20.0, mask.shape)
    vol = np.where(mask, noise - noise[mask].mean() + 0.01, -800.0).astype(np.float32)
    rad = extract_radiomics(vol, mask, (1.0, 1.0, 1.0))
    features = compare_radiomics_reference(vol, mask, (1.0, 1.0, 1.0), rad)["features"]
    for name in ("mean_hu", "median_hu", "variance_hu", "skewness"):
        assert features[name]["rel_error_pct"] < 1.0, name
