"""End-to-end scientific and API tests for MedQuant."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.dicom_engine import generate_ct_phantom_series, load_dicom_blobs
from app.main import app
from app.radiomics_engine import extract_radiomics

client = TestClient(app)


def test_dicom_generation_and_hipaa_deidentification(tmp_path: Path) -> None:
    paths, seeds = generate_ct_phantom_series(tmp_path / "dcm", seed=7)
    assert len(paths) == 64
    assert len(seeds) == 2

    blobs = [(p.name, p.read_bytes()) for p in paths]
    study = load_dicom_blobs(blobs, study_id="test-study", default_seeds=seeds)

    # Verify HIPAA Safe Harbor / PS3.15 de-identification stripped PHI
    meta_str = str(study.metadata)
    assert "DOE^JANE" not in meta_str
    assert "MRN-8842190" not in meta_str
    assert "19640512" not in meta_str
    assert "SMITH" not in meta_str
    assert study.metadata["patient_id"].startswith("SUBJ-")
    assert len(study.deid_audit) >= 6

    # Verify calibrated HU anatomy
    vol = study.volume_hu
    assert vol.shape == (64, 128, 128)
    assert vol[0, 0, 0] < -950.0  # background air
    assert -850.0 < vol[32, 62, 42] < -650.0 or vol[32, 62, 42] > -200.0  # lung or nodule region


def test_radiomics_analytical_sphere_accuracy() -> None:
    """Verify IBSI 3D volume, RECIST diameter, and sphericity against an analytical 10mm-radius sphere."""
    nz, ny, nx = 40, 40, 40
    spacing = (1.0, 1.0, 1.0)
    z, y, x = np.ogrid[:nz, :ny, :nx]
    r = np.sqrt((z - 20.0) ** 2 + (y - 20.0) ** 2 + (x - 20.0) ** 2)
    mask = r <= 10.0
    vol = np.where(mask, 50.0, -800.0).astype(np.float32)

    rad = extract_radiomics(vol, mask, spacing)
    sh = rad["shape_3d"]

    expected_vol = (4.0 / 3.0) * np.pi * (10.0**3)  # 4188.79 mm3
    assert abs(sh["volume_mm3"] - expected_vol) / expected_vol < 0.05
    assert 19.0 <= sh["recist_axial_diameter_mm"] <= 21.0
    assert 0.90 <= sh["sphericity"] <= 1.0
    assert abs(rad["first_order"]["mean_hu"] - 50.0) < 0.1


def test_full_api_workflow_and_fhir_r4_bundle() -> None:
    # 1. Health
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    # 2. Generate phantom study
    r = client.post("/api/studies/phantom?seed=42")
    assert r.status_code == 200
    study = r.json()
    sid = study["study_id"]
    seeds = study["default_seeds"]
    assert study["metadata"]["modality"] == "CT"
    assert study["metadata"]["slice_count"] == 64

    # 3. Render Axial, Coronal, and Sagittal MPR slices (both single-slice and 5-slice MIP)
    for plane in ("axial", "coronal", "sagittal"):
        img_resp = client.get(f"/api/studies/{sid}/slice?plane={plane}&index=32&window_width=1500&window_level=-600&mip_slab=5")
        assert img_resp.status_code == 200
        assert img_resp.headers["content-type"] == "image/png"
        assert img_resp.content[:8] == b"\x89PNG\r\n\x1a\n"

    # 4. Probe HU at nodule 1 center
    n1 = seeds[0]
    hu_resp = client.get(f"/api/studies/{sid}/hu?plane=axial&index={n1['z']}&row={n1['y']}&col={n1['x']}")
    assert hu_resp.status_code == 200
    assert hu_resp.json()["z"] == n1["z"]

    # 5. Segment Suspicious Spiculated Nodule (Right Lung)
    seg1 = client.post(
        f"/api/studies/{sid}/segment",
        json={"z": n1["z"], "y": n1["y"], "x": n1["x"], "lower_hu": n1["lower_hu"], "upper_hu": n1["upper_hu"]},
    )
    assert seg1.status_code == 200
    d1 = seg1.json()
    assert d1["radiomics"]["shape_3d"]["recist_axial_diameter_mm"] > 15.0
    assert d1["radiomics"]["risk_assessment"]["category"] in ("High Suspicion", "Indeterminate")
    assert d1["radiomics"]["glcm_3d"]["contrast"] > 0.0

    # 6. Verify HL7 FHIR R4 Bundle endpoint
    fhir_resp = client.get(f"/api/studies/{sid}/fhir")
    assert fhir_resp.status_code == 200
    assert "application/fhir+json" in fhir_resp.headers["content-type"]
    bundle = fhir_resp.json()
    assert bundle["resourceType"] == "Bundle"
    res_types = {e["resource"]["resourceType"] for e in bundle["entry"]}
    assert {"ImagingStudy", "DiagnosticReport", "Observation"} == res_types

    # 7. Segment Benign Calcified Granuloma (Left Lung) & verify lower risk + higher HU
    n2 = seeds[1]
    seg2 = client.post(
        f"/api/studies/{sid}/segment",
        json={"z": n2["z"], "y": n2["y"], "x": n2["x"], "lower_hu": n2["lower_hu"], "upper_hu": n2["upper_hu"]},
    )
    assert seg2.status_code == 200
    d2 = seg2.json()
    assert d2["radiomics"]["first_order"]["mean_hu"] > 140.0
    assert d2["radiomics"]["risk_assessment"]["category"] == "Low Risk / Benign-like"
    assert d2["radiomics"]["risk_assessment"]["score_0_to_100"] < d1["radiomics"]["risk_assessment"]["score_0_to_100"]


def test_dicom_upload_endpoint(tmp_path: Path) -> None:
    paths, _ = generate_ct_phantom_series(tmp_path / "up", seed=11)
    # Upload first 4 slices
    files = [("files", (p.name, p.read_bytes(), "application/dicom")) for p in paths[:4]]
    resp = client.post("/api/studies/upload", files=files)
    assert resp.status_code == 200
    sid = resp.json()["study_id"]
    assert resp.json()["metadata"]["slice_count"] == 4

    # Corrupt / non-DICOM upload should return 400 cleanly, not 500
    bad = client.post("/api/studies/upload", files=[("files", ("bad.zip", b"not-a-zip", "application/zip"))])
    assert bad.status_code == 400

    bad2 = client.post("/api/studies/upload", files=[("files", ("junk.dcm", b"not-dicom", "application/dicom"))])
    assert bad2.status_code == 400

    # Clear mask should also clear latest_analysis, while SQLite history remains queryable
    seg = client.post(f"/api/studies/{sid}/segment", json={"z": 2, "y": 64, "x": 64})
    assert seg.status_code == 200
    hist = client.get(f"/api/studies/{sid}/analyses")
    assert hist.status_code == 200
    assert len(hist.json()["analyses"]) >= 1
    assert client.delete(f"/api/studies/{sid}/mask").status_code == 200
    st = client.get(f"/api/studies/{sid}").json()
    assert st["has_mask"] is False
    assert st["latest_analysis"] is None
    assert client.get(f"/api/studies/{sid}/fhir").status_code == 404


def test_coplanar_lesion_and_malformed_fhir_date() -> None:
    from app.fhir_export import build_fhir_r4_bundle

    # Flat 1-slice disk of > 50 voxels (coplanar in 3D, previously triggered QhullError fallback bug)
    mask = np.zeros((10, 30, 30), dtype=bool)
    y, x = np.ogrid[:30, :30]
    mask[5] = ((y - 15) ** 2 + (x - 15) ** 2) <= 5.0**2
    vol = np.where(mask, 40.0, -800.0).astype(np.float32)

    rad = extract_radiomics(vol, mask, (2.0, 1.0, 1.0))
    assert rad["shape_3d"]["max_3d_diameter_mm"] >= 9.5

    bundle = build_fhir_r4_bundle(
        {"study_id": "s1", "patient_id": "SUBJ-1", "study_date": "UNK"},
        {"seed_zyx": [5, 15, 15]},
        rad,
    )
    img_study = bundle["entry"][0]["resource"]
    assert img_study["started"] == "1900-01-01"


def test_dicom_geometry_normal_sort_dedup_multiseries_and_gaps(tmp_path: Path) -> None:
    import io
    import pydicom
    from pydicom.uid import generate_uid

    paths, _ = generate_ct_phantom_series(tmp_path / "geom", seed=21)
    # Take 5 slices with a missing slice gap (indices 0, 1, 2, 4, 5 -> diffs 2, 2, 4, 2 -> median 2.0, non-uniform)
    # Plus a duplicate of slice 0, plus a 1-slice scout from a different SeriesInstanceUID with different shape
    picked = [paths[5], paths[2], paths[0], paths[0], paths[4], paths[1]]  # scrambled + duplicate
    blobs = [(f"s{i}.dcm", p.read_bytes()) for i, p in enumerate(picked)]

    # Add a 1-slice scout with different SeriesInstanceUID and 64x64 shape
    scout = pydicom.dcmread(paths[0])
    scout.SeriesInstanceUID = generate_uid()
    scout.SOPInstanceUID = generate_uid()
    scout.Rows = 64
    scout.Columns = 64
    scout.PixelData = np.zeros((64, 64), dtype=np.int16).tobytes()
    sbuf = io.BytesIO()
    scout.save_as(sbuf, enforce_file_format=True)
    blobs.append(("scout.dcm", sbuf.getvalue()))

    study = load_dicom_blobs(blobs, study_id="geom-test")
    assert study.volume_hu.shape == (5, 128, 128)  # 6 - 1 duplicate = 5, scout skipped
    assert study.spacing_mm[0] == 2.0  # median dz preserved despite 4mm gap
    geom = study.metadata["geometry"]
    assert geom["slice_normal"] == [0.0, 0.0, 1.0]
    assert geom["uniform_spacing"] is False
    assert any("Multiple DICOM series" in w for w in geom["warnings"])
    assert any("duplicate SOPInstanceUID" in w for w in geom["warnings"])
    assert any("Non-uniform slice spacing" in w for w in geom["warnings"])


def test_ps315_private_tags_burned_in_warning_and_env_salt(tmp_path: Path, monkeypatch) -> None:
    import io
    import pydicom

    paths, _ = generate_ct_phantom_series(tmp_path / "deid", seed=3)
    ds = pydicom.dcmread(paths[0])
    ds.add_new((0x0019, 0x1010), "LO", "VENDOR_SECRET_PHI")
    ds.BurnedInAnnotation = "YES"
    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=True)
    raw = buf.getvalue()

    monkeypatch.setenv("MEDQUANT_DEID_SALT", "salt-alpha")
    s1 = load_dicom_blobs([("a.dcm", raw)], study_id="d1")
    monkeypatch.setenv("MEDQUANT_DEID_SALT", "salt-beta")
    s2 = load_dicom_blobs([("a.dcm", raw)], study_id="d2")

    assert s1.metadata["patient_id"] != s2.metadata["patient_id"]
    keywords = {entry["keyword"] for entry in s1.deid_audit}
    assert "PrivateTags" in keywords
    assert "BurnedInAnnotation" in keywords

    # Missing PatientID tag should still receive a valid SUBJ- pseudonym
    del ds.PatientID
    buf2 = io.BytesIO()
    ds.save_as(buf2, enforce_file_format=True)
    s3 = load_dicom_blobs([("no_pid.dcm", buf2.getvalue())], study_id="d3")
    assert s3.metadata["patient_id"].startswith("SUBJ-")


def test_upload_zip_bomb_and_segment_validation_errors() -> None:
    import io
    import zipfile

    # Construct a tiny ZIP containing a 2 MB all-zero entry (compression ratio >> 50x)
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("bomb.dcm", b"\x00" * (2 * 1024 * 1024))
    resp = client.post("/api/studies/upload", files=[("files", ("bomb.zip", zbuf.getvalue(), "application/zip"))])
    assert resp.status_code == 413

    # Out-of-bounds seed & inverted HU bounds must return 422 cleanly
    st = client.post("/api/studies/phantom?seed=42").json()
    sid = st["study_id"]
    assert client.post(f"/api/studies/{sid}/segment", json={"z": 999, "y": 50, "x": 50}).status_code == 422
    assert (
        client.post(f"/api/studies/{sid}/segment", json={"z": 32, "y": 58, "x": 42, "lower_hu": 200, "upper_hu": 50}).status_code
        == 422
    )
