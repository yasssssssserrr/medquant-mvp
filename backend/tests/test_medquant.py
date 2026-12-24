"""End-to-end scientific and API tests for MedQuant."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import subprocess
import sys
import warnings
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pydicom
import pytest
from fastapi.testclient import TestClient
from pydicom.encaps import encapsulate
from pydicom.uid import JPEGLosslessSV1, RLELossless

from app import dicom_engine, main
from app.dicom_engine import _pseudo_hash, generate_ct_phantom_series, load_dicom_blobs, pseudo_uid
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
    assert "started" not in img_study  # an unknown date is left out, not invented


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


def _edited(path: Path, edit) -> bytes:
    """Return the DICOM file at path as bytes after applying edit(ds)."""
    ds = pydicom.dcmread(path)
    edit(ds)
    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=True)
    return buf.getvalue()


def _set(**tags):
    return lambda ds: [setattr(ds, k, v) for k, v in tags.items()]


def _upload(name: str, data: bytes):
    return client.post("/api/studies/upload", files=[("files", (name, data, "application/octet-stream"))])


def _load_phantom(seed: int = 42) -> dict:
    return client.post(f"/api/studies/phantom?seed={seed}").json()


@pytest.fixture(scope="module")
def ct_paths(tmp_path_factory) -> list[Path]:
    return generate_ct_phantom_series(tmp_path_factory.mktemp("ct"), seed=1)[0]


def test_monochrome1_does_not_change_hounsfield_units(ct_paths) -> None:
    raw = [(p.name, p.read_bytes()) for p in ct_paths[30:33]]
    mono1 = [(p.name, _edited(p, _set(PhotometricInterpretation="MONOCHROME1"))) for p in ct_paths[30:33]]
    np.testing.assert_array_equal(load_dicom_blobs(mono1, "b").volume_hu, load_dicom_blobs(raw, "a").volume_hu)


def test_free_text_descriptions_do_not_leave_the_app(ct_paths) -> None:
    edit = _set(StudyDescription="CT JANE DOE", SeriesDescription="JANE DOE 1964")
    study = load_dicom_blobs([("a.dcm", _edited(ct_paths[0], edit))], "desc")
    assert "JANE" not in str(study.metadata)
    assert {"StudyDescription", "SeriesDescription"} <= {e["keyword"] for e in study.deid_audit}


def test_pseudonyms_depend_on_a_secret_salt(monkeypatch) -> None:
    monkeypatch.delenv("MEDQUANT_DEID_SALT", raising=False)
    public_default = hashlib.sha256(b"medquant-ps315-dev:MRN-1").hexdigest()[:10].upper()
    assert _pseudo_hash("MRN-1") != public_default
    assert pseudo_uid("1.2.3") == pseudo_uid("1.2.3")
    unsalted = pseudo_uid("1.2.3")
    monkeypatch.setenv("MEDQUANT_DEID_SALT", "other")
    assert pseudo_uid("1.2.3") != unsalted


def test_side_letters_follow_the_patient_orientation(ct_paths) -> None:
    def geometry(edit):
        return load_dicom_blobs([(p.name, _edited(p, edit)) for p in ct_paths[:3]], "o").metadata["geometry"]

    supine = geometry(_set())["orientation"]
    assert supine["axial"] == {"left": "R", "right": "L", "top": "A", "bottom": "P"}
    assert supine["coronal"] == {"left": "R", "right": "L", "top": "S", "bottom": "I"}
    assert supine["sagittal"] == {"left": "A", "right": "P", "top": "S", "bottom": "I"}

    prone = geometry(_set(ImageOrientationPatient=[-1, 0, 0, 0, -1, 0]))["orientation"]
    assert prone["axial"] == {"left": "L", "right": "R", "top": "P", "bottom": "A"}

    # Row to the left, column to the front: the slice normal points to the feet
    head_down = geometry(_set(ImageOrientationPatient=[1, 0, 0, 0, -1, 0]))["orientation"]
    assert head_down["coronal"] == {"left": "R", "right": "L", "top": "I", "bottom": "S"}

    unknown = geometry(lambda ds: ds.__delitem__("ImageOrientationPatient"))
    assert unknown["orientation"] is None
    assert any("ImageOrientationPatient" in w for w in unknown["warnings"])


def test_missing_pixel_spacing_is_reported(ct_paths) -> None:
    for edit in (lambda ds: ds.__delitem__("PixelSpacing"), _set(PixelSpacing=None)):
        study = load_dicom_blobs([("a.dcm", _edited(ct_paths[0], edit))], "sp")
        assert any("PixelSpacing" in w for w in study.metadata["geometry"]["warnings"])


def _zip(*members: bytes, name: str = "a.dcm") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf, warnings.catch_warnings():
        warnings.simplefilter("ignore")  # duplicate names are intended
        for data in members:
            zf.writestr(name, data)
    return buf.getvalue()


def test_unreadable_uploads_are_client_errors(ct_paths) -> None:
    plain = _zip(ct_paths[0].read_bytes())
    encrypted = bytearray(plain)
    encrypted[6] |= 1
    encrypted[plain.find(b"PK\x01\x02") + 8] |= 1
    corrupt = bytearray(plain)
    corrupt[2000] ^= 0xFF

    def jpeg_lossless(ds):
        ds.file_meta.TransferSyntaxUID = JPEGLosslessSV1
        ds.PixelData = encapsulate([b"\xff\xd8\xff\xd9"])
        ds["PixelData"].is_undefined_length = True

    assert _upload("a.zip", bytes(encrypted)).status_code == 400
    assert _upload("a.zip", bytes(corrupt)).status_code == 400
    assert _upload("a.dcm", _edited(ct_paths[0], jpeg_lossless)).status_code == 400


def test_upload_limit_counts_decoded_pixels_and_request_size(ct_paths) -> None:
    def rle_bomb(ds):  # 4.5 MB file that decodes to 288 MB
        n = 12000
        segment = b"\x81\x00" * (n * n // 128)
        header = np.array([2, 64, 64 + len(segment)] + [0] * 13, dtype="<u4").tobytes()
        ds.Rows = ds.Columns = n
        ds.file_meta.TransferSyntaxUID = RLELossless
        ds.PixelData = encapsulate([header + segment + segment])
        ds["PixelData"].is_undefined_length = True

    assert _upload("bomb.dcm", _edited(ct_paths[0], rle_bomb)).status_code == 413
    huge = client.post("/api/studies/upload", content=b"x", headers={"content-length": str(10**12)})
    assert huge.status_code == 413
    unknown_size = client.post("/api/studies/upload", content=iter([b"x"]))  # sent as chunks, without a length
    assert unknown_size.status_code == 411


def test_upload_limit_counts_one_bit_images_at_full_size(ct_paths, monkeypatch) -> None:
    def one_bit(ds):  # 32 KB file, but each pixel needs 4 bytes once loaded
        ds.Rows = ds.Columns = 512
        ds.BitsAllocated = ds.BitsStored = 1
        ds.HighBit = ds.PixelRepresentation = 0
        ds.PixelData = b"\x00" * (512 * 512 // 8)

    monkeypatch.setattr(dicom_engine, "MAX_UPLOAD_BYTES", 256 * 1024)
    with pytest.raises(ValueError, match="exceeds"):
        load_dicom_blobs([("a.dcm", _edited(ct_paths[0], one_bit))], "bit")


def test_zip_members_with_the_same_name_are_all_read(ct_paths) -> None:
    resp = _upload("a.zip", _zip(*(p.read_bytes() for p in ct_paths[:3])))
    assert resp.json()["metadata"]["slice_count"] == 3


def test_upload_does_not_block_the_event_loop(ct_paths, monkeypatch) -> None:
    on_event_loop = []

    def fake_load(blobs, study_id):
        try:
            asyncio.get_running_loop()
            on_event_loop.append(True)
        except RuntimeError:
            on_event_loop.append(False)
        raise ValueError("stop here")

    monkeypatch.setattr(main, "load_dicom_blobs", fake_load)
    _upload("a.dcm", ct_paths[0].read_bytes())
    assert on_event_loop == [False]


def test_visitors_do_not_share_a_phantom() -> None:
    with ThreadPoolExecutor(4) as pool:
        studies = list(pool.map(lambda _: _load_phantom(), range(4)))
    assert [s["metadata"]["slice_count"] for s in studies] == [64] * 4
    assert len({s["study_id"] for s in studies}) == 4

    a, b = studies[0]["study_id"], studies[1]["study_id"]
    first, second = studies[0]["default_seeds"]
    for sid, seed in ((a, first), (b, second)):
        body = {k: seed[k] for k in ("z", "y", "x", "lower_hu", "upper_hu")}
        assert client.post(f"/api/studies/{sid}/segment", json=body).status_code == 200
    probe = f"hu?index={first['z']}&row={first['y']}&col={first['x']}"
    assert client.get(f"/api/studies/{a}/{probe}").json()["in_mask"] is True
    assert client.get(f"/api/studies/{b}/{probe}").json()["in_mask"] is False


def test_cache_evicts_the_least_recently_used_study(monkeypatch) -> None:
    active, idle = _load_phantom(1)["study_id"], _load_phantom(2)["study_id"]
    monkeypatch.setattr(main, "MAX_CACHED_BYTES", 2 * 64 * 128 * 128 * 4)  # room for two phantoms
    assert client.get(f"/api/studies/{active}/slice").status_code == 200
    _load_phantom(3)
    assert client.get(f"/api/studies/{active}/slice").status_code == 200
    assert client.get(f"/api/studies/{idle}/slice").status_code == 404


def test_other_people_cannot_find_or_read_uploads(ct_paths) -> None:
    resp = client.post(
        "/api/studies/upload",
        files=[("files", ("a.dcm", ct_paths[0].read_bytes(), "application/dicom"))],
        headers={"Origin": "https://evil.example"},
    )
    assert "access-control-allow-origin" not in resp.headers
    assert len(resp.json()["study_id"]) == len("dicom-") + 32
    assert client.get("/api/studies").status_code == 404


def _run_app(code: str, **settings: str) -> list[str]:
    """Run code against an app started with these MEDQUANT_ settings, and return the printed words."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("MEDQUANT_")} | settings
    code = "from fastapi.testclient import TestClient\nfrom app import main\nc = TestClient(main.app)\n" + code
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout.split()


def test_uploads_can_be_turned_off() -> None:
    code = """
for path in ("upload", "upload%0A"):  # routes also match with a trailing line break
    print(c.post(f"/api/studies/{path}", files={"files": b"x"}).status_code)
print(c.get("/api/health").json()["uploads_enabled"], c.post("/api/studies/phantom").status_code)
"""
    assert _run_app(code) == ["400", "400", "True", "200"]
    assert _run_app(code, MEDQUANT_UPLOADS="off") == ["405", "405", "False", "200"]
    assert _run_app(code, MEDQUANT_UPLOADS="flase") == ["405", "405", "False", "200"]  # a typo must not open uploads


def test_cache_limit_comes_from_the_environment() -> None:
    assert _run_app("print(main.MAX_CACHED_BYTES)") == [str(1024**3)]
    assert _run_app("print(main.MAX_CACHED_BYTES)", MEDQUANT_CACHE_MB="256") == [str(256 * 1024**2)]


def test_probe_in_mip_mode_returns_the_voxel_that_is_shown() -> None:
    study = _load_phantom()
    lesion = study["default_seeds"][0]
    url = f"/api/studies/{study['study_id']}/hu?index={lesion['z'] + 7}&row={lesion['y']}&col={lesion['x']}"
    assert client.get(url).json()["hu"] < -600  # lung on the single slice
    hit = client.get(f"{url}&mip_slab=11").json()
    assert hit["hu"] > -100 and hit["z"] < lesion["z"] + 7


def test_roi_cut_off_by_the_search_radius_is_flagged() -> None:
    sid = _load_phantom()["study_id"]

    def segment(**body):
        return client.post(f"/api/studies/{sid}/segment", json=body).json()

    lesion = segment(z=32, y=58, x=42, lower_hu=-250, upper_hu=250)
    assert lesion["segmentation"]["hit_radius_cap"] is False
    heart = segment(z=34, y=57, x=69)
    assert heart["segmentation"]["hit_radius_cap"] is True
    assert "lower limit" in heart["fhir_bundle"]["entry"][1]["resource"]["conclusion"]


def test_fhir_bundle_follows_r4_rules() -> None:
    study = _load_phantom()
    s = study["default_seeds"][0]
    seg = client.post(f"/api/studies/{study['study_id']}/segment", json={"z": s["z"], "y": s["y"], "x": s["x"]})
    bundle = seg.json()["fhir_bundle"]
    assert "total" not in bundle  # invariant bdl-1: only for searchset and history
    for entry in bundle["entry"]:
        res = entry["resource"]
        assert entry["fullUrl"].endswith(f"/{res['resourceType']}/{res['id']}")  # relative references resolve
    imaging = bundle["entry"][0]["resource"]
    assert imaging["started"] == "2026"  # only the year is known after de-identification
    assert '""' not in json.dumps(bundle)  # FHIR forbids empty strings
    codes = {e["resource"]["code"]["coding"][0]["code"] for e in bundle["entry"][2:]}
    assert "WF0Z" in codes and "IB1Z" not in codes  # IBSI: inverse difference moment, not inverse difference
