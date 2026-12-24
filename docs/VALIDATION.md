# MedQuant Real-World Medical Dataset Validation Guide

This guide documents how to validate **MedQuant** against publicly available clinical and synthetic healthcare datasets using the reusable `backend/validation/` pipeline—completely separated from synthetic CT phantom unit tests (`backend/tests/test_medquant.py`).

> **Data Governance Rule:** Never commit medical imaging datasets to GitHub. Always store downloaded datasets in an **external directory** outside this repository (e.g., `D:/datasets/` or `~/medquant-datasets/`).

---

## 1. Supported Public Datasets & Licensing

| Dataset | Format | Validation Scope | License / Terms | Source |
| :--- | :--- | :--- | :--- | :--- |
| **LIDC-IDRI** *(Priority 1)* | DICOM CT (`.dcm`) + XML annotations | DICOM ingestion, PS3.15 de-ID, HU calibration, 3D reconstruction, XML nodule segmentation (Dice/IoU), localization, radiomics, FHIR R4 | CC BY 3.0 (TCIA citation required) | [TCIA LIDC-IDRI](https://www.cancerimagingarchive.net/collection/lidc-idri/) |
| **LUNA16** | MetaImage (`.mhd`/`.raw`) + `annotations.csv` | 3D image processing, world-to-voxel nodule localization, volume error, radiomics *(not a DICOM test)* | CC BY 4.0 | [LUNA16 Challenge](https://luna16.grand-challenge.org/) |
| **NSCLC-Radiomics** | DICOM CT + DICOM-SEG / NIfTI / MHD tumor masks | Real tumor masks, 3D shape, first-order HU, 3D GLCM texture, radiomics reproducibility & reference comparison | CC BY-NC 3.0 (Non-commercial, TCIA citation required) | [TCIA NSCLC-Radiomics](https://www.cancerimagingarchive.net/collection/nsclc-radiomics/) |
| **Synthea** | HL7 FHIR R4 Bundle (`.json`) | FHIR R4 `Patient`, `ImagingStudy`, `DiagnosticReport`, and `Observation` schema & referential integrity | Apache 2.0 | [Synthea GitHub](https://github.com/synthetichealth/synthea) |

---

## 2. Dataset Acquisition (Small Subset First: 3–5 Patients)

Install the validation dependencies first: `pip install -r backend/requirements-dev.txt`.

### A. LIDC-IDRI (TCIA NBIA API or NBIA Data Retriever)
MedQuant includes an explicit, opt-in TCIA NBIA subset downloader capped at `<= 5` patients (never runs automatically):

```bash
cd backend
# Downloads 3 compact CT series to an EXTERNAL directory and validates them:
python -m validation.runner --dataset lidc --download --data-dir /external/lidc --out-dir /external/reports/lidc --max-patients 3
```

To include radiologist XML nodule contours, download the official LIDC-IDRI XML annotations archive from TCIA and place each patient's `.xml` file inside its corresponding patient directory under `/external/lidc/<PatientID>/`.

### B. LUNA16
Download a single subset archive (e.g., `subset0.zip`, ~10% of the cohort) and `annotations.csv` from Zenodo / LUNA16 Grand Challenge into `/external/luna16/`, then run:

```bash
python -m validation.runner --dataset luna16 --data-dir /external/luna16 --out-dir /external/reports/luna16 --max-patients 5
```

### C. NSCLC-Radiomics
Download 3–5 patients (CT series + `SEG` segmentation series) via the TCIA NBIA Data Retriever into `/external/nsclc/<PatientID>/`, then run:

```bash
python -m validation.runner --dataset nsclc --data-dir /external/nsclc --out-dir /external/reports/nsclc --max-patients 5
```

### D. Synthea
Download sample HL7 FHIR R4 JSON bundles from [Synthea Sample Data](https://synthea.mitre.org/downloads) (or generate 5 patients via Synthea CLI) into `/external/synthea/`, then run:

```bash
python -m validation.runner --dataset synthea --data-dir /external/synthea --out-dir /external/reports/synthea --max-patients 5
```

---

## 3. Format Conversions & Preprocessing Assumptions

1. **DICOM Ingestion & HU Calibration (`app/dicom_engine.py`):**
   - Slices are sorted by `ImagePositionPatient` along the slice normal from `ImageOrientationPatient` (fallback: `SliceLocation`, then `InstanceNumber`). Only the largest series is used, without duplicate slices.
   - Raw pixels are converted to `float32` Hounsfield Units via `HU = raw * RescaleSlope + RescaleIntercept`.
   - Slice spacing `dz` is the median distance between slices along the normal, falling back to `SliceThickness`.
   - HIPAA Safe Harbor / DICOM PS3.15 de-identification runs in-memory on every ingested series before analysis.
2. **LIDC-IDRI XML Contour Rasterization (`validation/datasets.py`):**
   - XML namespaces (e.g., `http://www.nih.gov`) are normalized by local tag name.
   - Only `<inclusion>TRUE</inclusion>` ROIs with `>= 3` `<edgeMap>` vertices are rasterized onto `(ny, nx)` slice grids via `PIL.ImageDraw.polygon`.
   - Each ROI is matched to its CT slice by exact `imageSOP_UID` first, falling back to nearest `imageZposition` within `5.0 mm`.
3. **LUNA16 MetaImage & World Coordinates (`validation/datasets.py`):**
   - `.mhd`/`.raw` volumes are loaded via `SimpleITK.ReadImage` (preserving `Origin`, `Spacing`, and `Direction`).
   - `annotations.csv` world coordinates `(coordX, coordY, coordZ)` are transformed via `TransformPhysicalPointToContinuousIndex` to voxel `(z, y, x)`.
   - Reference spherical volume is approximated as $V_{\text{ref}} = \frac{4}{3}\pi (d/2)^3$ from `diameter_mm`.
   - `is_dicom` is explicitly marked `False` so LUNA16 is never conflated with DICOM ingestion validation.
4. **NSCLC-Radiomics Mask Decoding (`validation/datasets.py`):**
   - Supports multi-frame **DICOM-SEG** (`Modality == "SEG"`), mapping frames via `PerFrameFunctionalGroupsSequence` (`ReferencedSOPInstanceUID` or `PlanePositionSequence.ImagePositionPatient[2]`), as well as `.nii`, `.nii.gz`, `.mhd`, `.nrrd`, and `.npy` masks.
5. **Independent Radiomics Reference (`validation/metrics.py`):**
   - Automatically uses **PyRadiomics** (`RadiomicsFeatureExtractor`, `binWidth=25.0`) when installed (recommended on Python 3.9–3.11).
   - On Python 3.13 (where `pyradiomics==3.1.0` fails C-extension compilation from sdist), automatically falls back to an independent **SimpleITK C++ ITK** reference (`LabelIntensityStatisticsImageFilter` + `LabelShapeStatisticsImageFilter`), reporting `"reference_backend": "simpleitk_itk"` in every report.

---

## 4. Quantitative Validation Metrics & Report Outputs

Every run produces two structured artifacts in `--out-dir`:
- `validation_report.json` — Full nested per-patient, per-nodule metrics, DICOM checks, feature-by-feature radiomics comparisons, and FHIR R4 validation results.
- `validation_summary.csv` — Flat tabular benchmark summary ready for spreadsheet or notebook analysis.

| Component | Implemented Metrics |
| :--- | :--- |
| **Segmentation** | Dice Similarity Coefficient (DSC), Intersection over Union (IoU / Jaccard) |
| **Volume** | Absolute error ($\text{mm}^3$), Relative error (%) |
| **Nodule Localization** | 3D physical Euclidean distance ($\text{mm}$) between centroids |
| **Radiomics** | Feature-by-feature absolute/relative error and the largest relative error vs. PyRadiomics / SimpleITK ITK |
| **DICOM Ingestion** | Metadata consistency, monotonic slice ordering, positive voxel spacing, HU calibration range, PS3.15 PHI removal |
| **HL7 FHIR R4** | Bundle structure, required fields (`ImagingStudy`, `DiagnosticReport`, `Observation`), UCUM units, ISO-8601 dates, and intra-bundle referential integrity |

---

## 5. Automated Testing Separation

- **Synthetic App & API Tests:** `backend/tests/test_medquant.py` — tests synthetic phantom generation, API endpoints, upload validation, and analytical sphere geometry.
- **Dataset Validation Pipeline Tests:** `backend/tests/test_validation_pipeline.py` — tests quantitative metrics, LIDC-IDRI XML + DICOM workflow, LUNA16 `.mhd/.raw` + CSV workflow, NSCLC DICOM-SEG workflow, and Synthea FHIR R4 integration + report generation.

Run both suites:
```bash
cd backend
pytest -v
```

---

## 6. Validated Capabilities & Known Limitations

### Validated Capabilities
- End-to-end DICOM CT ingestion, anatomical slice sorting, HU calibration (including real clinical scanner circular-FOV padding `-2048 HU` and extended metal HU ranges), and PS3.15 de-identification on both synthetic and real TCIA LIDC-IDRI CT series.
- Multi-format ground-truth ingestion: LIDC-IDRI XML contours with **50% multi-reader consensus clustering**, LUNA16 MetaImage `.mhd/.raw` + `annotations.csv`, NSCLC-Radiomics DICOM-SEG / NIfTI masks, and Synthea FHIR R4 Patient Bundles.
- Cross-implementation radiomics agreement (every compared First-Order and 3D Shape feature within 5% of the SimpleITK C++ ITK reference filters on the test fixtures) and deterministic reproducibility (`rad1 == rad2`).
- HL7 FHIR R4 Bundle generation and referential integrity with real Synthea `Patient` records.

### Live External Dataset Benchmark Snapshot

| Dataset | Cases Evaluated | Key Verified Results |
| :--- | :---: | :--- |
| **LIDC-IDRI (TCIA NBIA Live)** | 3 (`LIDC-IDRI-0078`, `0957`, `0983`; 87/65/90 slices) | **3/3 passed** DICOM ingestion, monotonic Z-ordering, positive voxel spacing, PS3.15 de-ID, and robust HU calibration (exposed & fixed `-2048 HU` scanner FOV padding and `+8155 HU` metal artifact bounds). |
| **Synthea (FHIR R4 Sample Live)** | 3 (`24`, `34`, `37` clinical conditions) | **3/3 passed** HL7 FHIR R4 schema & referential integrity (`Patient` + `ImagingStudy` + `DiagnosticReport` + `7× Observation`, `0` errors). |

### Known Limitations
- **PyRadiomics on Python 3.13:** `pyradiomics==3.1.0` does not build cleanly on Python 3.13; use a Python 3.10/3.11 environment to run PyRadiomics GLCM/sphericity cross-checks alongside the built-in SimpleITK ITK reference.
- **DICOM RTSTRUCT:** NSCLC-Radiomics patients stored with `RTSTRUCT` contours (rather than `DICOM-SEG` or NIfTI) require conversion to DICOM-SEG or NIfTI before running `load_nsclc_case`.
- **Single-Frame 2D DICOM Only:** MedQuant's `load_dicom_blobs` currently expects single-frame 2D grayscale CT slices (`arr.ndim == 2`); enhanced multi-frame CT DICOMs are rejected with HTTP 400.
