<div align="center">

<img src="docs/logo.png" alt="MedQuant Logo" width="220" />

# MedQuant

**Quantitative 3D DICOM Multi-Planar Reconstruction, IBSI Radiomics & HL7 FHIR R4 Workstation**

[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React 19](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.8-3178C6?logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![HL7 FHIR R4](https://img.shields.io/badge/HL7%20FHIR-R4-E34F26)](https://hl7.org/fhir/R4/)
[![DICOM PS3.15](https://img.shields.io/badge/DICOM-PS3.15%20De--ID-10B981)](https://www.dicomstandard.org/)

*A full-stack medical imaging and medical informatics MVP combining calibrated volumetric CT analysis, automated 3D lesion segmentation, IBSI-aligned radiomics feature extraction, HIPAA Safe Harbor de-identification, and standards-based clinical reporting.*

</div>

---

## Key Capabilities

- **Calibrated Volumetric DICOM Ingestion & Synthetic 3D CT Phantom**
  - Ingests multi-slice `.dcm` files or `.zip` DICOM archives, anatomically sorts slices along the slice normal (`ImageOrientationPatient` × `ImagePositionPatient`, then `SliceLocation` / `InstanceNumber`), and converts stored pixel intensities to physical Hounsfield Units ($\text{HU} = \text{raw} \times \text{RescaleSlope} + \text{RescaleIntercept}$).
  - Includes a built-in **64-slice 3D thoracic CT DICOM generator** (`2.0 × 1.2 × 1.2 mm` voxel spacing) containing calibrated anatomical compartments (lung parenchyma, mediastinum, cortical spine/ribs, subcutaneous fat) and two contrasting ground-truth pulmonary lesions: a heterogeneous spiculated right-lung nodule and a smooth calcified left-lung granuloma.
- **HIPAA Safe Harbor / DICOM PS3.15 De-Identification**
  - Automatically pseudonymizes `PatientID` (salted SHA-256) and `PatientName`, strips direct PHI attributes (`PatientBirthDate`, `InstitutionName`, `ReferringPhysicianName`, `AccessionNumber`, free-text descriptions, etc.), generalizes `StudyDate` to the year, and remaps `StudyInstanceUID` / `SeriesInstanceUID` / `SOPInstanceUID` while recording a tag-level audit trail.
  - Set the environment variable `MEDQUANT_DEID_SALT` to a secret value to keep pseudonyms stable across restarts. Without it, a random salt is used per process.
- **Interactive 3-Plane MPR Radiology Workstation**
  - Synchronized **Axial, Coronal, and Sagittal** viewports with physical aspect-ratio correction, crosshairs, scroll-wheel slice scrubbing, clinical CT Window/Level presets (*Lung, Soft Tissue, Bone, Mediastinum*), live cursor Hounsfield Unit readout, and a calibrated 2-point physical distance ruler (`mm`).
- **3D Seeded Segmentation & IBSI-Aligned Radiomics**
  - Click-to-seed **3D region growing** in HU space with physical radius bounds and 3D morphological hole-filling (`scipy.ndimage.binary_fill_holes`).
  - Extracts three IBSI-aligned biomarker families:
    - **First-Order Intensity (HU):** Mean, Median, Std, Variance, P10, P90, IQR, Skewness, Kurtosis, Energy, Fixed-Bin-Width Entropy (`25 HU`), and a 20-bin intensity histogram.
    - **3D Shape & Morphometry (mm / mm² / mm³):** Voxel count, Physical Volume ($\text{mm}^3$ and $\text{mL}$), Anisotropic Surface Area (Cauchy/Crofton-corrected), Surface-to-Volume Ratio, 3D Sphericity $\Psi = \frac{\pi^{1/3}(6V)^{2/3}}{A}$, Equivalent Diameter, **RECIST 1.1 Longest Axial Diameter**, 3D Maximum Feret Diameter (via `ConvexHull`), and PCA Elongation & Flatness.
    - **Second-Order 3D Texture (GLCM):** Symmetric 3D Gray-Level Co-occurrence Matrix averaged across all 13 unique 3D directions (26-connectivity) within the ROI — Contrast, Dissimilarity, Homogeneity (IDM), Energy (ASM), Correlation, and Joint Entropy.
  - Transparent research-only risk stratification (Lung-RADS analog) with per-feature attribution.
- **HL7 FHIR R4 Quantitative Reporting**
  - Exports an **HL7 FHIR R4 Bundle** (`application/fhir+json`) containing `ImagingStudy`, `DiagnosticReport` (LOINC `18748-4`), and 7 quantitative `Observation` resources encoded with **LOINC**, **SNOMED CT**, **IBSI**, and **UCUM** units (`mm`, `mm3`, `[hnsf'U]`, `bit`, `1`), backed by SQLite persistence.

---

## System Architecture

<p align="center">
  <img src="docs/architecture/architecture.png" width="100%" alt="MedQuant system overview in three layers. Browser: load a study, MPR viewer, seed click, results, report. FastAPI server: de-identify, rebuild volume, segment lesion, measure, report in FHIR. State: study in memory and SQLite. A privacy boundary follows de-identification." />
</p>

**Figure 1.** System overview. A CT series is (a) de-identified before any pixel is decoded, (b) rebuilt as a volume **V** in Hounsfield units, (c) segmented into a mask **M** from a single click, (d) measured as a feature set **f**, and (e) exported as an HL7 FHIR R4 Bundle. The volume is cached in memory; SQLite stores metadata, the audit trail and results, but no pixels. The CT images show the built-in phantom, not a patient. [PDF](docs/architecture/architecture.pdf) · [LaTeX source](docs/architecture/architecture.tex)

---

## Project Structure

```text
medquant-mvp/
├── backend/
│   ├── app/
│   │   ├── dicom_engine.py      # 3D CT phantom generator, DICOM/ZIP loader, PS3.15 de-ID, MPR PNG renderer
│   │   ├── radiomics_engine.py  # 3D seeded region growing, IBSI First-Order, 3D Shape & 3D GLCM
│   │   ├── fhir_export.py       # HL7 FHIR R4 Bundle builder (ImagingStudy, DiagnosticReport, Observations)
│   │   ├── storage.py           # SQLite persistence for studies, audits, and quantitative reports
│   │   └── main.py              # FastAPI REST endpoints
│   ├── tests/
│   │   └── test_medquant.py     # De-ID, analytical sphere ground-truth, API & FHIR R4 integration tests
│   ├── pyproject.toml
│   ├── requirements.txt         # Runtime only (used by the Docker image)
│   ├── requirements-dev.txt     # Runtime + tests + dataset validation
│   └── constraints.txt          # Exact versions for Docker and CI (Python 3.13)
└── frontend/
    ├── src/
    │   ├── App.tsx              # MPR workstation, Window/Level, ruler, radiomics, FHIR & audit UI
    │   ├── api.ts               # Typed API client
    │   ├── types.ts             # TypeScript interfaces
    │   └── styles.css           # Dark clinical PACS workstation styling
    ├── vite.config.ts
    └── package.json
```

---

## Quick Start

### Prerequisites
- **Python 3.11+** (tested on Python 3.13) and `pip` or [`uv`](https://docs.astral.sh/uv/)
- **Node.js 20+** and `npm`

### 1. Start the Backend (Port 8000)

```bash
cd backend
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Interactive OpenAPI docs will be available at `http://127.0.0.1:8000/docs`.

Optional settings, as environment variables:

| Variable | Default | Effect |
| :--- | :--- | :--- |
| `MEDQUANT_UPLOADS` | `on` | Any other value turns uploads off. Use `off` for a public demo: the app has no login. |
| `MEDQUANT_CACHE_MB` | `1024` | Memory limit for loaded volumes. The phantom needs 4 MB per visitor. |
| `MEDQUANT_DEID_SALT` | random | Secret that keeps pseudonyms stable across restarts. |

### 2. Start the Frontend (Port 5173)

```bash
cd frontend
npm install
npm run dev
```

Open **`http://127.0.0.1:5173`** in your browser. The app automatically generates and loads the 64-slice 3D thoracic CT phantom, applies HIPAA PS3.15 de-identification, and segments the primary right-lung nodule.

---

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service health check and clinical Window/Level presets |
| `POST` | `/api/studies/phantom?seed=42` | Generate, de-identify, and load a 64-slice 3D thoracic CT DICOM study |
| `POST` | `/api/studies/upload` | Upload `.dcm` slices or a `.zip` DICOM archive |
| `GET` | `/api/studies/{study_id}/slice` | Render MPR slice PNG (`plane`, `index`, `window_width`, `window_level`, `show_mask`) |
| `GET` | `/api/studies/{study_id}/hu` | Calibrated Hounsfield Unit & 3D `(z, y, x)` probe for a viewport pixel (`mip_slab` > 1: brightest voxel of the slab) |
| `POST` | `/api/studies/{study_id}/segment` | Run 3D seeded region growing, extract IBSI radiomics, and generate FHIR R4 Bundle |
| `GET` | `/api/studies/{study_id}/fhir` | Retrieve the latest HL7 FHIR R4 JSON Bundle (`application/fhir+json`) |
| `DELETE` | `/api/studies/{study_id}/mask` | Clear the active 3D segmentation mask overlay |

---

## Testing & Verification

Run the automated backend scientific & integration test suite:

```bash
cd backend
pip install -r requirements-dev.txt
pytest -v
```

On Python 3.13, add `-c constraints.txt` to install the exact versions that Docker and GitHub Actions use. Every push runs these tests, the frontend build and a Docker build ([`ci.yml`](.github/workflows/ci.yml)). On `main`, the tested image is then published as `ghcr.io/yasssssssserrr/medquant-mvp:<commit>`.

Tests verify:
1. **DICOM PS3.15 De-Identification:** Confirms all mock PHI (`PatientName`, `PatientID`, `PatientBirthDate`, `ReferringPhysicianName`) is redacted/pseudonymized and logged.
2. **Analytical 3D Ground-Truth Accuracy:** Validates 3D volume (<5% error), RECIST axial diameter, and sphericity against an analytical 10 mm sphere.
3. **End-to-End Clinical Differentiation & FHIR R4:** Confirms the heterogeneous spiculated right-lung nodule vs. smooth calcified left-lung granuloma yield distinct morphometry, HU attenuation, GLCM texture, risk stratification, and a valid 9-resource HL7 FHIR R4 Bundle.
4. **DICOM Upload Pipeline:** Validates multi-slice `.dcm` multipart upload ingestion.

Build the frontend production bundle with strict TypeScript checking:

```bash
cd frontend
npm run build
```

### Real-World Dataset Validation (LIDC-IDRI, LUNA16, NSCLC-Radiomics, Synthea)
MedQuant includes a separate real-world validation pipeline (`backend/validation/`) with quantitative metrics (Dice, IoU, volume error, 3D localization error, radiomics reference comparison, DICOM ingestion checks, and HL7 FHIR R4 schema validation) and JSON/CSV benchmark reporting. See **[docs/VALIDATION.md](docs/VALIDATION.md)** for dataset acquisition, licensing, preprocessing assumptions, and CLI commands.

---

## Disclaimer

> **Research Use Only:** MedQuant is an academic/research prototype developed to demonstrate quantitative medical imaging, IBSI radiomics, and HL7 FHIR R4 interoperability. It is **not** a certified medical device (FDA/CE) and must **not** be used for clinical diagnosis or patient care.
