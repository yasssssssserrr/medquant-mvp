"""HL7 FHIR R4 quantitative imaging report exporter (ImagingStudy + DiagnosticReport + Observations)."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

# Relative references such as "Patient/x" only resolve in a Bundle when fullUrl is "<base>/<type>/<id>"
FULL_URL_BASE = "https://medquant.example/fhir"


def build_fhir_r4_bundle(
    study_meta: dict[str, Any],
    seg_info: dict[str, Any],
    radiomics: dict[str, Any],
) -> dict[str, Any]:
    """Build a standards-aligned HL7 FHIR R4 Bundle for quantitative radiomics findings."""
    now_iso = datetime.now(timezone.utc).isoformat()
    patient_ref = f"Patient/{study_meta['patient_id']}"
    imaging_study_id = f"img-{study_meta['study_id']}"
    report_id = f"rep-{uuid.uuid4().hex[:12]}"

    fo = radiomics["first_order"]
    sh = radiomics["shape_3d"]
    gl = radiomics["glcm_3d"]
    risk = radiomics["risk_assessment"]

    raw_date = str(study_meta.get("study_date", ""))[:4]
    # De-identification keeps only the year; an unknown date is left out
    started = {"started": raw_date} if raw_date.isdigit() and len(raw_date) == 4 else {}

    imaging_study = {
        "resourceType": "ImagingStudy",
        "id": imaging_study_id,
        "status": "available",
        "identifier": [
            {
                "system": "urn:dicom:uid",
                "value": f"urn:oid:{study_meta.get('study_instance_uid', '')}",
            }
        ],
        "subject": {"reference": patient_ref, "display": study_meta["patient_id"]},
        **started,
        "numberOfSeries": 1,
        "numberOfInstances": study_meta.get("slice_count", 0),
        "description": study_meta.get("study_description", "Quantitative CT Study"),
        "series": [
            {
                "uid": study_meta.get("series_instance_uid", ""),
                "number": 1,
                "modality": {
                    "system": "http://dicom.nema.org/resources/ontology/DCM",
                    "code": study_meta.get("modality", "CT"),
                },
                "description": study_meta.get("series_description", "CT series"),
                "numberOfInstances": study_meta.get("slice_count", 0),
            }
        ],
    }

    obs_specs = [
        (
            "recist-axial-diam",
            "http://loinc.org",
            "33728-7",
            "Size.maximum dimension in Tumor (RECIST 1.1 Axial)",
            sh["recist_axial_diameter_mm"],
            "mm",
            "mm",
        ),
        (
            "lesion-volume-mm3",
            "http://snomed.info/sct",
            "118565006",
            "Lesion 3D Volume",
            sh["volume_mm3"],
            "mm3",
            "mm3",
        ),
        (
            "mean-attenuation-hu",
            "http://dicom.nema.org/resources/ontology/DCM",
            "112031",
            "Mean Attenuation (Hounsfield Units)",
            fo["mean_hu"],
            "HU",
            "[hnsf'U]",
        ),
        (
            "sphericity-ibsi",
            "https://ibsi.readthedocs.io/en/latest/",
            "QCFX",
            "IBSI 3D Sphericity",
            sh["sphericity"],
            "1",
            "1",
        ),
        (
            "entropy-ibsi",
            "https://ibsi.readthedocs.io/en/latest/",
            "TLU2",
            "IBSI First-Order Intensity Entropy",
            fo["entropy_bits"],
            "bit",
            "bit",
        ),
        (
            "glcm-contrast-ibsi",
            "https://ibsi.readthedocs.io/en/latest/",
            "ACUI",
            "IBSI 3D GLCM Contrast",
            gl["contrast"],
            "1",
            "1",
        ),
        (
            "glcm-homogeneity-ibsi",
            "https://ibsi.readthedocs.io/en/latest/",
            "WF0Z",
            "IBSI 3D GLCM Homogeneity (IDM)",
            gl["homogeneity"],
            "1",
            "1",
        ),
    ]

    observations: list[dict[str, Any]] = []
    obs_refs: list[dict[str, str]] = []

    for slug, system, code, display, val, unit, ucum in obs_specs:
        obs_id = f"obs-{slug}-{uuid.uuid4().hex[:8]}"
        obs_refs.append({"reference": f"Observation/{obs_id}", "display": display})
        observations.append(
            {
                "resourceType": "Observation",
                "id": obs_id,
                "status": "preliminary",
                "category": [
                    {
                        "coding": [
                            {
                                "system": "http://terminology.hl7.org/CodeSystem/observation-category",
                                "code": "imaging",
                                "display": "Imaging",
                            }
                        ]
                    }
                ],
                "code": {"coding": [{"system": system, "code": code, "display": display}], "text": display},
                "subject": {"reference": patient_ref},
                "effectiveDateTime": now_iso,
                "valueQuantity": {
                    "value": val,
                    "unit": unit,
                    "system": "http://unitsofmeasure.org",
                    "code": ucum,
                },
                "derivedFrom": [{"reference": f"ImagingStudy/{imaging_study_id}"}],
            }
        )

    diagnostic_report = {
        "resourceType": "DiagnosticReport",
        "id": report_id,
        "status": "preliminary",
        "category": [
            {
                "coding": [
                    {
                        "system": "http://terminology.hl7.org/CodeSystem/v2-0074",
                        "code": "RAD",
                        "display": "Radiology",
                    }
                ]
            }
        ],
        "code": {
            "coding": [
                {
                    "system": "http://loinc.org",
                    "code": "18748-4",
                    "display": "Diagnostic imaging study",
                }
            ],
            "text": "Quantitative 3D CT Radiomics Report (Research)",
        },
        "subject": {"reference": patient_ref},
        "effectiveDateTime": now_iso,
        "issued": now_iso,
        "imagingStudy": [{"reference": f"ImagingStudy/{imaging_study_id}"}],
        "result": obs_refs,
        "conclusion": (
            f"3D ROI segmented at seed ZYX={seg_info['seed_zyx']} ({sh['voxel_count']} voxels, "
            f"volume {sh['volume_ml']} mL, RECIST axial {sh['recist_axial_diameter_mm']} mm, "
            f"mean {fo['mean_hu']} HU, sphericity {sh['sphericity']}). "
            + ("ROI reached the search radius, so its size is a lower limit. " if seg_info.get("hit_radius_cap") else "")
            + f"Research stratification: {risk['category']} ({risk['lung_rads_analog']}, score {risk['score_0_to_100']}/100). "
            f"{risk['disclaimer']}"
        ),
    }

    entries = [
        {"fullUrl": f"{FULL_URL_BASE}/{res['resourceType']}/{res['id']}", "resource": res}
        for res in (imaging_study, diagnostic_report, *observations)
    ]

    return {
        "resourceType": "Bundle",
        "id": f"bundle-{uuid.uuid4().hex[:12]}",
        "type": "collection",
        "timestamp": now_iso,
        "meta": {"profile": ["http://hl7.org/fhir/StructureDefinition/Bundle"]},
        "entry": entries,
    }
