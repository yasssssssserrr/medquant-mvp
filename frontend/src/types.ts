export type Plane = "axial" | "coronal" | "sagittal";

export interface DeidAuditEntry {
  tag: string;
  keyword: string;
  action: string;
}

export interface DefaultSeed {
  label: string;
  z: number;
  y: number;
  x: number;
  lower_hu: number;
  upper_hu: number;
}

export interface StudyMetadata {
  study_id: string;
  patient_id: string;
  patient_sex: string;
  modality: string;
  study_date: string;
  study_instance_uid: string;
  series_instance_uid: string;
  deidentification_method: string;
  shape: [number, number, number]; // [Z, Y, X]
  spacing_mm: [number, number, number]; // [dz, dy, dx]
  hu_range: [number, number];
  slice_count: number;
  geometry?: {
    origin_mm: [number, number, number];
    slice_normal: [number, number, number];
    // Patient side at each viewport edge; null when the DICOM files do not say
    orientation: Record<Plane, { top: string; bottom: string; left: string; right: string }> | null;
    uniform_spacing: boolean;
    slice_spacing_std_mm: number;
    gantry_tilt_deg: number;
    warnings: string[];
  };
}

export interface StudyResponse {
  study_id: string;
  metadata: StudyMetadata;
  deid_audit: DeidAuditEntry[];
  default_seeds: DefaultSeed[];
  has_mask?: boolean;
  latest_analysis?: AnalysisResult | null;
}

export interface HistogramBin {
  bin_start: number;
  bin_end: number;
  count: number;
}

export interface RadiomicsResult {
  first_order: {
    mean_hu: number;
    median_hu: number;
    std_hu: number;
    variance_hu: number;
    min_hu: number;
    max_hu: number;
    p10_hu: number;
    p90_hu: number;
    iqr_hu: number;
    skewness: number;
    kurtosis: number;
    energy: number;
    entropy_bits: number;
    histogram: HistogramBin[];
  };
  shape_3d: {
    voxel_count: number;
    volume_mm3: number;
    volume_ml: number;
    surface_area_mm2: number;
    surface_to_volume_ratio: number;
    sphericity: number;
    equivalent_diameter_mm: number;
    recist_axial_diameter_mm: number;
    max_3d_diameter_mm: number;
    elongation: number;
    flatness: number;
  };
  glcm_3d: {
    contrast: number;
    dissimilarity: number;
    homogeneity: number;
    energy: number;
    correlation: number;
    joint_entropy: number;
    gray_levels: number;
    bin_width_hu: number;
  };
  risk_assessment: {
    score_0_to_100: number;
    category: string;
    lung_rads_analog: string;
    rationale: string[];
    disclaimer: string;
  };
}

export interface AnalysisResult {
  analysis_id: string;
  study_id: string;
  segmentation: {
    seed_zyx: [number, number, number];
    seed_hu: number;
    lower_hu: number;
    upper_hu: number;
    voxel_count: number;
    hit_radius_cap?: boolean; // missing in analyses saved by older versions
    centroid_zyx: [number, number, number];
    bbox_min_zyx: [number, number, number];
    bbox_max_zyx: [number, number, number];
  };
  radiomics: RadiomicsResult;
  fhir_bundle: Record<string, unknown>;
}

export interface HuProbe {
  z: number;
  y: number;
  x: number;
  hu: number;
  in_mask: boolean;
}
