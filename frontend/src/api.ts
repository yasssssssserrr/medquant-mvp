import type { AnalysisResult, HuProbe, Plane, StudyResponse } from "./types";

const API_BASE = "/api";

async function jsonOrThrow<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const body = (await res.json()) as { detail?: string };
      if (body.detail) msg = body.detail;
    } catch {
      // keep default status
    }
    throw new Error(msg);
  }
  return (await res.json()) as T;
}

export async function uploadsEnabled(): Promise<boolean> {
  const res = await fetch(`${API_BASE}/health`);
  return (await jsonOrThrow<{ uploads_enabled: boolean }>(res)).uploads_enabled;
}

export async function createPhantomStudy(seed = 42): Promise<StudyResponse> {
  const res = await fetch(`${API_BASE}/studies/phantom?seed=${seed}`, { method: "POST" });
  return jsonOrThrow<StudyResponse>(res);
}

export async function uploadDicomFiles(files: FileList | File[]): Promise<StudyResponse> {
  const form = new FormData();
  Array.from(files).forEach((f) => form.append("files", f));
  const res = await fetch(`${API_BASE}/studies/upload`, { method: "POST", body: form });
  return jsonOrThrow<StudyResponse>(res);
}

export function sliceImageUrl(
  studyId: string,
  plane: Plane,
  index: number,
  windowWidth: number,
  windowLevel: number,
  showMask: boolean,
  overlayAlpha: number,
  maskVersion: number,
  mipSlab = 1,
): string {
  const params = new URLSearchParams({
    plane,
    index: String(index),
    window_width: String(windowWidth),
    window_level: String(windowLevel),
    show_mask: String(showMask),
    overlay_alpha: String(overlayAlpha),
    mip_slab: String(mipSlab),
    v: String(maskVersion),
  });
  return `${API_BASE}/studies/${encodeURIComponent(studyId)}/slice?${params.toString()}`;
}

export async function probeHu(
  studyId: string,
  plane: Plane,
  index: number,
  row: number,
  col: number,
  mipSlab: number,
): Promise<HuProbe> {
  const params = new URLSearchParams({
    plane,
    index: String(index),
    row: String(row),
    col: String(col),
    mip_slab: String(mipSlab),
  });
  const res = await fetch(`${API_BASE}/studies/${encodeURIComponent(studyId)}/hu?${params.toString()}`);
  return jsonOrThrow<HuProbe>(res);
}

export async function segmentLesion(
  studyId: string,
  payload: {
    z: number;
    y: number;
    x: number;
    lower_hu?: number | null;
    upper_hu?: number | null;
    max_radius_mm?: number;
  },
): Promise<AnalysisResult> {
  const res = await fetch(`${API_BASE}/studies/${encodeURIComponent(studyId)}/segment`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return jsonOrThrow<AnalysisResult>(res);
}

export async function clearMask(studyId: string): Promise<void> {
  const res = await fetch(`${API_BASE}/studies/${encodeURIComponent(studyId)}/mask`, { method: "DELETE" });
  await jsonOrThrow(res);
}

export async function listStudyAnalyses(studyId: string): Promise<AnalysisResult[]> {
  const res = await fetch(`${API_BASE}/studies/${encodeURIComponent(studyId)}/analyses`);
  const data = await jsonOrThrow<{ study_id: string; analyses: AnalysisResult[] }>(res);
  return data.analyses;
}
