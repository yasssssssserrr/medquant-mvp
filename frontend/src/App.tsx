import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  Check,
  Copy,
  Crosshair,
  Download,
  FileCode2,
  Layers,
  Loader2,
  Ruler,
  ShieldCheck,
  Sparkles,
  Trash2,
  Upload,
} from "lucide-react";
import {
  clearMask,
  createPhantomStudy,
  listStudyAnalyses,
  probeHu,
  segmentLesion,
  sliceImageUrl,
  uploadDicomFiles,
  uploadsEnabled,
} from "./api";
import type { AnalysisResult, DefaultSeed, HistogramBin, HuProbe, Plane, StudyResponse } from "./types";

const PRESETS: Record<string, { label: string; w: number; l: number }> = {
  lung: { label: "Lung", w: 1500, l: -600 },
  soft_tissue: { label: "Soft Tissue", w: 400, l: 40 },
  bone: { label: "Bone", w: 1800, l: 400 },
  mediastinum: { label: "Mediastinum", w: 350, l: 50 },
};

interface RulerState {
  plane: Plane;
  sliceIndex: number;
  p1: { r: number; c: number; xPct: number; yPct: number } | null;
  p2: { r: number; c: number; xPct: number; yPct: number } | null;
  distMm: number | null;
}

type Voxel = Pick<HuProbe, "z" | "y" | "x">;

function HistogramChart({ bins }: { bins: HistogramBin[] }) {
  if (!bins.length) return null;
  const maxCount = Math.max(...bins.map((b) => b.count), 1);
  const minHu = bins[0].bin_start;
  const maxHu = bins[bins.length - 1].bin_end;

  return (
    <div>
      <svg viewBox="0 0 320 96" style={{ width: "100%", height: 96, display: "block" }}>
        {bins.map((b, i) => {
          const barW = 320 / bins.length;
          const h = (b.count / maxCount) * 76;
          return (
            <g key={i}>
              <rect
                x={i * barW + 1}
                y={82 - h}
                width={Math.max(barW - 2, 2)}
                height={h}
                rx={1.5}
                fill="#22d3ee"
                fillOpacity={0.78}
              >
                <title>{`${b.bin_start} to ${b.bin_end} HU: ${b.count} voxels`}</title>
              </rect>
            </g>
          );
        })}
        <line x1={0} y1={82} x2={320} y2={82} stroke="#1e2d44" strokeWidth={1} />
        <text x={2} y={94} fill="#8ea1b8" fontSize={9} fontFamily="monospace">
          {minHu} HU
        </text>
        <text x={318} y={94} textAnchor="end" fill="#8ea1b8" fontSize={9} fontFamily="monospace">
          {maxHu} HU
        </text>
      </svg>
    </div>
  );
}

export function App() {
  const [study, setStudy] = useState<StudyResponse | null>(null);
  const [analysis, setAnalysis] = useState<AnalysisResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [segmenting, setSegmenting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [slices, setSlices] = useState<{ axial: number; coronal: number; sagittal: number }>({
    axial: 32,
    coronal: 64,
    sagittal: 64,
  });
  const [winWidth, setWinWidth] = useState(1500);
  const [winLevel, setWinLevel] = useState(-600);
  const [mipSlab, setMipSlab] = useState(1);
  const [showMask, setShowMask] = useState(true);
  const [overlayAlpha, setOverlayAlpha] = useState(0.4);
  const [maskVersion, setMaskVersion] = useState(0);
  const [history, setHistory] = useState<AnalysisResult[]>([]);

  const [tool, setTool] = useState<"seed" | "ruler">("seed");
  const [lowerHu, setLowerHu] = useState<string>("");
  const [upperHu, setUpperHu] = useState<string>("");
  const [probe, setProbe] = useState<HuProbe | null>(null);
  const [ruler, setRuler] = useState<RulerState>({ plane: "axial", sliceIndex: 32, p1: null, p2: null, distMm: null });
  const [rightTab, setRightTab] = useState<"radiomics" | "fhir" | "audit">("radiomics");
  const [copiedFhir, setCopiedFhir] = useState(false);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [canUpload, setCanUpload] = useState(false);
  const probeTimerRef = useRef<number | null>(null);
  const activeStudyIdRef = useRef<string | null>(null);

  useEffect(() => {
    activeStudyIdRef.current = study?.study_id ?? null;
    return () => {
      if (probeTimerRef.current) window.clearTimeout(probeTimerRef.current);
    };
  }, [study?.study_id]);

  // Radiologist keyboard shortcuts (ArrowUp/Down for axial slices, 1-4 W/L presets, M mask, S/R tool)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA") return;
      if (!study) return;
      const nz = study.metadata.shape[0];
      if (e.key === "ArrowUp" || e.key === "k") {
        e.preventDefault();
        setSlices((prev) => ({ ...prev, axial: Math.min(prev.axial + 1, nz - 1) }));
      } else if (e.key === "ArrowDown" || e.key === "j") {
        e.preventDefault();
        setSlices((prev) => ({ ...prev, axial: Math.max(prev.axial - 1, 0) }));
      } else if (e.key === "m" || e.key === "M") {
        setShowMask((v) => !v);
      } else if (e.key === "s" || e.key === "S") {
        setTool("seed");
      } else if (e.key === "r" || e.key === "R") {
        setTool("ruler");
      } else if (["1", "2", "3", "4"].includes(e.key)) {
        const preset = Object.values(PRESETS)[Number(e.key) - 1];
        if (preset) {
          setWinWidth(preset.w);
          setWinLevel(preset.l);
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [study]);

  const initStudyState = useCallback((data: StudyResponse) => {
    setStudy(data);
    setAnalysis(data.latest_analysis ?? null);
    setHistory([]);
    setError(null);
    setProbe(null);
    setMipSlab(1);
    // HU limits belong to the previous study's lesion
    setLowerHu("");
    setUpperHu("");
    const [nz, ny, nx] = data.metadata.shape;
    setRuler({ plane: "axial", sliceIndex: Math.floor(nz / 2), p1: null, p2: null, distMm: null });
    setSlices({
      axial: Math.floor(nz / 2),
      coronal: Math.floor(ny / 2),
      sagittal: Math.floor(nx / 2),
    });
    setMaskVersion((v) => v + 1);
  }, []);

  const handleLoadPhantom = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await createPhantomStudy(42);
      initStudyState(data);
      // Automatically run 3D segmentation on the primary lung nodule for immediate PhD-grade demo readiness
      if (data.default_seeds.length > 0) {
        const s0 = data.default_seeds[0];
        setSlices({ axial: s0.z, coronal: s0.y, sagittal: s0.x });
        const seg = await segmentLesion(data.study_id, {
          z: s0.z,
          y: s0.y,
          x: s0.x,
          lower_hu: s0.lower_hu,
          upper_hu: s0.upper_hu,
        });
        setAnalysis(seg);
        setMaskVersion((v) => v + 1);
        void listStudyAnalyses(data.study_id).then(setHistory).catch(() => {});
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load phantom study");
    } finally {
      setLoading(false);
    }
  }, [initStudyState]);

  const autoLoadedRef = useRef(false);
  useEffect(() => {
    if (autoLoadedRef.current) return; // StrictMode runs effects twice in dev, which would load two studies
    autoLoadedRef.current = true;
    void handleLoadPhantom();
  }, [handleLoadPhantom]);

  useEffect(() => {
    // No answer keeps the button hidden; the phantom load reports an unreachable server
    uploadsEnabled().then(setCanUpload).catch(() => {});
  }, []);

  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    if (!e.target.files?.length) return;
    setLoading(true);
    setError(null);
    try {
      const data = await uploadDicomFiles(e.target.files);
      initStudyState(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "DICOM upload failed");
    } finally {
      setLoading(false);
      e.target.value = "";
    }
  };

  const runSeed = async (target: Voxel | Promise<Voxel>, lo?: number | null, hi?: number | null) => {
    // One at a time: a late answer must not land on a newer lesion or study
    if (!study || loading || segmenting) return;
    let parsedLo: number | null = lo ?? null;
    let parsedHi: number | null = hi ?? null;
    if (lo === undefined && lowerHu.trim()) {
      const n = Number(lowerHu);
      if (!Number.isFinite(n)) {
        setError("Min HU must be a valid number.");
        return;
      }
      parsedLo = n;
    }
    if (hi === undefined && upperHu.trim()) {
      const n = Number(upperHu);
      if (!Number.isFinite(n)) {
        setError("Max HU must be a valid number.");
        return;
      }
      parsedHi = n;
    }
    if (parsedLo !== null && parsedHi !== null && parsedLo > parsedHi) {
      setError("Min HU cannot be greater than Max HU.");
      return;
    }

    setSegmenting(true);
    setError(null);
    try {
      const { z, y, x } = await target;
      const res = await segmentLesion(study.study_id, {
        z,
        y,
        x,
        lower_hu: parsedLo,
        upper_hu: parsedHi,
      });
      setAnalysis(res);
      setShowMask(true);
      setMaskVersion((v) => v + 1);
      setSlices({ axial: z, coronal: y, sagittal: x });
      void listStudyAnalyses(study.study_id).then(setHistory).catch(() => {});
    } catch (err) {
      setError(err instanceof Error ? err.message : "Segmentation failed");
    } finally {
      setSegmenting(false);
    }
  };

  const handlePresetSeed = (s: DefaultSeed) => {
    setLowerHu(String(s.lower_hu));
    setUpperHu(String(s.upper_hu));
    void runSeed(s, s.lower_hu, s.upper_hu);
  };

  const handleClearMask = async () => {
    if (!study) return;
    try {
      await clearMask(study.study_id);
      setAnalysis(null);
      setMaskVersion((v) => v + 1);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not clear mask");
    }
  };

  const downloadFhir = () => {
    if (!analysis) return;
    const blob = new Blob([JSON.stringify(analysis.fhir_bundle, null, 2)], {
      type: "application/fhir+json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `medquant-fhir-r4-${analysis.study_id}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const exportHistoryCsv = () => {
    if (!history.length) return;
    const header = "analysis_id,seed_zyx,recist_mm,volume_ml,mean_hu,sphericity,glcm_contrast,risk_category,risk_score";
    const lines = history.map((h) =>
      [
        h.analysis_id,
        `"${h.segmentation.seed_zyx.join(",")}"`,
        h.radiomics.shape_3d.recist_axial_diameter_mm,
        h.radiomics.shape_3d.volume_ml,
        h.radiomics.first_order.mean_hu,
        h.radiomics.shape_3d.sphericity,
        h.radiomics.glcm_3d.contrast,
        `"${h.radiomics.risk_assessment.category}"`,
        h.radiomics.risk_assessment.score_0_to_100,
      ].join(","),
    );
    const blob = new Blob([[header, ...lines].join("\n")], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `medquant-lesions-${study?.study_id ?? "study"}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const copyFhir = async () => {
    if (!analysis) return;
    try {
      await navigator.clipboard.writeText(JSON.stringify(analysis.fhir_bundle, null, 2));
      setCopiedFhir(true);
      window.setTimeout(() => setCopiedFhir(false), 1800);
    } catch {
      // clipboard blocked in non-HTTPS context
    }
  };

  const mapPointerToPixel = (
    e: React.MouseEvent<HTMLImageElement>,
    plane: Plane,
  ): { row: number; col: number; xPct: number; yPct: number } | null => {
    if (!study) return null;
    const rect = e.currentTarget.getBoundingClientRect();
    const xPct = Math.min(Math.max((e.clientX - rect.left) / rect.width, 0), 0.9999);
    const yPct = Math.min(Math.max((e.clientY - rect.top) / rect.height, 0), 0.9999);
    const [nz, ny, nx] = study.metadata.shape;
    const rows = plane === "axial" ? ny : nz;
    const cols = plane === "sagittal" ? ny : nx;
    return { row: Math.floor(yPct * rows), col: Math.floor(xPct * cols), xPct, yPct };
  };

  const handleViewportClick = (e: React.MouseEvent<HTMLImageElement>, plane: Plane) => {
    if (!study) return;
    const pt = mapPointerToPixel(e, plane);
    if (!pt) return;

    if (tool === "seed") {
      // The server finds the voxel: in MIP mode the visible one can lie on another slice
      void runSeed(probeHu(study.study_id, plane, slices[plane], pt.row, pt.col, mipSlab));
      return;
    }

    // Physical calibrated 2-point ruler tool (mm), locked to the active slice
    const [dz, dy, dx] = study.metadata.spacing_mm;
    const rowSpacing = plane === "axial" ? dy : dz;
    const colSpacing = plane === "sagittal" ? dy : dx;
    const curSlice = slices[plane];

    if (!ruler.p1 || ruler.p2 || ruler.plane !== plane || ruler.sliceIndex !== curSlice) {
      setRuler({
        plane,
        sliceIndex: curSlice,
        p1: { r: pt.row, c: pt.col, xPct: pt.xPct, yPct: pt.yPct },
        p2: null,
        distMm: null,
      });
    } else {
      const dr = (pt.row - ruler.p1.r) * rowSpacing;
      const dc = (pt.col - ruler.p1.c) * colSpacing;
      const distMm = Math.round(Math.hypot(dr, dc) * 100) / 100;
      setRuler({
        plane,
        sliceIndex: curSlice,
        p1: ruler.p1,
        p2: { r: pt.row, c: pt.col, xPct: pt.xPct, yPct: pt.yPct },
        distMm,
      });
    }
  };

  const handleViewportMove = (e: React.MouseEvent<HTMLImageElement>, plane: Plane) => {
    if (!study) return;
    const pt = mapPointerToPixel(e, plane);
    if (!pt) return;
    if (probeTimerRef.current) window.clearTimeout(probeTimerRef.current);
    const sid = study.study_id;
    const idx = slices[plane];
    probeTimerRef.current = window.setTimeout(() => {
      void probeHu(sid, plane, idx, pt.row, pt.col, mipSlab)
        .then((res) => {
          if (activeStudyIdRef.current === sid) setProbe(res);
        })
        .catch(() => {});
    }, 35);
  };

  const handleWheel = (e: React.WheelEvent, plane: Plane) => {
    if (!study) return;
    const [nz, ny, nx] = study.metadata.shape;
    const maxIdx = plane === "axial" ? nz - 1 : plane === "coronal" ? ny - 1 : nx - 1;
    const delta = e.deltaY > 0 ? 1 : -1;
    setSlices((prev) => ({
      ...prev,
      [plane]: Math.min(Math.max(prev[plane] + delta, 0), maxIdx),
    }));
  };

  const renderViewport = (plane: Plane, title: string, primary = false) => {
    if (!study) return null;
    const [nz, ny, nx] = study.metadata.shape;
    const [dz, dy, dx] = study.metadata.spacing_mm;
    const maxIdx = plane === "axial" ? nz - 1 : plane === "coronal" ? ny - 1 : nx - 1;
    const idx = slices[plane];

    // Physical aspect ratio (width / height) so coronal & sagittal aren't squashed
    const physW = plane === "sagittal" ? ny * dy : nx * dx;
    const physH = plane === "axial" ? ny * dy : nz * dz;
    const ar = physW / physH;

    // Crosshair fractions centered on voxel
    const cxPct = plane === "sagittal" ? ((slices.coronal + 0.5) / ny) * 100 : ((slices.sagittal + 0.5) / nx) * 100;
    const cyPct = plane === "axial" ? ((slices.coronal + 0.5) / ny) * 100 : ((nz - 1 - slices.axial + 0.5) / nz) * 100;

    const url = sliceImageUrl(
      study.study_id,
      plane,
      idx,
      winWidth,
      winLevel,
      showMask,
      overlayAlpha,
      maskVersion,
      mipSlab,
    );
    const orient = study.metadata.geometry?.orientation?.[plane];
    const showRulerOnSlice = ruler.plane === plane && ruler.sliceIndex === idx;

    return (
      <div className={`viewport-card ${primary ? "primary" : ""}`} onWheel={(e) => handleWheel(e, plane)}>
        <div className="viewport-header">
          <span style={{ color: "#22d3ee", fontWeight: 700 }}>
            {title}
            {mipSlab > 1 ? ` · MIP(${mipSlab})` : ""}
          </span>
          <span>
            Slice {idx + 1} / {maxIdx + 1}
          </span>
        </div>
        <div className="viewport-canvas-wrap">
          {orient && (
            <>
              <span className="orient-label orient-top">{orient.top}</span>
              <span className="orient-label orient-bottom">{orient.bottom}</span>
              <span className="orient-label orient-left">{orient.left}</span>
              <span className="orient-label orient-right">{orient.right}</span>
            </>
          )}
          <div className="viewport-img-box" style={{ "--ar": ar } as React.CSSProperties}>
            <img
              src={url}
              alt={`${plane} slice ${idx}`}
              className="viewport-img"
              draggable={false}
              onClick={(e) => handleViewportClick(e, plane)}
              onMouseMove={(e) => handleViewportMove(e, plane)}
            />
            <svg className="viewport-overlay" viewBox="0 0 100 100" preserveAspectRatio="none">
              <line x1={cxPct} y1={0} x2={cxPct} y2={100} stroke="#22d3ee" strokeOpacity={0.35} strokeWidth={0.4} />
              <line x1={0} y1={cyPct} x2={100} y2={cyPct} stroke="#22d3ee" strokeOpacity={0.35} strokeWidth={0.4} />
              {showRulerOnSlice && ruler.p1 && (
                <circle cx={ruler.p1.xPct * 100} cy={ruler.p1.yPct * 100} r={1.2} fill="#fbbf24" />
              )}
              {showRulerOnSlice && ruler.p1 && ruler.p2 && (
                <>
                  <line
                    x1={ruler.p1.xPct * 100}
                    y1={ruler.p1.yPct * 100}
                    x2={ruler.p2.xPct * 100}
                    y2={ruler.p2.yPct * 100}
                    stroke="#fbbf24"
                    strokeWidth={0.7}
                  />
                  <circle cx={ruler.p2.xPct * 100} cy={ruler.p2.yPct * 100} r={1.2} fill="#fbbf24" />
                  {ruler.distMm !== null && (
                    <text
                      x={((ruler.p1.xPct + ruler.p2.xPct) / 2) * 100}
                      y={Math.max(((ruler.p1.yPct + ruler.p2.yPct) / 2) * 100 - 2.2, 5)}
                      fill="#fbbf24"
                      fontSize={3.6}
                      fontFamily="monospace"
                      fontWeight={700}
                      textAnchor="middle"
                    >
                      {ruler.distMm} mm
                    </text>
                  )}
                </>
              )}
            </svg>
          </div>
        </div>
        <div className="viewport-footer">
          <input
            type="range"
            aria-label={`${title} slice slider`}
            min={0}
            max={maxIdx}
            value={idx}
            onChange={(e) => setSlices((prev) => ({ ...prev, [plane]: Number(e.target.value) }))}
          />
        </div>
      </div>
    );
  };

  const riskBadgeClass =
    analysis?.radiomics.risk_assessment.category === "High Suspicion"
      ? "badge-rose"
      : analysis?.radiomics.risk_assessment.category === "Indeterminate"
        ? "badge-amber"
        : "badge-green";

  const riskBarColor =
    analysis?.radiomics.risk_assessment.category === "High Suspicion"
      ? "#f43f5e"
      : analysis?.radiomics.risk_assessment.category === "Indeterminate"
        ? "#f59e0b"
        : "#10b981";

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <img
            src="/logo.png"
            alt="MedQuant Logo"
            width={34}
            height={34}
            style={{ borderRadius: 8, objectFit: "cover", border: "1px solid var(--color-border-strong)" }}
          />
          <div>
            <div className="brand-title">MedQuant Workstation</div>
            <div className="brand-sub">3D DICOM MPR · IBSI Quantitative Radiomics · HL7 FHIR R4</div>
          </div>
        </div>

        <div className="topbar-actions">
          {study && (
            <span className="badge badge-cyan">
              {study.metadata.modality} · {study.metadata.shape.join("×")} ·{" "}
              {study.metadata.spacing_mm.join("×")} mm
            </span>
          )}
          <button className="btn btn-primary" onClick={() => void handleLoadPhantom()} disabled={loading || segmenting}>
            <Sparkles size={14} />
            {loading ? "Loading..." : "Load 3D CT Phantom"}
          </button>
          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept=".dcm,.zip,application/dicom,application/zip"
            style={{ display: "none" }}
            onChange={handleUpload}
          />
          {canUpload && (
            <button className="btn" onClick={() => fileInputRef.current?.click()} disabled={loading || segmenting}>
              <Upload size={14} />
              Upload DICOM / ZIP
            </button>
          )}
        </div>
      </header>

      <div className="workspace">
        {/* LEFT SIDEBAR: Study metadata, Window/Level, Segmentation Controls */}
        <aside className="sidebar">
          {study && (
            <div className="card">
              <div className="card-title">
                <span>Study Metadata</span>
                <span className="badge badge-green">
                  <ShieldCheck size={11} /> PS3.15
                </span>
              </div>
              <div className="kv-list">
                <div className="kv-row">
                  <span className="kv-label">Subject ID</span>
                  <span className="kv-val">{study.metadata.patient_id}</span>
                </div>
                <div className="kv-row">
                  <span className="kv-label">Modality</span>
                  <span className="kv-val">{study.metadata.modality}</span>
                </div>
                <div className="kv-row">
                  <span className="kv-label">Slices</span>
                  <span className="kv-val">{study.metadata.slice_count}</span>
                </div>
                <div className="kv-row">
                  <span className="kv-label">Spacing (mm)</span>
                  <span className="kv-val">{study.metadata.spacing_mm.join(" / ")}</span>
                </div>
                <div className="kv-row">
                  <span className="kv-label">HU Range</span>
                  <span className="kv-val">
                    {study.metadata.hu_range[0]} to {study.metadata.hu_range[1]}
                  </span>
                </div>
              </div>
              {study.metadata.geometry?.warnings && study.metadata.geometry.warnings.length > 0 && (
                <div className="error-banner" style={{ marginTop: 8, fontSize: 11 }} role="status">
                  {study.metadata.geometry.warnings.join(" ")}
                </div>
              )}
            </div>
          )}

          <div className="card">
            <div className="card-title">
              <span>Window / Level (HU)</span>
              <span style={{ fontFamily: "var(--mono)", color: "#22d3ee" }}>
                W:{winWidth} L:{winLevel}
              </span>
            </div>
            <div className="preset-grid">
              {Object.entries(PRESETS).map(([key, p]) => (
                <button
                  key={key}
                  className={`btn ${winWidth === p.w && winLevel === p.l ? "btn-active" : ""}`}
                  onClick={() => {
                    setWinWidth(p.w);
                    setWinLevel(p.l);
                  }}
                >
                  {p.label}
                </button>
              ))}
            </div>
            <div className="slider-row">
              <label>
                <span>Window Width</span>
                <span>{winWidth} HU</span>
              </label>
              <input
                type="range"
                min={50}
                max={3000}
                step={10}
                value={winWidth}
                onChange={(e) => setWinWidth(Number(e.target.value))}
              />
            </div>
            <div className="slider-row">
              <label>
                <span>Window Level</span>
                <span>{winLevel} HU</span>
              </label>
              <input
                type="range"
                min={-1000}
                max={1000}
                step={10}
                value={winLevel}
                onChange={(e) => setWinLevel(Number(e.target.value))}
              />
            </div>
            <div style={{ marginTop: 8 }}>
              <div className="card-title" style={{ marginBottom: 6 }}>
                <span>Projection Mode</span>
                <span style={{ fontFamily: "var(--font-mono)", color: "#22d3ee" }}>
                  {mipSlab === 1 ? "Single Slice" : `${mipSlab}-Slice MIP`}
                </span>
              </div>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 6 }}>
                {[1, 5, 11].map((slab) => (
                  <button
                    key={slab}
                    className={`btn ${mipSlab === slab ? "btn-active" : ""}`}
                    aria-pressed={mipSlab === slab}
                    onClick={() => setMipSlab(slab)}
                  >
                    {slab === 1 ? "Slice" : `MIP ${slab}`}
                  </button>
                ))}
              </div>
            </div>
          </div>

          <div className="card">
            <div className="card-title">
              <span>Interactive Tools</span>
              {segmenting && <Loader2 size={13} className="spin" color="#22d3ee" aria-label="Segmenting" />}
            </div>
            <div className="preset-grid">
              <button
                className={`btn ${tool === "seed" ? "btn-active" : ""}`}
                aria-pressed={tool === "seed"}
                onClick={() => setTool("seed")}
              >
                <Crosshair size={13} /> 3D Seed ROI
              </button>
              <button
                className={`btn ${tool === "ruler" ? "btn-active" : ""}`}
                aria-pressed={tool === "ruler"}
                onClick={() => setTool("ruler")}
              >
                <Ruler size={13} /> Ruler (mm)
              </button>
            </div>

            {study && study.default_seeds.length > 0 && (
              <div style={{ marginTop: 8 }}>
                <div className="card-title">Phantom Target Lesions</div>
                {study.default_seeds.map((s, i) => (
                  <button
                    key={i}
                    className="btn seed-btn"
                    onClick={() => handlePresetSeed(s)}
                    disabled={segmenting}
                  >
                    <span>{s.label}</span>
                    <Crosshair size={12} />
                  </button>
                ))}
              </div>
            )}

            <div className="input-row">
              <div>
                <div className="kv-label" style={{ fontSize: 10.5 }}>
                  Min HU (opt)
                </div>
                <input
                  className="num-input"
                  placeholder="auto"
                  value={lowerHu}
                  onChange={(e) => setLowerHu(e.target.value)}
                />
              </div>
              <div>
                <div className="kv-label" style={{ fontSize: 10.5 }}>
                  Max HU (opt)
                </div>
                <input
                  className="num-input"
                  placeholder="auto"
                  value={upperHu}
                  onChange={(e) => setUpperHu(e.target.value)}
                />
              </div>
            </div>

            <div className="slider-row" style={{ marginTop: 10 }}>
              <label>
                <span>Mask Overlay Opacity</span>
                <span>{overlayAlpha === 0 ? "Contour only" : `${Math.round(overlayAlpha * 100)}%`}</span>
              </label>
              <input
                type="range"
                min={0}
                max={0.85}
                step={0.05}
                value={overlayAlpha}
                onChange={(e) => setOverlayAlpha(Number(e.target.value))}
              />
            </div>

            <div style={{ display: "flex", gap: 6, marginTop: 4 }}>
              <button className={`btn ${showMask ? "btn-active" : ""}`} onClick={() => setShowMask((v) => !v)}>
                <Layers size={13} /> {showMask ? "Mask On" : "Mask Off"}
              </button>
              <button className="btn" onClick={() => void handleClearMask()} disabled={!analysis}>
                <Trash2 size={13} /> Clear
              </button>
            </div>
          </div>
        </aside>

        {/* CENTER STAGE: Synchronized 3-Plane MPR Viewports */}
        <main className="mpr-stage">
          {error && (
            <div className="error-banner" role="alert" aria-live="polite">
              {error}
            </div>
          )}
          <div className="mpr-hud">
            <span>
              Mode:{" "}
              <strong>{tool === "seed" ? "Click lesion to run 3D Region Growing" : "Click 2 points to measure (mm)"}</strong>
            </span>
            <span>
              {probe ? (
                <>
                  Voxel ({probe.z}, {probe.y}, {probe.x}) · <strong>{probe.hu} HU</strong>
                  {probe.in_mask ? " · [IN ROI]" : ""}
                </>
              ) : (
                "Hover viewport for calibrated HU readout"
              )}
            </span>
            {ruler.distMm !== null && (
              <span>
                Ruler ({ruler.plane}): <strong style={{ color: "#fbbf24" }}>{ruler.distMm} mm</strong>
              </span>
            )}
          </div>

          {study ? (
            <>
              <div className="mpr-grid">
                {renderViewport("axial", "AXIAL (Z)", true)}
                {renderViewport("coronal", "CORONAL (Y)")}
                {renderViewport("sagittal", "SAGITTAL (X)")}
              </div>
              <div className="shortcut-strip" aria-label="Keyboard shortcuts">
                <span>
                  <span className="kbd">↑</span>
                  <span className="kbd">↓</span> Axial Slice · <span className="kbd">1-4</span> W/L Presets
                </span>
                <span>
                  <span className="kbd">S</span> Seed · <span className="kbd">R</span> Ruler ·{" "}
                  <span className="kbd">M</span> Toggle Mask
                </span>
              </div>
            </>
          ) : (
            <div className="empty-state">
              <Activity size={36} color="#22d3ee" />
              <div>Load the 3D Thoracic CT Phantom{canUpload && " or upload a DICOM series"} to begin.</div>
            </div>
          )}
        </main>

        {/* RIGHT INSPECTOR: IBSI Radiomics, HL7 FHIR R4 Bundle, HIPAA Audit */}
        <aside className="inspector">
          <div className="tabs" role="tablist" aria-label="Inspector sections">
            <button
              role="tab"
              aria-selected={rightTab === "radiomics"}
              className={`tab-btn ${rightTab === "radiomics" ? "active" : ""}`}
              onClick={() => setRightTab("radiomics")}
            >
              IBSI Radiomics
            </button>
            <button
              role="tab"
              aria-selected={rightTab === "fhir"}
              className={`tab-btn ${rightTab === "fhir" ? "active" : ""}`}
              onClick={() => setRightTab("fhir")}
            >
              HL7 FHIR R4
            </button>
            <button
              role="tab"
              aria-selected={rightTab === "audit"}
              className={`tab-btn ${rightTab === "audit" ? "active" : ""}`}
              onClick={() => setRightTab("audit")}
            >
              HIPAA Audit
            </button>
          </div>

          {rightTab === "radiomics" &&
            (analysis ? (
              <>
                <div className="risk-box">
                  <div className="card-title" style={{ marginBottom: 4 }}>
                    <span>Research Stratification</span>
                    <span className={`badge ${riskBadgeClass}`}>
                      {analysis.radiomics.risk_assessment.category}
                    </span>
                  </div>
                  <div style={{ fontSize: 12, fontWeight: 600 }}>
                    {analysis.radiomics.risk_assessment.lung_rads_analog} · Score{" "}
                    {analysis.radiomics.risk_assessment.score_0_to_100}/100
                  </div>
                  <div className="risk-bar-bg">
                    <div
                      className="risk-bar-fill"
                      style={{
                        width: `${analysis.radiomics.risk_assessment.score_0_to_100}%`,
                        background: riskBarColor,
                      }}
                    />
                  </div>
                  <ul className="rationale-list">
                    {analysis.radiomics.risk_assessment.rationale.map((r, i) => (
                      <li key={i}>{r}</li>
                    ))}
                  </ul>
                  <div className="disclaimer">{analysis.radiomics.risk_assessment.disclaimer}</div>
                </div>

                {analysis.segmentation.hit_radius_cap && (
                  <div className="error-banner" role="status">
                    The region reached the search radius. The real structure may be larger, so these sizes are a lower
                    limit.
                  </div>
                )}

                <div className="kpi-grid">
                  <div className="kpi">
                    <div className="kpi-label">RECIST 1.1 Axial</div>
                    <div className="kpi-value">
                      {analysis.radiomics.shape_3d.recist_axial_diameter_mm} mm
                    </div>
                  </div>
                  <div className="kpi">
                    <div className="kpi-label">3D Volume</div>
                    <div className="kpi-value">{analysis.radiomics.shape_3d.volume_ml} mL</div>
                  </div>
                  <div className="kpi">
                    <div className="kpi-label">Mean Attenuation</div>
                    <div className="kpi-value">{analysis.radiomics.first_order.mean_hu} HU</div>
                  </div>
                  <div className="kpi">
                    <div className="kpi-label">3D Sphericity (IBSI)</div>
                    <div className="kpi-value">{analysis.radiomics.shape_3d.sphericity}</div>
                  </div>
                </div>

                <div className="card">
                  <div className="card-title">ROI Hounsfield Unit Histogram</div>
                  <HistogramChart bins={analysis.radiomics.first_order.histogram} />
                </div>

                <div className="card">
                  <div className="card-title">3D Shape &amp; Morphometry (IBSI)</div>
                  <div className="kv-list">
                    <div className="kv-row">
                      <span className="kv-label">Voxel Count</span>
                      <span className="kv-val">{analysis.radiomics.shape_3d.voxel_count}</span>
                    </div>
                    <div className="kv-row">
                      <span className="kv-label">Volume (mm³)</span>
                      <span className="kv-val">{analysis.radiomics.shape_3d.volume_mm3}</span>
                    </div>
                    <div className="kv-row">
                      <span className="kv-label">Surface Area (mm²)</span>
                      <span className="kv-val">{analysis.radiomics.shape_3d.surface_area_mm2}</span>
                    </div>
                    <div className="kv-row">
                      <span className="kv-label">Max 3D Feret Diam.</span>
                      <span className="kv-val">{analysis.radiomics.shape_3d.max_3d_diameter_mm} mm</span>
                    </div>
                    <div className="kv-row">
                      <span className="kv-label">Equiv. Diameter</span>
                      <span className="kv-val">{analysis.radiomics.shape_3d.equivalent_diameter_mm} mm</span>
                    </div>
                    <div className="kv-row">
                      <span className="kv-label">Elongation / Flatness</span>
                      <span className="kv-val">
                        {analysis.radiomics.shape_3d.elongation} / {analysis.radiomics.shape_3d.flatness}
                      </span>
                    </div>
                  </div>
                </div>

                <div className="card">
                  <div className="card-title">First-Order Intensity (HU)</div>
                  <div className="kv-list">
                    <div className="kv-row">
                      <span className="kv-label">Median / Std</span>
                      <span className="kv-val">
                        {analysis.radiomics.first_order.median_hu} / {analysis.radiomics.first_order.std_hu} HU
                      </span>
                    </div>
                    <div className="kv-row">
                      <span className="kv-label">P10 / P90 / IQR</span>
                      <span className="kv-val">
                        {analysis.radiomics.first_order.p10_hu} / {analysis.radiomics.first_order.p90_hu} /{" "}
                        {analysis.radiomics.first_order.iqr_hu}
                      </span>
                    </div>
                    <div className="kv-row">
                      <span className="kv-label">Skewness / Kurtosis</span>
                      <span className="kv-val">
                        {analysis.radiomics.first_order.skewness} / {analysis.radiomics.first_order.kurtosis}
                      </span>
                    </div>
                    <div className="kv-row">
                      <span className="kv-label">Entropy (25 HU bins)</span>
                      <span className="kv-val">{analysis.radiomics.first_order.entropy_bits} bits</span>
                    </div>
                  </div>
                </div>

                <div className="card">
                  <div className="card-title">3D GLCM Texture (13-dir IBSI)</div>
                  <div className="kv-list">
                    <div className="kv-row">
                      <span className="kv-label">Contrast</span>
                      <span className="kv-val">{analysis.radiomics.glcm_3d.contrast}</span>
                    </div>
                    <div className="kv-row">
                      <span className="kv-label">Dissimilarity</span>
                      <span className="kv-val">{analysis.radiomics.glcm_3d.dissimilarity}</span>
                    </div>
                    <div className="kv-row">
                      <span className="kv-label">Homogeneity (IDM)</span>
                      <span className="kv-val">{analysis.radiomics.glcm_3d.homogeneity}</span>
                    </div>
                    <div className="kv-row">
                      <span className="kv-label">Energy (ASM)</span>
                      <span className="kv-val">{analysis.radiomics.glcm_3d.energy}</span>
                    </div>
                    <div className="kv-row">
                      <span className="kv-label">Correlation</span>
                      <span className="kv-val">{analysis.radiomics.glcm_3d.correlation}</span>
                    </div>
                    <div className="kv-row">
                      <span className="kv-label">Joint Entropy</span>
                      <span className="kv-val">{analysis.radiomics.glcm_3d.joint_entropy}</span>
                    </div>
                  </div>
                </div>

                {history.length > 0 && (
                  <div className="card">
                    <div className="card-title">
                      <span>Lesion History ({history.length})</span>
                      <button className="btn" onClick={exportHistoryCsv} style={{ minHeight: 24, padding: "2px 8px" }}>
                        <Download size={11} /> CSV
                      </button>
                    </div>
                    <table className="audit-table">
                      <thead>
                        <tr>
                          <th>Seed ZYX</th>
                          <th>RECIST</th>
                          <th>Vol</th>
                          <th>HU</th>
                          <th>Risk</th>
                        </tr>
                      </thead>
                      <tbody>
                        {history.slice(0, 6).map((h) => (
                          <tr key={h.analysis_id}>
                            <td style={{ fontFamily: "var(--font-mono)" }}>{h.segmentation.seed_zyx.join(",")}</td>
                            <td style={{ fontFamily: "var(--font-mono)" }}>{h.radiomics.shape_3d.recist_axial_diameter_mm}mm</td>
                            <td style={{ fontFamily: "var(--font-mono)" }}>{h.radiomics.shape_3d.volume_ml}mL</td>
                            <td style={{ fontFamily: "var(--font-mono)" }}>{h.radiomics.first_order.mean_hu}</td>
                            <td style={{ fontFamily: "var(--font-mono)", color: "#22d3ee" }}>
                              {h.radiomics.risk_assessment.score_0_to_100}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </>
            ) : (
              <div className="empty-state">
                <Crosshair size={28} color="#22d3ee" />
                <div>Click any lesion in the MPR viewport or select a phantom target to extract 3D radiomics.</div>
              </div>
            ))}

          {rightTab === "fhir" &&
            (analysis ? (
              <div className="card">
                <div className="card-title">
                  <span>
                    <FileCode2 size={12} style={{ verticalAlign: "middle", marginRight: 4 }} />
                    HL7 FHIR R4 Bundle
                  </span>
                  <div style={{ display: "flex", gap: 6 }}>
                    <button className="btn" onClick={() => void copyFhir()} aria-label="Copy FHIR JSON">
                      {copiedFhir ? <Check size={12} color="#4ade80" /> : <Copy size={12} />}
                      {copiedFhir ? "Copied" : "Copy"}
                    </button>
                    <button className="btn btn-primary" onClick={downloadFhir}>
                      <Download size={12} /> Export
                    </button>
                  </div>
                </div>
                <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginBottom: 8 }}>
                  <span className="badge badge-cyan">ImagingStudy</span>
                  <span className="badge badge-cyan">DiagnosticReport (LOINC 18748-4)</span>
                  <span className="badge badge-green">7× Observation (UCUM / IBSI)</span>
                </div>
                <div className="code-block">{JSON.stringify(analysis.fhir_bundle, null, 2)}</div>
              </div>
            ) : (
              <div className="empty-state">Run 3D segmentation first to generate an HL7 FHIR R4 report.</div>
            ))}

          {rightTab === "audit" &&
            (study ? (
              <div className="card">
                <div className="card-title">
                  <span>DICOM PS3.15 De-identification Log</span>
                  <span className="badge badge-green">{study.deid_audit.length} tags</span>
                </div>
                <table className="audit-table">
                  <thead>
                    <tr>
                      <th>Tag</th>
                      <th>Keyword</th>
                      <th>Action</th>
                    </tr>
                  </thead>
                  <tbody>
                    {study.deid_audit.map((row, i) => (
                      <tr key={i}>
                        <td style={{ fontFamily: "var(--mono)", color: "#22d3ee" }}>{row.tag}</td>
                        <td>{row.keyword}</td>
                        <td style={{ color: "var(--muted)" }}>{row.action}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="empty-state">No study loaded yet.</div>
            ))}
        </aside>
      </div>
    </div>
  );
}

export default App;
