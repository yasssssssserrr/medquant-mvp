"""3D lesion segmentation and IBSI-aligned quantitative radiomics extraction."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, distance


def segment_lesion_3d(
    volume_hu: np.ndarray,
    spacing_mm: tuple[float, float, float],
    seed_zyx: tuple[int, int, int],
    lower_hu: float | None = None,
    upper_hu: float | None = None,
    max_radius_mm: float = 40.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """3D seeded region growing in HU space with local physical radius cap and morphological hole-filling."""
    nz, ny, nx = volume_hu.shape
    sz, sy, sx = (
        int(np.clip(seed_zyx[0], 0, nz - 1)),
        int(np.clip(seed_zyx[1], 0, ny - 1)),
        int(np.clip(seed_zyx[2], 0, nx - 1)),
    )

    seed_hu = float(volume_hu[sz, sy, sx])
    # Estimate adaptive HU window from 3x3x3 local neighborhood when bounds are omitted
    if lower_hu is None or upper_hu is None:
        patch = volume_hu[
            max(0, sz - 1) : min(nz, sz + 2),
            max(0, sy - 1) : min(ny, sy + 2),
            max(0, sx - 1) : min(nx, sx + 2),
        ]
        local_med = float(np.median(patch))
        if lower_hu is None:
            lower_hu = max(local_med - 240.0, -320.0) if local_med > -350.0 else local_med - 120.0
        if upper_hu is None:
            upper_hu = local_med + 260.0

    # Restrict search to a spherical physical ROI around the seed to prevent whole-body leakage
    dz, dy, dx = spacing_mm
    rz = max(2, int(np.ceil(max_radius_mm / dz)))
    ry = max(2, int(np.ceil(max_radius_mm / dy)))
    rx = max(2, int(np.ceil(max_radius_mm / dx)))

    z0, z1 = max(0, sz - rz), min(nz, sz + rz + 1)
    y0, y1 = max(0, sy - ry), min(ny, sy + ry + 1)
    x0, x1 = max(0, sx - rx), min(nx, sx + rx + 1)

    sub_vol = volume_hu[z0:z1, y0:y1, x0:x1]
    gz, gy, gx = np.ogrid[z0:z1, y0:y1, x0:x1]
    dist_mm = np.sqrt(((gz - sz) * dz) ** 2 + ((gy - sy) * dy) ** 2 + ((gx - sx) * dx) ** 2)

    candidates = (sub_vol >= lower_hu) & (sub_vol <= upper_hu) & (dist_mm <= max_radius_mm)
    lsz, lsy, lsx = sz - z0, sy - y0, sx - x0
    candidates[lsz, lsy, lsx] = True

    labeled, _ = ndimage.label(candidates)  # 6-connectivity
    seed_label = int(labeled[lsz, lsy, lsx])
    sub_mask = labeled == seed_label
    # Fill internal necrotic/cavitary holes
    sub_mask = ndimage.binary_fill_holes(sub_mask)

    mask = np.zeros_like(volume_hu, dtype=bool)
    mask[z0:z1, y0:y1, x0:x1] = sub_mask

    coords = np.argwhere(sub_mask) + (z0, y0, x0)
    centroid_zyx = [round(float(c), 2) for c in coords.mean(axis=0)]
    bbox_min = [int(v) for v in coords.min(axis=0)]
    bbox_max = [int(v) for v in coords.max(axis=0)]

    info = {
        "seed_zyx": [sz, sy, sx],
        "seed_hu": round(seed_hu, 1),
        "lower_hu": round(float(lower_hu), 1),
        "upper_hu": round(float(upper_hu), 1),
        "voxel_count": len(coords),
        # The ROI touches the search sphere, so the real structure may be larger
        "hit_radius_cap": bool((dist_mm[sub_mask] > max_radius_mm - max(spacing_mm)).any()),
        "centroid_zyx": centroid_zyx,
        "bbox_min_zyx": bbox_min,
        "bbox_max_zyx": bbox_max,
    }
    return mask, info


def _compute_glcm_3d(volume_hu: np.ndarray, mask: np.ndarray, bin_width: float = 25.0) -> dict[str, float]:
    """IBSI-aligned symmetric 3D GLCM averaged over 13 unique 3D directions within the ROI mask."""
    vmin = float(volume_hu[mask].min())
    bins = np.floor((volume_hu - vmin) / max(bin_width, 1.0)).astype(np.int32)
    bins = np.clip(bins, 0, 255)
    n_levels = int(bins[mask].max()) + 1

    if n_levels < 2:
        return {
            "contrast": 0.0,
            "dissimilarity": 0.0,
            "homogeneity": 1.0,
            "energy": 1.0,
            "correlation": 1.0,
            "joint_entropy": 0.0,
            "gray_levels": n_levels,
            "bin_width_hu": bin_width,
        }

    # 13 unique positive 3D directions (26-connectivity)
    offsets = [
        (0, 0, 1),
        (0, 1, 0),
        (1, 0, 0),
        (0, 1, 1),
        (0, 1, -1),
        (1, 0, 1),
        (1, 0, -1),
        (1, 1, 0),
        (1, -1, 0),
        (1, 1, 1),
        (1, 1, -1),
        (1, -1, 1),
        (1, -1, -1),
    ]

    ii, jj = np.meshgrid(np.arange(n_levels), np.arange(n_levels), indexing="ij")
    diff = np.abs(ii - jj).astype(np.float64)
    diff2 = diff * diff

    metrics: dict[str, list[float]] = {
        "contrast": [],
        "dissimilarity": [],
        "homogeneity": [],
        "energy": [],
        "correlation": [],
        "joint_entropy": [],
    }

    sz, sy, sx = mask.shape
    for dz, dy, dx in offsets:
        z_a = slice(max(0, -dz), min(sz, sz - dz))
        y_a = slice(max(0, -dy), min(sy, sy - dy))
        x_a = slice(max(0, -dx), min(sx, sx - dx))

        z_b = slice(max(0, dz), min(sz, sz + dz))
        y_b = slice(max(0, dy), min(sy, sy + dy))
        x_b = slice(max(0, dx), min(sx, sx + dx))

        valid = mask[z_a, y_a, x_a] & mask[z_b, y_b, x_b]
        if not np.any(valid):
            continue

        a = bins[z_a, y_a, x_a][valid]
        b = bins[z_b, y_b, x_b][valid]

        glcm = np.zeros((n_levels, n_levels), dtype=np.float64)
        np.add.at(glcm, (a, b), 1.0)
        np.add.at(glcm, (b, a), 1.0)  # symmetric
        total = glcm.sum()
        if total <= 0:
            continue
        p = glcm / total

        metrics["contrast"].append(float(np.sum(p * diff2)))
        metrics["dissimilarity"].append(float(np.sum(p * diff)))
        metrics["homogeneity"].append(float(np.sum(p / (1.0 + diff2))))
        metrics["energy"].append(float(np.sum(p * p)))

        nz_p = p[p > 0]
        metrics["joint_entropy"].append(float(-np.sum(nz_p * np.log2(nz_p))))

        mu = float(np.sum(ii * p))
        var = float(np.sum(((ii - mu) ** 2) * p))
        if var > 1e-12:
            corr = float(np.sum(((ii - mu) * (jj - mu) * p) / var))
        else:
            corr = 1.0
        metrics["correlation"].append(corr)

    def _avg(key: str, default: float = 0.0) -> float:
        vals = metrics[key]
        return round(float(np.mean(vals)), 4) if vals else default

    return {
        "contrast": _avg("contrast"),
        "dissimilarity": _avg("dissimilarity"),
        "homogeneity": _avg("homogeneity", 1.0),
        "energy": _avg("energy", 1.0),
        "correlation": _avg("correlation", 1.0),
        "joint_entropy": _avg("joint_entropy"),
        "gray_levels": n_levels,
        "bin_width_hu": bin_width,
    }


def _compute_shape_3d(mask: np.ndarray, spacing_mm: tuple[float, float, float]) -> dict[str, float]:
    """IBSI-aligned 3D morphometry in physical millimeter coordinates."""
    dz, dy, dx = spacing_mm
    voxel_vol = dz * dy * dx
    n_vox = int(mask.sum())
    vol_mm3 = float(n_vox * voxel_vol)
    vol_ml = vol_mm3 / 1000.0
    eq_diam_mm = float((6.0 * vol_mm3 / np.pi) ** (1.0 / 3.0))

    # Anisotropic exposed face surface area with Cauchy/Crofton 2/3 correction for digital 6-connected grids
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    faces_z = int(np.sum(mask & ~padded[:-2, 1:-1, 1:-1]) + np.sum(mask & ~padded[2:, 1:-1, 1:-1]))
    faces_y = int(np.sum(mask & ~padded[1:-1, :-2, 1:-1]) + np.sum(mask & ~padded[1:-1, 2:, 1:-1]))
    faces_x = int(np.sum(mask & ~padded[1:-1, 1:-1, :-2]) + np.sum(mask & ~padded[1:-1, 1:-1, 2:]))
    raw_area_mm2 = faces_z * (dy * dx) + faces_y * (dz * dx) + faces_x * (dz * dy)
    surface_area_mm2 = max(float(raw_area_mm2 * (2.0 / 3.0)), 1e-6)

    svr = surface_area_mm2 / max(vol_mm3, 1e-6)
    sphericity = float(min(1.0, (np.pi ** (1.0 / 3.0) * (6.0 * vol_mm3) ** (2.0 / 3.0)) / surface_area_mm2))

    coords_vox = np.argwhere(mask).astype(np.float64)
    coords_mm = coords_vox * np.array([dz, dy, dx], dtype=np.float64)

    # 3D Maximum Feret diameter via ConvexHull vertices (with coplanar/fallback support)
    max_3d_diam = eq_diam_mm
    if len(coords_mm) >= 4:
        try:
            hull = ConvexHull(coords_mm, qhull_options="QJ")
            verts = coords_mm[hull.vertices]
            max_3d_diam = float(distance.pdist(verts).max())
        except Exception:
            pts = coords_mm if len(coords_mm) <= 500 else coords_mm[np.linspace(0, len(coords_mm) - 1, 500, dtype=int)]
            max_3d_diam = float(distance.pdist(pts).max())

    # RECIST 1.1 Longest Axial Diameter (maximum 2D Euclidean diameter across all axial slices)
    recist_mm = 0.0
    z_indices = np.unique(coords_vox[:, 0].astype(int))
    for zi in z_indices:
        sl_m = mask[zi]
        pts = np.argwhere(sl_m).astype(np.float64)
        if len(pts) < 2:
            continue
        pts_mm = pts * np.array([dy, dx], dtype=np.float64)
        if len(pts_mm) >= 4:
            try:
                hull2 = ConvexHull(pts_mm, qhull_options="QJ")
                d = float(distance.pdist(pts_mm[hull2.vertices]).max())
            except Exception:
                sub = pts_mm if len(pts_mm) <= 500 else pts_mm[np.linspace(0, len(pts_mm) - 1, 500, dtype=int)]
                d = float(distance.pdist(sub).max())
        else:
            d = float(distance.pdist(pts_mm).max())
        if d > recist_mm:
            recist_mm = d

    # PCA eigenvalues -> Elongation & Flatness (IBSI)
    elongation = 1.0
    flatness = 1.0
    if len(coords_mm) >= 4:
        centered = coords_mm - coords_mm.mean(axis=0)
        cov = np.cov(centered, rowvar=False)
        eigvals = np.sort(np.maximum(np.linalg.eigvalsh(cov), 0.0))[::-1]
        if eigvals[0] > 1e-9:
            elongation = float(np.sqrt(eigvals[1] / eigvals[0]))
            flatness = float(np.sqrt(eigvals[2] / eigvals[0]))

    return {
        "voxel_count": n_vox,
        "volume_mm3": round(vol_mm3, 2),
        "volume_ml": round(vol_ml, 3),
        "surface_area_mm2": round(surface_area_mm2, 2),
        "surface_to_volume_ratio": round(svr, 4),
        "sphericity": round(sphericity, 4),
        "equivalent_diameter_mm": round(eq_diam_mm, 2),
        "recist_axial_diameter_mm": round(recist_mm, 2),
        "max_3d_diameter_mm": round(max_3d_diam, 2),
        "elongation": round(elongation, 4),
        "flatness": round(flatness, 4),
    }


def _assess_nodule_risk(first_order: dict[str, Any], shape: dict[str, float], glcm: dict[str, float]) -> dict[str, Any]:
    """Transparent research-only Lung-RADS / radiomics-inspired risk heuristic (not for clinical diagnosis)."""
    score = 15.0
    rationale: list[str] = []

    diam = shape["recist_axial_diameter_mm"]
    sph = shape["sphericity"]
    mean_hu = first_order["mean_hu"]
    p90_hu = first_order["p90_hu"]
    entropy = first_order["entropy_bits"]

    # Calcification pattern strongly favors benign granuloma
    if mean_hu >= 140.0 and p90_hu >= 175.0:
        score -= 10.0
        rationale.append(f"High-attenuation calcified profile (mean {mean_hu:.0f} HU, P90 {p90_hu:.0f} HU) favors benign granuloma.")
    else:
        if diam >= 15.0:
            score += 40.0
            rationale.append(f"RECIST axial diameter {diam:.1f} mm (>= 15 mm threshold) elevates suspicion.")
        elif diam >= 8.0:
            score += 24.0
            rationale.append(f"RECIST axial diameter {diam:.1f} mm (8-15 mm intermediate-high range).")
        else:
            score += 5.0
            rationale.append(f"Small RECIST axial diameter ({diam:.1f} mm < 8 mm).")

        if sph < 0.86:
            score += 22.0
            rationale.append(f"Reduced 3D sphericity ({sph:.2f}) indicates irregular/spiculated margin geometry.")
        else:
            rationale.append(f"High 3D sphericity ({sph:.2f}) suggests smooth, well-circumscribed margins.")

        if entropy >= 2.2 or glcm["contrast"] >= 2.0:
            score += 15.0
            rationale.append(
                f"Elevated intralesional heterogeneity (HU entropy {entropy:.2f} bits, GLCM contrast {glcm['contrast']:.2f})."
            )

    score = float(np.clip(score, 5.0, 95.0))
    if score >= 65.0:
        category = "High Suspicion"
        lung_rads = "Lung-RADS 4B (Research Analog)"
    elif score >= 35.0:
        category = "Indeterminate"
        lung_rads = "Lung-RADS 3 / 4A (Research Analog)"
    else:
        category = "Low Risk / Benign-like"
        lung_rads = "Lung-RADS 2 (Research Analog)"

    return {
        "score_0_to_100": round(score, 1),
        "category": category,
        "lung_rads_analog": lung_rads,
        "rationale": rationale,
        "disclaimer": "Research-only quantitative radiomics prototype; NOT cleared for clinical diagnosis.",
    }


def extract_radiomics(
    volume_hu: np.ndarray,
    mask: np.ndarray,
    spacing_mm: tuple[float, float, float],
    bin_width_hu: float = 25.0,
) -> dict[str, Any]:
    """Extract IBSI-aligned First-Order, 3D Shape, and 3D GLCM radiomics features."""
    if not np.any(mask):
        raise ValueError("Segmentation mask is empty; cannot compute radiomics.")
    # Work on the bounding box of the ROI only; the steps below would otherwise scan the whole CT many times
    box = ndimage.find_objects(mask.astype(np.uint8))[0]
    volume_hu, mask = volume_hu[box], mask[box]

    vals = volume_hu[mask].astype(np.float64)
    mean_v = float(np.mean(vals))
    std_v = float(np.std(vals))
    var_v = float(np.var(vals))
    p10, p25, p50, p75, p90 = [float(x) for x in np.percentile(vals, [10, 25, 50, 75, 90])]

    if std_v > 1e-9:
        z_scores = (vals - mean_v) / std_v
        skewness = float(np.mean(z_scores**3))
        kurtosis = float(np.mean(z_scores**4) - 3.0)
    else:
        skewness = 0.0
        kurtosis = 0.0

    # Fixed-bin-width discretization for IBSI First-Order Entropy
    disc = np.floor((vals - vals.min()) / max(bin_width_hu, 1.0)).astype(np.int32)
    _, counts_ent = np.unique(disc, return_counts=True)
    probs = counts_ent / counts_ent.sum()
    entropy_bits = float(-np.sum(probs * np.log2(probs)))

    # 20-bin histogram for visualization
    hist_counts, hist_edges = np.histogram(vals, bins=20)
    histogram = [
        {"bin_start": round(float(hist_edges[i]), 1), "bin_end": round(float(hist_edges[i + 1]), 1), "count": int(hist_counts[i])}
        for i in range(len(hist_counts))
    ]

    first_order = {
        "mean_hu": round(mean_v, 2),
        "median_hu": round(p50, 2),
        "std_hu": round(std_v, 2),
        "variance_hu": round(var_v, 2),
        "min_hu": round(float(vals.min()), 2),
        "max_hu": round(float(vals.max()), 2),
        "p10_hu": round(p10, 2),
        "p90_hu": round(p90, 2),
        "iqr_hu": round(p75 - p25, 2),
        "skewness": round(skewness, 4),
        "kurtosis": round(kurtosis, 4),
        "energy": round(float(np.sum(vals**2)), 1),
        "entropy_bits": round(entropy_bits, 4),
        "histogram": histogram,
    }

    shape = _compute_shape_3d(mask, spacing_mm)
    glcm = _compute_glcm_3d(volume_hu, mask, bin_width=bin_width_hu)
    risk = _assess_nodule_risk(first_order, shape, glcm)

    return {
        "first_order": first_order,
        "shape_3d": shape,
        "glcm_3d": glcm,
        "risk_assessment": risk,
    }
