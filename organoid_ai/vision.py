"""High-content microscopy QC, autonomous recovery, and neural morphology segmentation.

Implemented in pure NumPy + Pillow so it runs reliably across restricted Windows
environments without external BLAS/SciPy DLL dependencies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .models import MorphologyMetrics, QCMetrics

PIXEL_SIZE_UM = 2.5


@dataclass
class ComponentProp:
    label: int
    area: int
    centroid: tuple[float, float]
    perimeter: float
    equivalent_diameter_area: float


def load_image_rgb(image_path: str | Path, max_dim: int = 512) -> np.ndarray:
    """Load microscopy image as uint8 RGB array, downsampling large inputs cleanly."""
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        if max(rgb.size) > max_dim:
            rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        return np.asarray(rgb, dtype=np.uint8)


def _laplacian_variance(gray: np.ndarray) -> float:
    g = gray.astype(np.float32)
    lap = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4.0 * g[1:-1, 1:-1]
    return float(np.var(lap))


def _gaussian_blur_2d(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Separable 1D Gaussian convolution on a 2D float32 array."""
    radius = max(1, int(math.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-(x**2) / (2.0 * sigma**2))
    kernel /= kernel.sum()

    pad_y = np.pad(arr.astype(np.float32), ((radius, radius), (0, 0)), mode="edge")
    # Convolve along rows (vertical axis) using matrix multiply over shifted slices
    vert = np.zeros_like(arr, dtype=np.float32)
    h, w = arr.shape
    for idx, k in enumerate(kernel):
        vert += k * pad_y[idx : idx + h, :]

    pad_x = np.pad(vert, ((0, 0), (radius, radius)), mode="edge")
    out = np.zeros_like(arr, dtype=np.float32)
    for idx, k in enumerate(kernel):
        out += k * pad_x[:, idx : idx + w]
    return out


def _otsu_threshold(arr: np.ndarray) -> float:
    u8 = np.clip(arr, 0, 255).astype(np.uint8)
    hist = np.bincount(u8.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    if total == 0:
        return 0.0
    bins = np.arange(256, dtype=np.float64)
    weight_bg = np.cumsum(hist)
    weight_fg = total - weight_bg
    sum_total = float(np.dot(bins, hist))
    sum_bg = np.cumsum(bins * hist)

    valid = (weight_bg > 0) & (weight_fg > 0)
    if not np.any(valid):
        return float(np.mean(u8))

    mean_bg = np.zeros(256, dtype=np.float64)
    mean_fg = np.zeros(256, dtype=np.float64)
    mean_bg[valid] = sum_bg[valid] / weight_bg[valid]
    mean_fg[valid] = (sum_total - sum_bg[valid]) / weight_fg[valid]
    between_var = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
    return float(np.argmax(between_var))


def _binary_dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask
    size = 2 * radius + 1
    img = Image.fromarray(mask.astype(np.uint8) * 255, mode="L")
    out = img.filter(ImageFilter.MaxFilter(size))
    return np.asarray(out, dtype=np.uint8) > 0


def _binary_erode(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask
    size = 2 * radius + 1
    img = Image.fromarray(mask.astype(np.uint8) * 255, mode="L")
    out = img.filter(ImageFilter.MinFilter(size))
    return np.asarray(out, dtype=np.uint8) > 0


def _binary_open(mask: np.ndarray, radius: int) -> np.ndarray:
    return _binary_dilate(_binary_erode(mask, radius), radius)


def _binary_close(mask: np.ndarray, radius: int) -> np.ndarray:
    return _binary_erode(_binary_dilate(mask, radius), radius)


def _white_tophat(gray: np.ndarray, radius: int) -> np.ndarray:
    size = 2 * radius + 1
    u8 = np.clip(gray, 0, 255).astype(np.uint8)
    img = Image.fromarray(u8, mode="L")
    opened = img.filter(ImageFilter.MinFilter(size)).filter(ImageFilter.MaxFilter(size))
    return np.clip(u8.astype(np.float32) - np.asarray(opened, dtype=np.float32), 0.0, 255.0)


def _label_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Fast 8-connected component labeling via horizontal run-length union-find."""
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    parent: list[int] = [0]
    prev_runs: list[tuple[int, int, int]] = []  # (start_col, end_col_excl, label)
    next_label = 1

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> int:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
                return ra
            parent[ra] = rb
            return rb
        return ra

    for r in range(h):
        row = mask[r]
        if not np.any(row):
            prev_runs = []
            continue
        padded = np.concatenate(([False], row, [False]))
        diffs = np.diff(padded.astype(np.int8))
        starts = np.flatnonzero(diffs == 1)
        ends = np.flatnonzero(diffs == -1)

        cur_runs: list[tuple[int, int, int]] = []
        p_idx = 0
        n_prev = len(prev_runs)

        for s, e in zip(starts.tolist(), ends.tolist()):
            # Advance prev_runs pointer while prev_end <= s - 1 (no 8-connectivity overlap)
            while p_idx < n_prev and prev_runs[p_idx][1] < s:
                p_idx += 1

            matched_labels: list[int] = []
            scan = p_idx
            while scan < n_prev and prev_runs[scan][0] <= e:
                # 8-connected overlap: [ps, pe) overlaps [s-1, e+1)
                if prev_runs[scan][1] >= s and prev_runs[scan][0] <= e:
                    matched_labels.append(prev_runs[scan][2])
                scan += 1

            if not matched_labels:
                lbl = next_label
                parent.append(lbl)
                next_label += 1
            else:
                lbl = matched_labels[0]
                for other in matched_labels[1:]:
                    lbl = union(lbl, other)

            labels[r, s:e] = lbl
            cur_runs.append((s, e, lbl))

        prev_runs = cur_runs

    if next_label == 1:
        return labels, 0

    # Flatten union-find and remap labels densely to 1..K
    remap = np.zeros(next_label, dtype=np.int32)
    dense = 1
    root_to_dense: dict[int, int] = {}
    for idx in range(1, next_label):
        root = find(idx)
        if root not in root_to_dense:
            root_to_dense[root] = dense
            dense += 1
        remap[idx] = root_to_dense[root]

    labels = remap[labels]
    return labels, dense - 1


def _regionprops(labels: np.ndarray, num_labels: int) -> list[ComponentProp]:
    if num_labels == 0:
        return []
    areas = np.bincount(labels.ravel(), minlength=num_labels + 1)
    h, w = labels.shape
    yy, xx = np.mgrid[0:h, 0:w]

    # Perimeter proxy via 4-connected boundary edges
    boundary = np.zeros_like(labels, dtype=bool)
    boundary[1:, :] |= (labels[1:, :] != labels[:-1, :]) & (labels[1:, :] > 0)
    boundary[:-1, :] |= (labels[:-1, :] != labels[1:, :]) & (labels[:-1, :] > 0)
    boundary[:, 1:] |= (labels[:, 1:] != labels[:, :-1]) & (labels[:, 1:] > 0)
    boundary[:, :-1] |= (labels[:, :-1] != labels[:, 1:]) & (labels[:, :-1] > 0)
    perim_counts = np.bincount(labels[boundary], minlength=num_labels + 1)

    props: list[ComponentProp] = []
    # Compute centroids using bincount weights
    sum_y = np.bincount(labels.ravel(), weights=yy.ravel(), minlength=num_labels + 1)
    sum_x = np.bincount(labels.ravel(), weights=xx.ravel(), minlength=num_labels + 1)

    for lbl in range(1, num_labels + 1):
        area = int(areas[lbl])
        if area == 0:
            continue
        cy = float(sum_y[lbl] / area)
        cx = float(sum_x[lbl] / area)
        perim = max(float(perim_counts[lbl]), 1.0)
        eq_d = 2.0 * math.sqrt(area / math.pi)
        props.append(
            ComponentProp(
                label=lbl,
                area=area,
                centroid=(cy, cx),
                perimeter=perim,
                equivalent_diameter_area=eq_d,
            )
        )
    return props


def _remove_small_objects(mask: np.ndarray, min_size: int) -> np.ndarray:
    labels, n = _label_components(mask)
    if n == 0:
        return mask
    areas = np.bincount(labels.ravel(), minlength=n + 1)
    keep = areas >= min_size
    keep[0] = False
    return keep[labels]


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    inv = ~mask
    labels, n = _label_components(inv)
    if n == 0:
        return mask
    border_labels = set(np.unique(labels[0, :]).tolist())
    border_labels.update(np.unique(labels[-1, :]).tolist())
    border_labels.update(np.unique(labels[:, 0]).tolist())
    border_labels.update(np.unique(labels[:, -1]).tolist())
    border_labels.discard(0)

    is_exterior = np.zeros(n + 1, dtype=bool)
    for bl in border_labels:
        is_exterior[bl] = True
    # Any background pixel whose label is NOT touching the border is an interior hole
    holes = (labels > 0) & (~is_exterior[labels])
    return mask | holes


def _peak_local_max(image: np.ndarray, min_distance: int, threshold_abs: float, mask: np.ndarray) -> np.ndarray:
    """Detect local maxima inside mask separated by at least min_distance pixels."""
    size = 2 * min_distance + 1
    # Use float local max via padding & shifted grid or Pillow MaxFilter on scaled uint8
    scaled = np.clip(image, 0, 255).astype(np.uint8)
    max_img = Image.fromarray(scaled, mode="L").filter(ImageFilter.MaxFilter(min(size, 25)))
    local_max = (scaled >= np.asarray(max_img, dtype=np.uint8)) & (image >= threshold_abs) & mask

    ys, xs = np.nonzero(local_max)
    if ys.size == 0:
        return np.empty((0, 2), dtype=int)
    vals = image[ys, xs]
    order = np.argsort(-vals)

    selected: list[tuple[int, int]] = []
    min_d2 = float(min_distance**2)
    for idx in order:
        y, x = int(ys[idx]), int(xs[idx])
        if all((y - sy) ** 2 + (x - sx) ** 2 >= min_d2 for sy, sx in selected):
            selected.append((y, x))
    return np.asarray(selected, dtype=int) if selected else np.empty((0, 2), dtype=int)


def _skeletonize(mask: np.ndarray, max_iters: int = 25) -> np.ndarray:
    """Vectorized Zhang-Suen morphological thinning in pure NumPy."""
    img = mask.astype(np.uint8).copy()
    for _ in range(max_iters):
        changed = False
        for step in (0, 1):
            p2 = img[:-2, 1:-1]
            p3 = img[:-2, 2:]
            p4 = img[1:-1, 2:]
            p5 = img[2:, 2:]
            p6 = img[2:, 1:-1]
            p7 = img[2:, :-2]
            p8 = img[1:-1, :-2]
            p9 = img[:-2, :-2]

            neighbors = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            transitions = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )
            if step == 0:
                c1 = (p2 * p4 * p6) == 0
                c2 = (p4 * p6 * p8) == 0
            else:
                c1 = (p2 * p4 * p8) == 0
                c2 = (p2 * p6 * p8) == 0

            to_del = (img[1:-1, 1:-1] == 1) & (neighbors >= 2) & (neighbors <= 6) & (transitions == 1) & c1 & c2
            if np.any(to_del):
                img[1:-1, 1:-1][to_del] = 0
                changed = True
        if not changed:
            break
    return img.astype(bool)


def _estimate_snr_db(signal_channel: np.ndarray) -> float:
    p10, p95 = np.percentile(signal_channel, [10, 95])
    bg = signal_channel[signal_channel <= np.percentile(signal_channel, 25)]
    noise_std = float(np.std(bg)) if bg.size > 0 else 1.0
    noise_std = max(noise_std, 1.0)
    signal_amp = max(float(p95 - p10), 1.0)
    return float(20.0 * math.log10(signal_amp / noise_std))


def _detect_peripheral_debris(rgb: np.ndarray) -> tuple[float, np.ndarray]:
    """Identify bright small disconnected artifacts separate from the main organoid."""
    intensity = np.max(rgb, axis=-1)
    thresh = max(_otsu_threshold(intensity), 45.0)
    binary = _remove_small_objects(intensity > thresh, min_size=25)
    lbl, n = _label_components(binary)
    props = _regionprops(lbl, n)
    if len(props) <= 1:
        return 0.0, np.zeros(intensity.shape, dtype=bool)

    props_sorted = sorted(props, key=lambda p: p.area, reverse=True)
    main_area = max(props_sorted[0].area, 1)
    debris_mask = np.zeros(intensity.shape, dtype=bool)
    debris_area = 0
    for p in props_sorted[1:]:
        if 120 <= p.area < 0.25 * main_area:
            debris_mask[lbl == p.label] = True
            debris_area += p.area

    return float(debris_area / main_area), debris_mask


def assess_image_qc(rgb: np.ndarray, mea_active_electrodes: int = 16) -> tuple[QCMetrics, np.ndarray]:
    """Run automated microscopy quality control (focus, SNR, saturation, debris)."""
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    sharpness = _laplacian_variance(gray)
    snr_db = _estimate_snr_db(np.maximum(rgb[..., 1], rgb[..., 2]))
    sat_frac = float(np.mean(np.max(rgb, axis=-1) >= 252))
    debris_score, debris_mask = _detect_peripheral_debris(rgb)

    flags: list[str] = []
    if sharpness < 45.0:
        flags.append(f"LOW_FOCUS_SHARPNESS ({sharpness:.1f} < 45.0)")
    if snr_db < 14.0:
        flags.append(f"LOW_SNR ({snr_db:.1f} dB)")
    if sat_frac > 0.06:
        flags.append(f"HIGH_SATURATION ({sat_frac * 100:.1f}%)")
    if debris_score > 0.015:
        flags.append(f"PERIPHERAL_DEBRIS_ARTIFACT ({debris_score * 100:.1f}% area)")
    if mea_active_electrodes < 4:
        flags.append(f"LOW_MEA_COVERAGE ({mea_active_electrodes}/16 electrodes)")

    status = "FAIL" if flags else "PASS"

    qc = QCMetrics(
        sharpness_score=round(sharpness, 2),
        snr_db=round(snr_db, 2),
        saturation_fraction=round(sat_frac, 4),
        debris_artifact_score=round(debris_score, 4),
        mea_active_electrodes=mea_active_electrodes,
        status=status,
        flags=flags,
        recovery_applied=None,
    )
    return qc, debris_mask


def apply_qc_recovery(
    rgb: np.ndarray,
    qc: QCMetrics,
    debris_mask: np.ndarray,
) -> tuple[np.ndarray, QCMetrics]:
    """Autonomously recover recoverable microscopy QC faults (deblurring + debris gating)."""
    recovered = rgb.copy()
    actions: list[str] = []

    if qc.debris_artifact_score > 0.015 and np.any(debris_mask):
        dilated = _binary_dilate(debris_mask, radius=4)
        bg_val = np.percentile(rgb, 15, axis=(0, 1)).astype(np.uint8)
        recovered[dilated] = bg_val
        actions.append("peripheral_debris_ROI_masking")

    if qc.sharpness_score < 45.0:
        pil_img = Image.fromarray(recovered, mode="RGB")
        # Two-stage unsharp deconvolution to recover out-of-focus Z-planes
        pil_img = pil_img.filter(ImageFilter.UnsharpMask(radius=3.2, percent=240, threshold=1))
        pil_img = pil_img.filter(ImageFilter.UnsharpMask(radius=2.0, percent=160, threshold=2))
        recovered = np.asarray(pil_img, dtype=np.uint8)
        actions.append("unsharp_deconvolution_boost")

    gray_after = 0.299 * recovered[..., 0] + 0.587 * recovered[..., 1] + 0.114 * recovered[..., 2]
    new_sharpness = _laplacian_variance(gray_after)
    new_snr = _estimate_snr_db(np.maximum(recovered[..., 1], recovered[..., 2]))

    recovered_ok = new_sharpness >= 40.0 and new_snr >= 12.0
    updated_qc = qc.model_copy(
        update={
            "sharpness_score": round(new_sharpness, 2),
            "snr_db": round(new_snr, 2),
            "status": "RECOVERED" if recovered_ok else "FAIL",
            "recovery_applied": ", ".join(actions) if actions else None,
        }
    )
    return recovered, updated_qc


def segment_organoid(
    rgb: np.ndarray,
    overlay_dir: Path | None = None,
    well_id: str = "well",
    sensitivity_boost: bool = False,
) -> tuple[MorphologyMetrics, dict[str, str]]:
    """Segment organoid mass, necrotic core, rosettes, neurite skeleton, and apoptosis puncta."""
    red = rgb[..., 0].astype(np.float32)
    green = rgb[..., 1].astype(np.float32)
    blue = rgb[..., 2].astype(np.float32)

    is_grayscale = bool(np.allclose(red, green, atol=4.0) and np.allclose(green, blue, atol=4.0))

    # 1. Organoid boundary mask
    tissue_signal = 0.55 * blue + 0.45 * green if not is_grayscale else green
    smooth_tissue = _gaussian_blur_2d(tissue_signal, sigma=2.2)
    otsu_t = _otsu_threshold(smooth_tissue)
    if sensitivity_boost:
        otsu_t *= 0.85

    raw_mask = smooth_tissue > max(otsu_t, 24.0)
    raw_mask = _binary_close(raw_mask, radius=5)
    raw_mask = _fill_holes(raw_mask)
    raw_mask = _remove_small_objects(raw_mask, min_size=500)

    lbl, n_lbl = _label_components(raw_mask)
    props = _regionprops(lbl, n_lbl)
    if props:
        main_prop = max(props, key=lambda p: p.area)
        organoid_mask = lbl == main_prop.label
        org_area = int(main_prop.area)
        circularity = float(min(1.0, 4.0 * math.pi * org_area / (main_prop.perimeter**2)))
        eq_diameter_px = float(main_prop.equivalent_diameter_area)
    else:
        organoid_mask = np.zeros(green.shape, dtype=bool)
        org_area = 0
        circularity = 0.0
        eq_diameter_px = 0.0

    # 2. Necrotic / hypoxic core segmentation inside interior of organoid
    interior_mask = _binary_erode(organoid_mask, radius=12)
    core_mask = np.zeros(green.shape, dtype=bool)
    if np.any(interior_mask):
        if not is_grayscale:
            core_score = np.clip(red - 0.65 * blue + 65.0, 0.0, 255.0)
            core_vals = core_score[interior_mask]
            core_thresh = max(float(np.percentile(core_vals, 72)), 48.0)
            blue_vals = blue[organoid_mask]
            hypoxic_dark = blue < max(float(np.percentile(blue_vals, 25)), 60.0)
            cand_core = interior_mask & ((core_score > core_thresh) | hypoxic_dark)
        else:
            vals = green[interior_mask]
            cand_core = interior_mask & (green < np.percentile(vals, 30))

        cand_core = _binary_open(cand_core, radius=3)
        cand_core = _binary_close(cand_core, radius=5)
        cand_core = _fill_holes(cand_core)
        cand_core = _remove_small_objects(cand_core, min_size=120)
        if np.any(cand_core):
            core_lbl, n_core = _label_components(cand_core)
            core_props = _regionprops(core_lbl, n_core)
            if core_props:
                largest_core = max(core_props, key=lambda p: p.area)
                core_mask = core_lbl == largest_core.label

    core_area = int(np.sum(core_mask))
    core_ratio = float(core_area / max(org_area, 1))

    org_radius_um = (eq_diameter_px / 2.0) * PIXEL_SIZE_UM
    core_diam_px = 2.0 * math.sqrt(core_area / math.pi) if core_area > 0 else 0.0
    core_radius_um = (core_diam_px / 2.0) * PIXEL_SIZE_UM
    cortical_thickness_um = max(0.0, org_radius_um - core_radius_um)

    # 3. Neural rosettes inside cortical ring
    ring_mask = organoid_mask & (~core_mask)
    green_smooth = _gaussian_blur_2d(green, sigma=3.5)
    rosette_coords = np.empty((0, 2), dtype=int)
    if np.any(ring_mask):
        ring_p78 = float(np.percentile(green_smooth[ring_mask], 78))
        rosette_thresh = max(ring_p78, 95.0 if not sensitivity_boost else 78.0)
        rosette_coords = _peak_local_max(
            green_smooth,
            min_distance=24,
            threshold_abs=rosette_thresh,
            mask=ring_mask,
        )

    # 4. Neurite outgrowth & skeletonization
    tophat_g = _white_tophat(green, radius=4)
    neurite_zone = ~core_mask
    th_vals = tophat_g[neurite_zone]
    th_thresh = max(float(np.percentile(th_vals, 94.5 if not sensitivity_boost else 92.0)), 18.0)
    neurite_bin = neurite_zone & (tophat_g > th_thresh)
    neurite_bin = _remove_small_objects(neurite_bin, min_size=10)
    neurite_skel = _skeletonize(neurite_bin)

    skel_px = int(np.sum(neurite_skel))
    neurite_length_um = float(skel_px * PIXEL_SIZE_UM)

    skel_u8 = neurite_skel.astype(np.uint8)
    neighbor_count = np.zeros_like(skel_u8)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            shifted = np.pad(skel_u8, 1, mode="constant")[1 + dy : 1 + dy + skel_u8.shape[0], 1 + dx : 1 + dx + skel_u8.shape[1]]
            neighbor_count += shifted

    branch_mask = neurite_skel & (neighbor_count >= 3)
    _, branch_points = _label_components(branch_mask)
    neurite_density_index = float(skel_px / max(org_area, 1) * 100.0)

    # 5. Apoptosis puncta (Cleaved Caspase-3 in red channel)
    if not is_grayscale:
        tophat_r = _white_tophat(red, radius=5)
        ref_vals = tophat_r[organoid_mask] if np.any(organoid_mask) else tophat_r
        puncta_thresh = max(float(np.percentile(ref_vals, 96.0)), 32.0)
        puncta_bin = organoid_mask & (tophat_r > puncta_thresh)
        puncta_bin = _remove_small_objects(puncta_bin, min_size=4)
        puncta_lbl, n_puncta = _label_components(puncta_bin)
        puncta_props = _regionprops(puncta_lbl, n_puncta)
        apoptosis_puncta_count = len(puncta_props)
        apoptosis_area_ratio = float(np.sum((red > 115.0) & organoid_mask) / max(org_area, 1))
    else:
        puncta_props = []
        apoptosis_puncta_count = 0
        apoptosis_area_ratio = 0.0

    mean_neural = float(np.mean(green[organoid_mask])) if np.any(organoid_mask) else 0.0
    mean_apop = float(np.mean(red[organoid_mask])) if np.any(organoid_mask) else 0.0

    metrics = MorphologyMetrics(
        organoid_area_px=org_area,
        organoid_diameter_um=round(eq_diameter_px * PIXEL_SIZE_UM, 1),
        circularity=round(circularity, 3),
        necrotic_core_area_px=core_area,
        necrotic_core_ratio=round(core_ratio, 3),
        cortical_ring_thickness_um=round(cortical_thickness_um, 1),
        rosette_count=int(len(rosette_coords)),
        neurite_length_um=round(neurite_length_um, 1),
        neurite_branch_points=branch_points,
        neurite_density_index=round(neurite_density_index, 2),
        apoptosis_puncta_count=apoptosis_puncta_count,
        apoptosis_area_ratio=round(apoptosis_area_ratio, 3),
        mean_neural_intensity=round(mean_neural, 1),
        mean_apoptosis_intensity=round(mean_apop, 1),
    )

    overlay_paths: dict[str, str] = {}
    if overlay_dir is not None:
        overlay_paths = _render_overlays(
            rgb=rgb,
            organoid_mask=organoid_mask,
            core_mask=core_mask,
            rosette_coords=rosette_coords,
            neurite_skel=neurite_skel,
            branch_mask=branch_mask,
            puncta_props=puncta_props,
            overlay_dir=overlay_dir,
            well_id=well_id,
        )

    return metrics, overlay_paths


def _mask_outline(mask: np.ndarray, thickness: int = 2) -> np.ndarray:
    return _binary_dilate(mask, radius=thickness) & (~mask)


def _render_overlays(
    rgb: np.ndarray,
    organoid_mask: np.ndarray,
    core_mask: np.ndarray,
    rosette_coords: np.ndarray,
    neurite_skel: np.ndarray,
    branch_mask: np.ndarray,
    puncta_props: list[ComponentProp],
    overlay_dir: Path,
    well_id: str,
) -> dict[str, str]:
    """Render raw, tissue-mask, neurite-skeleton, and full composite overlays."""
    overlay_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    raw_path = overlay_dir / f"{well_id}_raw.png"
    Image.fromarray(rgb, mode="RGB").save(raw_path)
    paths["raw"] = raw_path.name

    org_outline = _mask_outline(organoid_mask, thickness=2)
    core_outline = _mask_outline(core_mask, thickness=2)

    tissue_arr = rgb.copy()
    tissue_arr[core_mask] = np.clip(
        0.65 * tissue_arr[core_mask] + 0.35 * np.array([255, 165, 30]), 0, 255
    ).astype(np.uint8)
    tissue_arr[org_outline] = [56, 189, 248]
    tissue_arr[core_outline] = [251, 146, 60]
    tissue_img = Image.fromarray(tissue_arr, mode="RGB")
    draw_t = ImageDraw.Draw(tissue_img)
    for ry, rx in rosette_coords:
        draw_t.ellipse((int(rx) - 11, int(ry) - 11, int(rx) + 11, int(ry) + 11), outline=(232, 121, 249), width=2)
    tissue_path = overlay_dir / f"{well_id}_tissue.png"
    tissue_img.save(tissue_path)
    paths["tissue"] = tissue_path.name

    neurite_arr = (rgb * 0.55).astype(np.uint8)
    skel_thick = _binary_dilate(neurite_skel, radius=1)
    neurite_arr[skel_thick] = [74, 222, 128]
    branch_thick = _binary_dilate(branch_mask, radius=2)
    neurite_arr[branch_thick] = [250, 204, 21]
    neurite_path = overlay_dir / f"{well_id}_neurites.png"
    Image.fromarray(neurite_arr, mode="RGB").save(neurite_path)
    paths["neurites"] = neurite_path.name

    comb_arr = tissue_arr.copy()
    comb_arr[skel_thick] = [74, 222, 128]
    comb_arr[branch_thick] = [250, 204, 21]
    comb_img = Image.fromarray(comb_arr, mode="RGB")
    draw_c = ImageDraw.Draw(comb_img)
    for ry, rx in rosette_coords:
        draw_c.ellipse((int(rx) - 11, int(ry) - 11, int(rx) + 11, int(ry) + 11), outline=(232, 121, 249), width=2)
    for p in puncta_props[:120]:
        py, px = p.centroid
        draw_c.ellipse((int(px) - 5, int(py) - 5, int(px) + 5, int(py) + 5), outline=(244, 63, 94), width=1)
    comb_path = overlay_dir / f"{well_id}_combined.png"
    comb_img.save(comb_path)
    paths["combined"] = comb_path.name

    return paths
