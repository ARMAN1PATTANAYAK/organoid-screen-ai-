"""Synthetic brain organoid microscopy + 16-channel MEA dataset generator."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .models import PlateManifest, WellMetadata

PIXEL_SIZE_UM = 2.5
IMAGE_SIZE = 512


def _draw_branching_neurite(
    arr: np.ndarray,
    start_x: float,
    start_y: float,
    angle: float,
    length: float,
    depth: int,
    intensity: float,
    rng: np.random.Generator,
    blebbing: bool = False,
) -> None:
    """Recursively draw realistic curving/branching neurite arbors onto a 2D float array."""
    if depth <= 0 or length < 4.0:
        return

    steps = max(4, int(length / 3.0))
    x, y = start_x, start_y
    cur_angle = angle
    step_len = length / steps
    h, w = arr.shape

    for i in range(steps):
        cur_angle += float(rng.normal(0.0, 0.16))
        nx = x + math.cos(cur_angle) * step_len
        ny = y + math.sin(cur_angle) * step_len

        # Rasterize segment via linear interpolation
        pts = max(2, int(math.hypot(nx - x, ny - y) * 2))
        for t in np.linspace(0.0, 1.0, pts):
            px = int(round(x + (nx - x) * t))
            py = int(round(y + (ny - y) * t))
            if 1 <= px < w - 1 and 1 <= py < h - 1:
                val = intensity * (0.65 + 0.35 * rng.random())
                if blebbing and (i % 3 == 0):
                    # Neurite beading/fragmentation under early stress
                    arr[py - 1 : py + 2, px - 1 : px + 2] = np.maximum(
                        arr[py - 1 : py + 2, px - 1 : px + 2], val * 1.15
                    )
                elif not blebbing:
                    arr[py, px] = max(arr[py, px], val)
                    arr[py - 1 : py + 2, px - 1 : px + 2] = np.maximum(
                        arr[py - 1 : py + 2, px - 1 : px + 2], val * 0.55
                    )

        x, y = nx, ny

        # Occasional lateral branch
        if depth > 1 and i == steps // 2 and rng.random() < 0.72:
            branch_sign = 1.0 if rng.random() < 0.5 else -1.0
            _draw_branching_neurite(
                arr,
                x,
                y,
                cur_angle + branch_sign * float(rng.uniform(0.4, 0.85)),
                length * float(rng.uniform(0.55, 0.75)),
                depth - 1,
                intensity * 0.88,
                rng,
                blebbing=blebbing,
            )

    if depth > 1 and rng.random() < 0.85:
        _draw_branching_neurite(
            arr,
            x,
            y,
            cur_angle + float(rng.uniform(-0.35, 0.35)),
            length * float(rng.uniform(0.6, 0.8)),
            depth - 1,
            intensity * 0.9,
            rng,
            blebbing=blebbing,
        )


def _generate_organoid_image(
    out_path: Path,
    seed: int,
    organoid_radius: float,
    core_ratio: float,
    rosette_count: int,
    neurite_count: int,
    neurite_length: float,
    neurite_depth: int,
    neural_signal: float,
    apoptosis_puncta: int,
    core_apoptosis: float,
    blebbing: bool = False,
    blur_sigma: float = 0.0,
    add_debris: bool = False,
) -> None:
    """Generate a synthetic 3-channel (R=Caspase3, G=MAP2/TUJ1, B=DAPI/Structure) organoid image."""
    rng = np.random.default_rng(seed)
    h = w = IMAGE_SIZE
    yy, xx = np.mgrid[0:h, 0:w]
    cx = w / 2.0 + float(rng.uniform(-12, 12))
    cy = h / 2.0 + float(rng.uniform(-12, 12))

    # Irregular organic organoid boundary using angular harmonics
    dx = xx - cx
    dy = yy - cy
    dist = np.hypot(dx, dy)
    theta = np.arctan2(dy, dx)
    boundary_mod = (
        1.0
        + 0.06 * np.sin(3 * theta + rng.uniform(0, 6.28))
        + 0.04 * np.cos(5 * theta + rng.uniform(0, 6.28))
        + 0.025 * np.sin(7 * theta + rng.uniform(0, 6.28))
    )
    eff_radius = organoid_radius * boundary_mod
    organoid_mask = dist <= eff_radius
    core_radius = eff_radius * core_ratio
    core_mask = dist <= core_radius
    ring_mask = organoid_mask & (~core_mask)

    # Background + subtle cellular texture
    blue = np.zeros((h, w), dtype=np.float32) + rng.normal(8.0, 2.0, (h, w))
    green = np.zeros((h, w), dtype=np.float32) + rng.normal(7.0, 2.0, (h, w))
    red = np.zeros((h, w), dtype=np.float32) + rng.normal(6.0, 1.8, (h, w))

    # Organoid DAPI / structural tissue mass
    radial_profile = np.clip(1.0 - (dist / (eff_radius + 1e-6)) ** 2, 0.0, 1.0)
    texture = rng.normal(0.0, 12.0, (h, w))
    blue[organoid_mask] += 95.0 + 75.0 * radial_profile[organoid_mask] + texture[organoid_mask]
    # Denser cortical ring vs slightly darker hypoxic core
    blue[ring_mask] += 35.0
    blue[core_mask] -= 42.0

    # Neural MAP2/TUJ1 baseline fluorescence in cortical ring
    green[ring_mask] += 52.0 * neural_signal + 25.0 * radial_profile[ring_mask]
    green[core_mask] += 18.0 * neural_signal

    # Neural rosettes (ventricular zone ring structures inside cortical ring)
    rosette_angles = np.linspace(0, 2 * math.pi, max(1, rosette_count), endpoint=False)
    rosette_angles += rng.uniform(-0.25, 0.25, size=rosette_angles.shape)
    for ang in rosette_angles[:rosette_count]:
        r_dist = organoid_radius * float(rng.uniform(max(core_ratio + 0.14, 0.45), 0.78))
        rx = cx + r_dist * math.cos(float(ang))
        ry = cy + r_dist * math.sin(float(ang))
        r_d = np.hypot(xx - rx, yy - ry)
        rosette_ring = np.exp(-((r_d - 10.5) ** 2) / (2 * 4.2**2))
        green += 135.0 * neural_signal * rosette_ring
        blue += 70.0 * rosette_ring

    # Branching neurite outgrowths from cortical rim and internal tracts
    neurite_canvas = np.zeros((h, w), dtype=np.float32)
    for i in range(neurite_count):
        ang = (2 * math.pi * i / max(1, neurite_count)) + float(rng.uniform(-0.18, 0.18))
        start_r = organoid_radius * float(rng.uniform(0.75, 0.98))
        sx = cx + start_r * math.cos(ang)
        sy = cy + start_r * math.sin(ang)
        _draw_branching_neurite(
            neurite_canvas,
            sx,
            sy,
            ang + float(rng.uniform(-0.3, 0.3)),
            neurite_length * float(rng.uniform(0.8, 1.2)),
            neurite_depth,
            195.0 * neural_signal,
            rng,
            blebbing=blebbing,
        )
    green = np.maximum(green, neurite_canvas)

    # Apoptosis / Cleaved Caspase-3 staining (core + puncta)
    if core_apoptosis > 0:
        core_glow = np.exp(-(dist**2) / (2 * max(12.0, organoid_radius * core_ratio * 0.85) ** 2))
        red += core_apoptosis * 165.0 * core_glow

    for _ in range(apoptosis_puncta):
        r_p = organoid_radius * float(rng.uniform(0.08, 0.95))
        a_p = float(rng.uniform(0, 2 * math.pi))
        px = cx + r_p * math.cos(a_p)
        py = cy + r_p * math.sin(a_p)
        p_rad = float(rng.uniform(2.0, 4.3))
        p_dist = np.hypot(xx - px, yy - py)
        red += float(rng.uniform(140.0, 235.0)) * np.exp(-(p_dist**2) / (2 * (p_rad / 1.5) ** 2))

    # Optional bright debris artifact in corner for QC challenge
    if add_debris:
        debris_dist = np.hypot(xx - 68.0, yy - 74.0)
        debris_mask = debris_dist < 26.0
        red[debris_mask] += 210.0
        green[debris_mask] += 195.0
        blue[debris_mask] += 225.0

    rgb = np.stack(
        [
            np.clip(red, 0, 255),
            np.clip(green, 0, 255),
            np.clip(blue, 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)

    img = Image.fromarray(rgb, mode="RGB")
    if blur_sigma > 0:
        img = img.filter(ImageFilter.GaussianBlur(radius=blur_sigma))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def _generate_mea_recording(
    out_path: Path,
    seed: int,
    duration_s: float,
    mean_rate_hz: float,
    burst_prob: float,
    synchrony: float,
    active_fraction: float,
    erratic_bursting: bool = False,
) -> None:
    """Generate realistic 16-electrode spike-train CSV (timestamp_s, electrode_id, amplitude_uv)."""
    rng = np.random.default_rng(seed)
    n_electrodes = 16
    active_count = max(1, int(round(n_electrodes * active_fraction)))
    active_ids = sorted(rng.choice(n_electrodes, size=active_count, replace=False).tolist())

    rows: list[tuple[float, int, float]] = []

    # Generate network-wide burst windows governed by synchrony & burst_prob
    n_burst_events = max(0, int(round(duration_s * burst_prob)))
    burst_centers = sorted(rng.uniform(0.6, duration_s - 0.6, size=n_burst_events).tolist())

    for e_id in active_ids:
        # Tonic background Poisson spikes
        tonic_rate = mean_rate_hz * (0.45 if n_burst_events > 0 else 0.95)
        n_tonic = rng.poisson(max(0.05, tonic_rate * duration_s))
        tonic_times = rng.uniform(0.02, duration_s - 0.02, size=n_tonic)
        for t in tonic_times:
            amp = float(rng.normal(-58.0, 12.0))
            rows.append((float(t), e_id, amp))

        # Synchronized or erratic burst spikes
        for bc in burst_centers:
            if rng.random() > (0.25 + 0.75 * synchrony):
                continue
            jitter = rng.normal(0.0, 0.025 if not erratic_bursting else 0.09)
            n_in_burst = rng.integers(5, 11) if not erratic_bursting else rng.integers(9, 20)
            burst_span = rng.uniform(0.12, 0.26) if not erratic_bursting else rng.uniform(0.08, 0.16)
            for k in range(int(n_in_burst)):
                t = bc + jitter + (k / max(1, n_in_burst)) * burst_span + float(rng.normal(0, 0.008))
                if 0.01 < t < duration_s - 0.01:
                    amp = float(rng.normal(-74.0 if not erratic_bursting else -92.0, 14.0))
                    rows.append((t, e_id, amp))

    rows.sort(key=lambda r: r[0])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp_s", "electrode_id", "amplitude_uv"])
        for t, e_id, amp in rows:
            writer.writerow([f"{t:.4f}", e_id, f"{amp:.2f}"])


def ensure_sample_plate(data_dir: Path) -> PlateManifest:
    """Create (or load if present) the benchmark 9-well CNS drug screening dataset."""
    manifest_path = data_dir / "manifest.json"
    if manifest_path.exists():
        return PlateManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))

    img_dir = data_dir / "images"
    mea_dir = data_dir / "mea"
    img_dir.mkdir(parents=True, exist_ok=True)
    mea_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        {
            "well_id": "A1",
            "compound": "DMSO Vehicle",
            "concentration_um": 0.1,
            "role": "vehicle_control",
            "replicate": 1,
            "notes": "Baseline vehicle control organoid (DIV 65)",
            "img": dict(
                seed=101,
                organoid_radius=134.0,
                core_ratio=0.30,
                rosette_count=5,
                neurite_count=26,
                neurite_length=48.0,
                neurite_depth=3,
                neural_signal=0.88,
                apoptosis_puncta=14,
                core_apoptosis=0.18,
            ),
            "mea_base": dict(seed=201, mean_rate_hz=2.3, burst_prob=0.28, synchrony=0.58, active_fraction=0.82),
            "mea_post": dict(seed=301, mean_rate_hz=2.25, burst_prob=0.27, synchrony=0.57, active_fraction=0.82),
        },
        {
            "well_id": "A2",
            "compound": "DMSO Vehicle",
            "concentration_um": 0.1,
            "role": "vehicle_control",
            "replicate": 2,
            "notes": "Baseline vehicle control replicate",
            "img": dict(
                seed=102,
                organoid_radius=131.0,
                core_ratio=0.31,
                rosette_count=5,
                neurite_count=24,
                neurite_length=45.0,
                neurite_depth=3,
                neural_signal=0.85,
                apoptosis_puncta=16,
                core_apoptosis=0.20,
            ),
            "mea_base": dict(seed=202, mean_rate_hz=2.2, burst_prob=0.27, synchrony=0.55, active_fraction=0.80),
            "mea_post": dict(seed=302, mean_rate_hz=2.18, burst_prob=0.26, synchrony=0.56, active_fraction=0.80),
        },
        {
            "well_id": "A3",
            "compound": "Rotenone",
            "concentration_um": 10.0,
            "role": "positive_toxin",
            "replicate": 1,
            "notes": "Positive neurotoxicity control (mitochondrial complex I inhibitor)",
            "img": dict(
                seed=103,
                organoid_radius=98.0,
                core_ratio=0.62,
                rosette_count=1,
                neurite_count=9,
                neurite_length=20.0,
                neurite_depth=1,
                neural_signal=0.42,
                apoptosis_puncta=96,
                core_apoptosis=0.92,
                blebbing=True,
            ),
            "mea_base": dict(seed=203, mean_rate_hz=2.3, burst_prob=0.28, synchrony=0.56, active_fraction=0.82),
            "mea_post": dict(seed=303, mean_rate_hz=0.28, burst_prob=0.0, synchrony=0.10, active_fraction=0.25),
        },
        {
            "well_id": "B1",
            "compound": "NEU-104",
            "concentration_um": 5.0,
            "role": "candidate",
            "replicate": 1,
            "notes": "BDNF-mimetic neurotrophic lead candidate",
            "img": dict(
                seed=104,
                organoid_radius=146.0,
                core_ratio=0.22,
                rosette_count=8,
                neurite_count=42,
                neurite_length=66.0,
                neurite_depth=3,
                neural_signal=1.18,
                apoptosis_puncta=7,
                core_apoptosis=0.08,
            ),
            "mea_base": dict(seed=204, mean_rate_hz=2.15, burst_prob=0.26, synchrony=0.54, active_fraction=0.80),
            "mea_post": dict(seed=304, mean_rate_hz=3.45, burst_prob=0.46, synchrony=0.84, active_fraction=0.95),
        },
        {
            "well_id": "B2",
            "compound": "NEU-104",
            "concentration_um": 5.0,
            "role": "candidate",
            "replicate": 2,
            "notes": "BDNF-mimetic lead candidate replicate",
            "img": dict(
                seed=105,
                organoid_radius=144.0,
                core_ratio=0.23,
                rosette_count=7,
                neurite_count=40,
                neurite_length=64.0,
                neurite_depth=3,
                neural_signal=1.15,
                apoptosis_puncta=9,
                core_apoptosis=0.10,
            ),
            "mea_base": dict(seed=205, mean_rate_hz=2.25, burst_prob=0.27, synchrony=0.56, active_fraction=0.82),
            "mea_post": dict(seed=305, mean_rate_hz=3.55, burst_prob=0.48, synchrony=0.82, active_fraction=0.94),
        },
        {
            "well_id": "B3",
            "compound": "NEU-104",
            "concentration_um": 5.0,
            "role": "qc_challenge",
            "replicate": 3,
            "notes": "Out-of-focus Z-plane + corner debris artifact (tests autonomous QC loop)",
            "img": dict(
                seed=106,
                organoid_radius=142.0,
                core_ratio=0.24,
                rosette_count=7,
                neurite_count=38,
                neurite_length=61.0,
                neurite_depth=3,
                neural_signal=1.12,
                apoptosis_puncta=8,
                core_apoptosis=0.10,
                blur_sigma=3.2,
                add_debris=True,
            ),
            "mea_base": dict(seed=206, mean_rate_hz=2.20, burst_prob=0.26, synchrony=0.55, active_fraction=0.80),
            "mea_post": dict(seed=306, mean_rate_hz=3.30, burst_prob=0.44, synchrony=0.80, active_fraction=0.94),
        },
        {
            "well_id": "C1",
            "compound": "CMP-782",
            "concentration_um": 1.0,
            "role": "candidate",
            "replicate": 1,
            "notes": "Allosteric AMPA modulator - low dose",
            "img": dict(
                seed=107,
                organoid_radius=136.0,
                core_ratio=0.28,
                rosette_count=6,
                neurite_count=30,
                neurite_length=53.0,
                neurite_depth=3,
                neural_signal=0.96,
                apoptosis_puncta=13,
                core_apoptosis=0.15,
            ),
            "mea_base": dict(seed=207, mean_rate_hz=2.25, burst_prob=0.27, synchrony=0.55, active_fraction=0.80),
            "mea_post": dict(seed=307, mean_rate_hz=2.75, burst_prob=0.34, synchrony=0.66, active_fraction=0.88),
        },
        {
            "well_id": "C2",
            "compound": "CMP-782",
            "concentration_um": 10.0,
            "role": "candidate",
            "replicate": 1,
            "notes": "Allosteric AMPA modulator - optimal therapeutic dose",
            "img": dict(
                seed=108,
                organoid_radius=142.0,
                core_ratio=0.24,
                rosette_count=7,
                neurite_count=37,
                neurite_length=60.0,
                neurite_depth=3,
                neural_signal=1.10,
                apoptosis_puncta=11,
                core_apoptosis=0.13,
            ),
            "mea_base": dict(seed=208, mean_rate_hz=2.20, burst_prob=0.27, synchrony=0.56, active_fraction=0.82),
            "mea_post": dict(seed=308, mean_rate_hz=3.35, burst_prob=0.43, synchrony=0.78, active_fraction=0.94),
        },
        {
            "well_id": "C3",
            "compound": "CMP-782",
            "concentration_um": 50.0,
            "role": "candidate",
            "replicate": 1,
            "notes": "Allosteric AMPA modulator - high dose (hidden functional hyperexcitability)",
            "img": dict(
                seed=109,
                organoid_radius=134.0,
                core_ratio=0.31,
                rosette_count=5,
                neurite_count=26,
                neurite_length=46.0,
                neurite_depth=3,
                neural_signal=0.90,
                apoptosis_puncta=25,
                core_apoptosis=0.26,
                blebbing=False,
            ),
            "mea_base": dict(seed=209, mean_rate_hz=2.25, burst_prob=0.28, synchrony=0.56, active_fraction=0.82),
            "mea_post": dict(
                seed=309,
                mean_rate_hz=6.95,
                burst_prob=0.85,
                synchrony=0.26,
                active_fraction=0.94,
                erratic_bursting=True,
            ),
        },
    ]

    wells: list[WellMetadata] = []
    for sp in specs:
        wid = sp["well_id"]
        img_file = img_dir / f"{wid}.png"
        mea_base_file = mea_dir / f"{wid}_baseline.csv"
        mea_post_file = mea_dir / f"{wid}_post.csv"

        _generate_organoid_image(img_file, **sp["img"])
        _generate_mea_recording(mea_base_file, duration_s=30.0, **sp["mea_base"])
        _generate_mea_recording(mea_post_file, duration_s=30.0, **sp["mea_post"])

        wells.append(
            WellMetadata(
                well_id=wid,
                compound=sp["compound"],
                concentration_um=sp["concentration_um"],
                role=sp["role"],
                replicate=sp["replicate"],
                image_path=str(img_file),
                mea_baseline_path=str(mea_base_file),
                mea_post_path=str(mea_post_file),
                notes=sp["notes"],
            )
        )

    manifest = PlateManifest(
        plate_id="CNS-ORG-2026-01",
        assay_name="iPSC Cortical Organoid Neuroprotection & Seizure Liability Screen",
        organoid_line="WTC11-NGN2 Cortical Organoid",
        div_age_days=65,
        wells=wells,
    )
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest
