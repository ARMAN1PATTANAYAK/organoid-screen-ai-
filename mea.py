"""16-channel Micro-Electrode Array (MEA) electrophysiology spike & synchrony analyzer."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .models import MEAMetrics

N_ELECTRODES = 16


def _load_spike_csv(csv_path: str | Path) -> tuple[dict[int, np.ndarray], float]:
    """Load spike timestamps per electrode from CSV (timestamp_s, electrode_id[, amplitude_uv])."""
    spikes_by_elec: dict[int, list[float]] = {i: [] for i in range(N_ELECTRODES)}
    max_t = 0.0
    with Path(csv_path).open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            t = float(row["timestamp_s"])
            e_id = int(row["electrode_id"]) % N_ELECTRODES
            spikes_by_elec[e_id].append(t)
            if t > max_t:
                max_t = t

    duration_s = max(30.0, float(np.ceil(max_t))) if max_t > 0 else 30.0
    arrays = {k: np.sort(np.asarray(v, dtype=np.float64)) for k, v in spikes_by_elec.items()}
    return arrays, duration_s


def _detect_bursts(spike_times: np.ndarray, max_isi_s: float = 0.08, min_spikes: int = 4) -> list[tuple[float, float]]:
    """Detect burst intervals via max-ISI clustering."""
    if spike_times.size < min_spikes:
        return []
    isis = np.diff(spike_times)
    bursts: list[tuple[float, float]] = []
    start_idx: int | None = None

    for idx, isi in enumerate(isis):
        if isi <= max_isi_s:
            if start_idx is None:
                start_idx = idx
        else:
            if start_idx is not None:
                count = (idx - start_idx) + 1
                if count >= min_spikes:
                    bursts.append((float(spike_times[start_idx]), float(spike_times[idx])))
                start_idx = None

    if start_idx is not None:
        count = (len(spike_times) - start_idx)
        if count >= min_spikes:
            bursts.append((float(spike_times[start_idx]), float(spike_times[-1])))

    return bursts


def _network_synchrony(spikes_by_elec: dict[int, np.ndarray], duration_s: float, bin_s: float = 0.1) -> float:
    """Compute mean pairwise binned firing correlation across active electrodes (0..1)."""
    n_bins = max(10, int(round(duration_s / bin_s)))
    edges = np.linspace(0.0, duration_s, n_bins + 1)
    active_vecs: list[np.ndarray] = []

    for e_id in range(N_ELECTRODES):
        st = spikes_by_elec[e_id]
        if st.size >= 3:
            hist, _ = np.histogram(st, bins=edges)
            if np.std(hist) > 1e-6:
                active_vecs.append(hist.astype(np.float64))

    if len(active_vecs) < 2:
        return 0.0

    mat = np.vstack(active_vecs)
    corr = np.corrcoef(mat)
    upper_idx = np.triu_indices_from(corr, k=1)
    vals = corr[upper_idx]
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 0.0
    return float(np.clip(np.mean(vals), 0.0, 1.0))


def _summarize_recording(spikes_by_elec: dict[int, np.ndarray], duration_s: float) -> dict:
    mfrs: list[float] = []
    active_count = 0
    all_isis: list[np.ndarray] = []
    burst_counts = 0
    burst_durations_ms: list[float] = []

    for e_id in range(N_ELECTRODES):
        st = spikes_by_elec[e_id]
        rate = float(st.size / duration_s)
        mfrs.append(rate)
        if st.size >= 3:
            active_count += 1
            isis = np.diff(st)
            if isis.size > 0:
                all_isis.append(isis)
            bursts = _detect_bursts(st)
            burst_counts += len(bursts)
            for b_start, b_end in bursts:
                burst_durations_ms.append((b_end - b_start) * 1000.0)

    mean_mfr = float(np.mean(mfrs))
    burst_rate_bpm = float((burst_counts / max(active_count, 1)) * (60.0 / duration_s))
    mean_burst_ms = float(np.mean(burst_durations_ms)) if burst_durations_ms else 0.0

    if all_isis:
        concat_isi = np.concatenate(all_isis)
        isi_cv = float(np.std(concat_isi) / max(float(np.mean(concat_isi)), 1e-6))
    else:
        isi_cv = 0.0

    synchrony = _network_synchrony(spikes_by_elec, duration_s)

    # 4x4 electrode grid MFR
    grid = [
        [round(mfrs[r * 4 + c], 2) for c in range(4)]
        for r in range(4)
    ]

    # Compact raster slice (first 15 seconds for UI visualization)
    raster = [
        [round(float(t), 3) for t in spikes_by_elec[e_id] if t <= 15.0][:80]
        for e_id in range(N_ELECTRODES)
    ]

    return {
        "mfr": mean_mfr,
        "burst_rate_bpm": burst_rate_bpm,
        "mean_burst_ms": mean_burst_ms,
        "isi_cv": isi_cv,
        "synchrony": synchrony,
        "active_count": active_count,
        "grid": grid,
        "raster": raster,
    }


def analyze_mea_pair(baseline_csv: str | Path | None, post_csv: str | Path | None) -> MEAMetrics | None:
    """Analyze baseline vs post-treatment 16-channel MEA spike trains."""
    if post_csv is None:
        return None

    post_spikes, post_dur = _load_spike_csv(post_csv)
    post = _summarize_recording(post_spikes, post_dur)

    if baseline_csv is not None and Path(baseline_csv).exists():
        base_spikes, base_dur = _load_spike_csv(baseline_csv)
        base = _summarize_recording(base_spikes, base_dur)
    else:
        base = post

    def pct_change(new_val: float, old_val: float) -> float:
        if old_val <= 1e-6:
            return 100.0 if new_val > 0.1 else 0.0
        return float(((new_val - old_val) / old_val) * 100.0)

    return MEAMetrics(
        baseline_mfr_hz=round(base["mfr"], 2),
        post_mfr_hz=round(post["mfr"], 2),
        mfr_change_pct=round(pct_change(post["mfr"], base["mfr"]), 1),
        baseline_burst_rate_bpm=round(base["burst_rate_bpm"], 1),
        post_burst_rate_bpm=round(post["burst_rate_bpm"], 1),
        burst_rate_change_pct=round(pct_change(post["burst_rate_bpm"], base["burst_rate_bpm"]), 1),
        mean_burst_duration_ms=round(post["mean_burst_ms"], 1),
        isi_cv=round(post["isi_cv"], 2),
        baseline_synchrony=round(base["synchrony"], 3),
        post_synchrony=round(post["synchrony"], 3),
        synchrony_change_pct=round(pct_change(post["synchrony"], base["synchrony"]), 1),
        active_electrode_fraction=round(post["active_count"] / N_ELECTRODES, 2),
        electrode_mfr_grid=post["grid"],
        raster_baseline=base["raster"],
        raster_post=post["raster"],
    )
