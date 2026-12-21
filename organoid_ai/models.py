"""Pydantic data models for the Brain Organoid Drug Screening platform."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class WellMetadata(BaseModel):
    """Metadata describing a single organoid well in a screening plate."""

    well_id: str
    compound: str
    concentration_um: float = 0.0
    role: Literal["vehicle_control", "positive_toxin", "candidate", "qc_challenge"] = "candidate"
    replicate: int = 1
    image_path: str
    mea_baseline_path: str | None = None
    mea_post_path: str | None = None
    notes: str = ""


class PlateManifest(BaseModel):
    """Manifest for a multi-well screening plate."""

    plate_id: str
    assay_name: str
    organoid_line: str
    div_age_days: int
    wells: list[WellMetadata]


class QCMetrics(BaseModel):
    """Quality-control metrics for microscopy and MEA signals."""

    sharpness_score: float
    snr_db: float
    saturation_fraction: float
    debris_artifact_score: float
    mea_active_electrodes: int
    status: Literal["PASS", "RECOVERED", "FAIL"]
    flags: list[str] = Field(default_factory=list)
    recovery_applied: str | None = None


class MorphologyMetrics(BaseModel):
    """Quantitative morphometric measurements extracted from organoid microscopy."""

    organoid_area_px: int
    organoid_diameter_um: float
    circularity: float
    necrotic_core_area_px: int
    necrotic_core_ratio: float
    cortical_ring_thickness_um: float
    rosette_count: int
    neurite_length_um: float
    neurite_branch_points: int
    neurite_density_index: float
    apoptosis_puncta_count: int
    apoptosis_area_ratio: float
    mean_neural_intensity: float
    mean_apoptosis_intensity: float


class MEAMetrics(BaseModel):
    """Electrophysiology metrics from 16-channel MEA spike trains."""

    baseline_mfr_hz: float
    post_mfr_hz: float
    mfr_change_pct: float
    baseline_burst_rate_bpm: float
    post_burst_rate_bpm: float
    burst_rate_change_pct: float
    mean_burst_duration_ms: float
    isi_cv: float
    baseline_synchrony: float
    post_synchrony: float
    synchrony_change_pct: float
    active_electrode_fraction: float
    electrode_mfr_grid: list[list[float]]
    raster_baseline: list[list[float]]
    raster_post: list[list[float]]


class AgentStep(BaseModel):
    """Traceable reasoning and decision entry produced by an agent."""

    step_index: int
    agent: str
    well_id: str
    action: str
    observation: str
    decision: str
    status: Literal["info", "retry", "recovered", "warning", "critical"] = "info"


class WellAssessment(BaseModel):
    """Complete multimodal evaluation of a single well."""

    well_id: str
    compound: str
    concentration_um: float
    role: str
    qc: QCMetrics
    morphology: MorphologyMetrics
    mea: MEAMetrics | None = None
    efficacy_score: float
    toxicity_score: float
    morphology_delta_vs_vehicle_pct: float
    functional_delta_vs_vehicle_pct: float
    classification: Literal[
        "HIGH_EFFICACY_LEAD",
        "MODERATE_EFFICACY",
        "VEHICLE_BASELINE",
        "HYPEREXCITABLE_LIABILITY",
        "NEUROTOXIC",
        "INCONCLUSIVE_QC",
    ]
    cross_modal_alerts: list[str] = Field(default_factory=list)
    mechanistic_summary: str
    overlays: dict[str, str] = Field(default_factory=dict)


class CompoundSummary(BaseModel):
    """Aggregated compound-level screening summary across doses/replicates."""

    compound: str
    concentrations_tested_um: list[float]
    peak_efficacy_score: float
    peak_efficacy_dose_um: float
    min_toxicity_at_peak_eff: float
    max_toxicity_score: float
    estimated_therapeutic_window: str
    verdict: str


class PlateAnalysisResult(BaseModel):
    """Full plate-level output from the multi-agent screening pipeline."""

    plate_id: str
    assay_name: str
    organoid_line: str
    div_age_days: int
    z_prime_factor: float
    qc_pass_rate_pct: float
    wells_analyzed: int
    wells_recovered: int
    wells_flagged: int
    well_assessments: list[WellAssessment]
    compound_summaries: list[CompoundSummary]
    agent_trace: list[AgentStep]
    executive_summary: str
    report_markdown: str
