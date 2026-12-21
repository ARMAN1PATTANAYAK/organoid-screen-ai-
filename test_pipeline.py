"""End-to-end tests for sample generation, QC recovery, segmentation, MEA analysis, and API."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from organoid_ai.agents import OrganoidScreeningOrchestrator
from organoid_ai.app import app
from organoid_ai.mea import analyze_mea_pair
from organoid_ai.sample_data import ensure_sample_plate


def test_full_agent_pipeline_and_cross_modal_detection(tmp_path: Path) -> None:
    data_dir = tmp_path / "plate"
    overlay_dir = tmp_path / "overlays"
    manifest = ensure_sample_plate(data_dir)
    assert len(manifest.wells) == 9

    orchestrator = OrganoidScreeningOrchestrator(overlay_dir=overlay_dir)
    result = orchestrator.run_plate(manifest)

    assert result.wells_analyzed == 9
    assert result.z_prime_factor > 0.3
    assert result.wells_recovered >= 1  # B3 QC-challenge well should trigger autonomous recovery

    by_id = {w.well_id: w for w in result.well_assessments}

    # Positive lead NEU-104 should score higher efficacy & lower toxicity than Rotenone
    assert by_id["B1"].classification == "HIGH_EFFICACY_LEAD"
    assert by_id["B1"].efficacy_score > by_id["A3"].efficacy_score
    assert by_id["A3"].classification == "NEUROTOXIC"

    # High-dose CMP-782 (C3) should catch cross-modal hyperexcitability liability
    assert by_id["C3"].classification == "HYPEREXCITABLE_LIABILITY"
    assert any("CROSS-MODAL CONFLICT" in alert for alert in by_id["C3"].cross_modal_alerts)

    # QC-challenged B3 should show RECOVERED status and recorded recovery action
    assert by_id["B3"].qc.status == "RECOVERED"
    assert by_id["B3"].qc.recovery_applied is not None

    # All overlay files should exist
    for fname in by_id["B1"].overlays.values():
        assert (overlay_dir / fname).exists()


def test_mea_synchrony_and_burst_detection(tmp_path: Path) -> None:
    data_dir = tmp_path / "plate"
    manifest = ensure_sample_plate(data_dir)
    c3 = next(w for w in manifest.wells if w.well_id == "C3")
    mea = analyze_mea_pair(c3.mea_baseline_path, c3.mea_post_path)
    assert mea is not None
    assert mea.mfr_change_pct > 100.0
    assert mea.synchrony_change_pct < -20.0


def test_upload_rejects_invalid_image() -> None:
    client = TestClient(app)
    resp = client.post(
        "/api/wells/upload",
        data={"well_id": "U1", "compound": "Test", "concentration_um": "10"},
        files={"image": ("bad.txt", b"not an image", "text/plain")},
    )
    assert resp.status_code == 400
    assert "PNG or JPEG" in resp.json()["detail"]


def test_fastapi_endpoints() -> None:
    client = TestClient(app)
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"

    plate_resp = client.get("/api/plate")
    assert plate_resp.status_code == 200
    payload = plate_resp.json()
    assert payload["plate_id"] == "CNS-ORG-2026-01"
    assert len(payload["well_assessments"]) >= 9

    md_resp = client.get("/api/report/markdown")
    assert md_resp.status_code == 200
    assert "CNS Brain Organoid Screening Report" in md_resp.text
