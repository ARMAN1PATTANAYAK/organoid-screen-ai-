# NeuroOrganoid AI — Agentic Brain Organoid Drug Screening Platform

[![CI](https://github.com/ARMAN1PATTANAYAK/organoid-screen-ai-/actions/workflows/ci.yml/badge.svg)](https://github.com/ARMAN1PATTANAYAK/organoid-screen-ai-/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)

An end-to-end **agentic AI platform for CNS drug discovery** that ingests high-content microscopy images of human brain organoids, autonomously segments neural structures, quantifies drug-induced morphological changes, fuses 16-channel Micro-Electrode Array (MEA) electrophysiology recordings, and generates structured efficacy/toxicity dossiers.

---

## Why NeuroOrganoid AI?

Brain organoids model human cortical cytoarchitecture and network electrophysiology far better than 2D monolayers, but **manual microscopy segmentation and cross-modal MEA reconciliation remain major bottlenecks** in CNS drug screening. NeuroOrganoid AI replaces manual multi-week plate review with an autonomous, auditable **4-agent pipeline** that completes plate QC, vision quantification, electrophysiology analysis, and therapeutic-window reporting in seconds.

---

## Multi-Agent Architecture

```mermaid
flowchart LR
    A[Microscopy + 16-ch MEA CSVs] --> B[1. Ingestion & QC Agent]
    B -->|Focus/Debris Fault| R[Autonomous Recovery: Debris ROI Gating + Unsharp Deconvolution]
    R --> C[2. Morphology Vision Agent]
    B -->|QC Pass| C
    C -->|Low Neurite Sensitivity Retry| C
    A --> D[3. Electrophysiology Agent]
    C --> E[4. Multimodal Synthesis & Report Agent]
    D --> E
    E --> F[Plate Z'-Factor + Therapeutic Windows + Cross-Modal Alerts + Markdown Dossier]
```

### Agent Roles

1. **Ingestion & QC Agent (`organoid_ai/vision.py`, `organoid_ai/agents.py`)**
   - Evaluates focus sharpness (Laplacian variance), fluorescence SNR (dB), channel saturation, peripheral debris artifacts, and MEA electrode coverage.
   - Autonomously applies recovery (`peripheral_debris_ROI_masking` + two-stage `unsharp_deconvolution_boost`) on salvageable wells (e.g., `B3`) and logs full decision provenance.
2. **Morphology Vision Agent (`organoid_ai/vision.py`)**
   - Implemented in pure NumPy + Pillow for zero-hassle cross-platform deployment.
   - Segments organoid mass & circularity, hypoxic/necrotic core ratio, cortical ring thickness, neural rosettes (`MAP2/TUJ1`), Zhang–Suen skeletonized neurite arbors & branch points, and `Cleaved Caspase-3` apoptotic puncta.
   - Features an autonomous `sensitivity_boost` retry loop if extracted neurite length underperforms relative to fluorescence intensity.
   - Generates multi-layer PNG overlays (`raw`, `tissue`, `neurites`, `combined`).
3. **Electrophysiology Agent (`organoid_ai/mea.py`)**
   - Analyzes paired baseline vs. post-dose 16-electrode MEA spike-train CSVs (`timestamp_s, electrode_id, amplitude_uv`).
   - Computes Mean Firing Rate (MFR), ISI-clustered burst rate & burst duration, ISI CV, active electrode fraction, and pairwise binned network synchrony.
   - Flags both **functional silencing** and **epileptiform hyperexcitability** (seizure liability).
4. **Multimodal Synthesis & Report Agent (`organoid_ai/agents.py`)**
   - Normalizes all structural and functional readouts against plate `DMSO Vehicle` controls.
   - Computes plate **Z'-factor**, scores **Efficacy (0–100)** and **Toxicity/Liability (0–100)**, estimates **Therapeutic Windows**, and catches **Cross-Modal Conflicts** (e.g., `CMP-782 @ 50 µM` appearing morphologically preserved while inducing MEA epileptiform hyperexcitability and network desynchronization).
   - Exports a structured Markdown screening dossier (`GET /api/report/markdown`).

---

## Benchmark 9-Well Screening Plate (`CNS-ORG-2026-01`)

| Well | Compound | Dose (µM) | Role | Expected Agent Behavior |
|---|---|---:|---|---|
| `A1`, `A2` | DMSO Vehicle | 0.1 | Vehicle Control | Baseline morphological & MEA reference |
| `A3` | Rotenone | 10.0 | Positive Toxin | Marked neurotoxicity, apoptosis & electrical silencing |
| `B1`, `B2` | NEU-104 | 5.0 | Candidate Lead | High neurotrophic outgrowth + synchronized network potentiation |
| `B3` | NEU-104 | 5.0 | QC Challenge | Out-of-focus + corner debris → autonomous QC recovery |
| `C1`–`C3` | CMP-782 | 1.0–50.0 | Dose-Response | Optimal efficacy at 10 µM; **cross-modal seizure liability caught at 50 µM** |

---

## Quick Start

### Option 1: Using `uv` (Recommended)

```bash
uv sync --extra dev
uv run pytest -v
uv run uvicorn organoid_ai.app:app --reload --port 8000
```

### Option 2: Using `pip`

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest -v
uvicorn organoid_ai.app:app --reload --port 8000
```

Open **`http://127.0.0.1:8000`** in your browser to inspect:
- Interactive 9-well plate map & Efficacy vs. Neurotoxicity quadrant plot
- Multi-layer microscopy overlay viewer (`Composite`, `Tissue & Rosettes`, `Neurite Skeleton`, `Raw`)
- 16-channel MEA spike rasters & 4×4 electrode MFR heatmap
- Live autonomous multi-agent decision trace
- Custom microscopy image + MEA CSV upload (`+ Upload Custom Well`)
- Structured Markdown efficacy/toxicity report viewer & `.md` export

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Interactive web dashboard |
| `GET` | `/api/health` | Health check (`{"status": "ok"}`) |
| `GET` | `/api/plate` | Run/fetch cached 4-agent multimodal plate analysis |
| `POST` | `/api/plate/run` | Re-run agent pipeline (`?regenerate_data=true` to regenerate sample plate) |
| `POST` | `/api/wells/upload` | Upload custom organoid image + optional baseline/post MEA CSVs |
| `GET` | `/overlays/{filename}` | Serve generated segmentation overlay PNGs |
| `GET` | `/api/report/markdown` | Download full Markdown screening report |

---

## Project Structure

```text
organoid-screen-ai/
├── .github/workflows/ci.yml   # GitHub Actions pytest workflow
├── organoid_ai/
│   ├── __init__.py
│   ├── agents.py              # 4-agent orchestrator, scoring, Z'-factor & report builder
│   ├── app.py                 # FastAPI backend & REST endpoints
│   ├── mea.py                 # 16-channel MEA spike, burst & synchrony analyzer
│   ├── models.py              # Pydantic schemas for manifests, metrics & traces
│   ├── sample_data.py         # Synthetic multi-channel organoid & MEA plate generator
│   ├── vision.py              # Microscopy QC, recovery, segmentation & overlay renderer
│   └── static/
│       ├── index.html         # Dashboard UI
│       ├── styles.css         # Dark-mode biomedical workstation styling
│       └── app.js             # Plate grid, canvas quadrant/raster plots & API client
├── tests/
│   └── test_pipeline.py       # End-to-end agent, MEA & FastAPI integration tests
├── .gitignore
├── LICENSE
├── pyproject.toml
└── README.md
```

---

## License

MIT — see [LICENSE](LICENSE).
