# Contributing to NeuroOrganoid AI

Thank you for your interest in contributing!

## Development Setup

```bash
uv sync --extra dev
uv run pytest -v
```

## Running the Local Server

```bash
uv run uvicorn organoid_ai.app:app --reload --port 8000
```

## Pull Request Checklist

1. Ensure `uv run pytest -v` passes with zero failures.
2. Keep computer vision pipelines dependency-light (pure NumPy + Pillow) unless introducing an optional extra.
3. Add or update unit tests in `tests/test_pipeline.py` for new agent behaviors, metrics, or API endpoints.
