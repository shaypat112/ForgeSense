# Technology stack and setup

| Layer | Proposed choice | Why / learning goal |
|---|---|---|
| Runtime | Python 3.11 or 3.12; choose one tested version | Broad ML compatibility; reproducible environments |
| Package management | uv + pyproject.toml + uv.lock | Dependency resolution and lockfiles |
| Signal processing | NumPy, SciPy, soundfile, librosa | Waveforms, sample rate, FFT, Mel features |
| ML | scikit-learn; optional PyTorch | Scaling, nearest neighbors, metrics; later AE |
| Experiments | pandas, PyYAML, matplotlib | Manifest tables, configs, honest plots |
| API | FastAPI, Pydantic, Uvicorn, python-multipart | Typed request and response validation |
| UI | Next.js, TypeScript, React, pnpm, CSS/Tailwind optional | Controlled uploads, API states, accessible charts |
| QA | pytest, Ruff, optional mypy; UI ESLint, TypeScript, Vitest | Regression tests and code review |
| CI | GitHub Actions | Small fixture tests without data/model downloads |
| Runtime deployment | local first; Docker optional after M7 | Reproducibility, not necessary for state submission |

No exact package versions are assumed compatible. Codex must inspect installed runtimes and resolve tested versions, lock them, and record commands and environment. Use stable supported releases rather than blindly selecting newest. Do not install globally or request sudo. Proposed commands after scaffold exists:
```bash
uv sync --locked
uv run pytest
uv run ruff check .
uv run python -m forgesense.cli --help
# API (after M7)
uv run uvicorn apps.api.main:app --host 127.0.0.1 --port 8000
# UI (after M8, in apps/web)
pnpm install --frozen-lockfile
pnpm dev
```
CLI command contracts are in the walkthrough; implement them in M1–M6. Use `python -m venv` with pinned requirements only if uv unavailable and document change. Verify soundfile system dependencies and Mac arm64 support. Keep secrets, venv, node_modules, audio, models, runs, and caches ignored. No paid API or cloud GPU required. Optional hardware: existing microphone/phone, supervised operating fan; cost unknown until actual sourcing. Do not create faults on real machines.
