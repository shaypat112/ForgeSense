# Architecture

## Modular monolith + offline research pipeline
Avoid distributed systems until the science is credible. Python core is independent of API and UI; evaluation and inference use the same feature/scoring implementation. Next.js is a thin presentation layer. No database server, broker, auth service or GPU needed for the local MVP.

```mermaid
flowchart TD
  A[Licensed WAV dataset] --> B[Manifest and immutable split]
  B --> C[Audio validation and features]
  C --> D[Normal-only fit and enrollment policy]
  D --> E[Versioned model profile]
  E --> F[Held-out offline evaluator]
  B --> F
  F --> G[CSV metrics JSON and plots]
  H[Local Next.js UI] --> I[FastAPI localhost]
  I --> C
  E --> I
  I --> H
  G --> H
```

## Planned repository layout (not implemented)
```text
ForgeSense/
  AGENTS.md, MASTER_CODEX_PROMPT.md, README.md
  docs/, research/, planning/, templates/
  pyproject.toml, uv.lock, .gitignore
  src/forgesense/
    audio.py          # validation, decode, resample
    features.py       # RMS and log-Mel feature extraction
    manifest.py       # source metadata, split checks
    scoring.py        # RMS and kNN detectors
    calibration.py    # selection, stability, threshold
    decision.py       # abstention and reasons
    artifacts.py      # versioned, safe serialization
    evaluate.py       # held-out metrics and reports
    cli.py            # manifest, fit, evaluate commands
  apps/api/main.py    # FastAPI adapters
  apps/web/           # Next.js TypeScript UI
  configs/            # frozen experiment YAML
  tests/unit/, tests/integration/
  data/raw/, data/manifests/  # ignored except schema/examples
  runs/, models/      # ignored large artifacts
  .github/workflows/ci.yml
```

## Boundaries
Data layer handles file metadata and split provenance, never model decisions. Feature layer takes waveform+rate and returns deterministic numeric vector. Calibration layer receives only normal source, candidate and validation features; evaluator alone reads held-out labels. API accepts WAV and known profile ID, returns decision metadata; it does not train during inspection. UI renders model outputs, never computes model scores. Model artifacts store arrays and JSON (avoid untrusted pickle/joblib); validate schema/version/shape and hashes before loading. Export actual run summaries for demo, not hand-edited metrics.

## Deployment evolution
MVP localhost on one developer laptop; offline training via CLI. Optional regional deployment after security and license review: containerized API with constrained compute and a separately hosted web UI, authenticated profile access, explicit retention policies. No automatic upload of recordings. National version requires genuine target-user testing and documented limits.
