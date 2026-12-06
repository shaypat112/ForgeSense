# System design and interfaces

## Functional requirements
FR1: build a repeatable dataset manifest and detect leakage. FR2: create a versioned normal reference profile and threshold. FR3: inspect a WAV without retaining it by default. FR4: expose reason-coded normal/anomaly/uncertain output. FR5: generate reproducible comparison reports. FR6: show enrollment budget and stability evidence. FR7: support profile selection and clear error states.

## Nonfunctional requirements (targets)
CPU-only reproducibility, deterministic seeds, fail closed on invalid profile/audio, no external network calls during inference, bounded memory/upload, local-first privacy, screen-reader-friendly UI. Proposed latency <= 2 seconds per 10-second WAV on measured hardware; report actual p50/p95. Max file 10 MB, 1–30 seconds duration, WAV PCM or supported finite float; inspect headers before full decode; bound channels/rates and sample count. Use generated harmless fixture audio for API tests, not for claims of industrial efficacy.

## API contract (design)
- `GET /health`: {status, version}. No sensitive paths.
- `GET /v1/profiles`: list id, machine_type, model_version, enrollment_count, ready.
- `POST /v1/inspect`: multipart WAV + profile_id. Synchronous, bounded work. Return 400 for invalid identifier, 404 for unknown profile, 413 too large, 422 malformed or unsupported audio, 503 unavailable model. Valid but poor-quality clip may return 200 with uncertain and null score.
- `GET /v1/runs/{run_id}/summary`: approved, sanitized local metrics JSON from offline evaluation; run IDs must be validated, never raw paths.

Illustrative response (not real inference):
```json
{"profile_id":"fan-demo","model_version":"0.1.0","decision":"uncertain","score":null,"threshold":null,"reason_codes":["insufficient_calibration"],"enrollment_count":5,"latency_ms":null}
```
Decisions: `no_anomaly_detected`, `review`, `uncertain`. Score is an unbounded distance, not probability. Threshold is profile-specific. UI always shows advisory language. No raw clip ID or actual predictions in this example.

## Storage and schema
Profile metadata JSON: profile_id, schema_version, feature_config, source_manifest_hash, algorithm, k, threshold, margin, calibration_count, validation_count, ready, seed, training_commit. Arrays in NPZ with allow_pickle=False: scaler mean/scale and reference vectors. Persist with atomic temporary-file rename; verify checksums, finite values, feature dimensions and approved version. Treat model folder read-only at inference. Run outputs immutable by run ID. User audio stays in memory or temporary file removed in finally. Never persist personal recordings automatically.

## Dataflow and failure cases
Upload -> enforce size -> validate/decode -> extract features -> load trusted profile -> score -> decision -> response -> discard audio. No automatic maintenance action. Concurrency bounded using a small threadpool/semaphore, no unbounded queue; local single user default. File names are not trusted; do not use them as filesystem paths. CORS only explicit localhost origin. No public deployment by default. Handle absent model, corrupt WAV, silence, clipping, invalid config, nonfinite distances and missing dependencies explicitly. Log request ID and duration only, not raw audio or file paths.

## Decision records
ADR-001: local CLI first, API later (reduces deadline risk). ADR-002: log-Mel + kNN primary, deep model optional (interpretable and CPU-friendly). ADR-003: local profile files over PostgreSQL (no multi-user need). ADR-004: use held-out experimental reports rather than live telemetry claims. Revisit only with a written tradeoff and test plan.
