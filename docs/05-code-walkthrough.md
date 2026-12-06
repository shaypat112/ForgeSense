# Code walkthrough and learning guide
This is a map of intended code, not a claim these files exist yet.

## 1. Waveform to features
`audio.load_wav(path_or_bytes, config) -> AudioClip` holds float32 samples and rate. `features.logmel_stats(clip, config) -> ndarray[128]`. Understand sample rate (samples/second), FFT (frequency decomposition), Mel scale (frequency representation), log compression and temporal pooling. A 10-second clip at 16 kHz has 160,000 samples; each time frame becomes 64 frequency bins; mean/std over time yields 128 features. Pooling loses event timing; discuss this limitation.

Exercise: generate two sine waves with different frequencies, plot their spectrograms, and explain why the bands differ. These are test fixtures only.

## 2. Normal-only scoring
`scoring.fit(source_normal_features, config) -> ReferenceModel`. Fit scaler only on permitted training data. `score(model, query_features) -> ndarray` computes average distance to nearest normal references. For points (0,0) and (2,0), a query at (1,0) is distance 1 to both. At (10,0), distances are 10 and 8: unusual relative to that reference, not necessarily damaged. Learn why scaling matters and why kNN scoring gets slower with many reference vectors.

## 3. Calibration policy
`calibration.select_and_stop(source, candidates, validation, config) -> CalibrationResult`. Keep selected IDs, scores, threshold history, coverage proxy, stop reason and ready state. Test max budget, empty pool, duplicate candidates, zero denominator, determinism and insufficient validation. Explain why a farthest candidate could be an outlier and why the pool must contain verified normal data. `decision.classify(score, threshold, margin, quality) -> Decision` implements explicit reason codes. Never silently treat uncertain as normal.

## 4. Evaluation
`manifest.build(...)` creates metadata; `manifest.validate_splits(...)` asserts disjoint groups. `evaluate.run(config, manifest, profile) -> RunResult` loads held-out labels only here, calculates metrics, and emits raw predictions. Understand AUROC vs thresholded FPR/recall and why test leakage makes an experiment invalid. Plot budget vs FPR/recall for each method; avoid hiding failures behind averages.

## 5. API and UI
`apps/api/main.py` uses core functions and typed models; no duplicate score implementation. `apps/web` has profile selector, upload form, status card, and experiment comparison view. Use `useState` for upload state and result, derived values for display, and a form handler with async fetch. Handle loading, errors and retry. Explain multipart uploads and why a browser should not execute arbitrary model files.

## Planned CLI contracts
```bash
uv run python -m forgesense.cli manifest --root data/raw --out data/manifests/manifest.csv
uv run python -m forgesense.cli validate --manifest data/manifests/manifest.csv
uv run python -m forgesense.cli fit --config configs/dev.yaml --manifest data/manifests/manifest.csv --out models/fan-demo
uv run python -m forgesense.cli evaluate --config configs/frozen.yaml --manifest data/manifests/manifest.csv --out runs/<run-id>
```
These are intended interfaces, not runnable until built. Do not type literal `<run-id>` in shell; replace it with a name. A smoke run should use tiny generated fixtures. A benchmark run requires downloaded, verified data.

## Review habit
For every commit: inspect `git diff`, explain each new function in your own words, manually predict one test result, run tests and record actual output. Ask Codex to explain one concept before it implements anything. Reimplement a small scoring function yourself without the agent. If you cannot explain how a decision is made, do not mark the milestone complete.
