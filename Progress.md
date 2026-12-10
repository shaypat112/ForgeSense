# ForgeSense progress

## Current state

- M0 has the Drive planning pack, Python 3.12.13 scaffold, synthetic WAV
  smoke test, GitHub Actions workflow, and a locally verified uv lockfile.
  The first GitHub Actions run is pending.
- M1 has a fixture-tested manifest parser and split validator. It checks
  split roles, duplicate IDs and paths, and declared hashes and recording
  groups across splits. It reports missing group IDs and split counts.
- M2 has bounded WAV preprocessing and a deterministic 128-feature log-Mel
  representation.
- M3 has RMS and kNN scoring, seeded random fixed budgets, and thresholds
  from separate normal validation features.
- M4 adds fixed diverse enrollment and adaptive stopping with checkpoint
  history.
- M5 adds reason-coded decisions and abstention metrics.
- M6 has versioned kNN profiles and a frozen evaluation CLI with
  fixture-verified run export.
- M7 has local profile listing, WAV inspection over HTTP and CLI, and
  an endpoint for explicitly approved aggregate run summaries. The
  latest local run passed 101 tests and Ruff. No benchmark data was
  downloaded and no detection performance was measured.
- M8 adds a loopback Next.js interface for profile selection, WAV inspection,
  and approved run summaries. The browser smoke test used synthetic fixtures.

See [M0 notes](notes/m0.md), [M1 notes](notes/m1.md),
[M2 notes](notes/m2.md), [M3 notes](notes/m3.md), [M4 notes](notes/m4.md),
[M5 notes](notes/m5.md), [M6 notes](notes/m6.md), [M7 notes](notes/m7.md),
and [M8 notes](notes/m8.md) for test evidence, AI assistance, and student exercises.

## Next milestone work

1. Verify GitHub Actions after the scaffold and lockfile are committed
   and pushed with approval.
2. Finish M1 once the benchmark protocol is approved. The published MIMII
   DUE metadata gives three target-normal training clips per fan section,
   below the first planned budget of five, and does not establish session
   groups. Review a separate normal pool or a revised held-out protocol
   before approving an archive download. See the M1 notes for provenance
   and pending archive, hash and duplicate checks.
3. Review M2–M5 fixture evidence and record the student's contribution.
   Run development comparisons and choose the abstention margin once M1
   provides approved data.
4. Finish M6 benchmark comparisons and figures once M1 supplies data
   and development settings are approved and frozen. The current CLI
   scores one saved kNN profile per run. Keep test labels, embeddings,
   and scores out of calibration and tuning.
5. Review the M8 demo and record student contributions before M9.
