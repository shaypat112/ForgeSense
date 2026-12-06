# Proposed solution and ML design

## User journey
A technician selects a machine profile, uploads verified-normal WAV clips, reviews calibration coverage and enrolls the profile. Later they upload an inspection clip and see an anomaly score, decision (no anomaly detected / review / uncertain), reason, model version and limitations. Use a local demo with benchmark clips; don't expose actual industrial recordings publicly.

## Core pipeline
1. Decode WAV, validate duration/channel/rate/finite samples, convert to mono, resample to 16 kHz. Reject silent, severely clipped, corrupt or out-of-bounds files as unscorable (quality rules calibrated and documented). Do not amplitude-normalize away the RMS baseline.
2. Compute 64-bin log-Mel spectrogram (25 ms window, 10 ms hop, FFT 512); summarize each band by time mean and standard deviation into 128 features. Fit StandardScaler on source-normal training features only. Treat parameter values as starting defaults and freeze after dev.
3. For a feature vector x, score by mean Euclidean distance to k nearest normal reference vectors, k=min(3, reference count). Source and target reference handling must be identical for all experimental methods; MVP uses pooled standardized source reference + selected target reference. If source dominates, evaluate separate domain scores as a later ablation, not a silent change.
4. Calibrate a high-score decision threshold from separate normal validation scores (empirical 90th percentile with explicit quantile method). Threshold may vary by profile; no guarantee of deployment FPR. Report validation size.
5. Adaptive enrollment: seeded random first target clip, then select candidate farthest from selected target embeddings (max-min distance). All candidate clips are known/verified normal in the offline dataset. Compute mean nearest-selected distance for the pool as a representation-coverage proxy. At each budget step, compare a fixed validation set's anomaly scores and threshold to the previous checkpoint. Stop after two consecutive checkpoints with stable threshold and scores and acceptable coverage proxy, or budget exhaustion. Define relative threshold change |t_new-t_old|/max(|t_old|, eps), median relative score change with eps, and a coverage proxy normalized against initial pool dispersion; tune tolerances on development only. No eval data involved. Minimum budget 5, proposed checkpoints every 5, maximum from config. Log reason for stopping and curves. If insufficient validation or quality evidence, mark profile unready rather than asserting calibration success.
6. Abstention: use a development-tuned score margin around the threshold, poor audio quality, insufficient calibration, or a separate out-of-distribution signal if independently validated. Return uncertain/unscorable with a reason. Do not call distance a calibrated probability. Do not simply use high anomaly score as the OOD rule, since that can hide anomalies.

## Pseudocode (illustrative; student implementation required)
```text
fit scaler on source_normal
transform source, target_pool, target_validation
selected = [seeded_first_candidate]
repeat until budget exhausted:
    choose farthest candidate from selected
    add candidate
    score validation using source + selected
    at checkpoint, compute threshold and stability measures
    if criteria met twice and minimum budget met: stop
freeze profile, threshold, margin, provenance
for heldout clip: transform -> kNN score -> decision
```

## Why ML and what is new
A learned reference distribution handles multiple normal acoustic patterns better in principle than a single fixed amplitude threshold. The research contribution under investigation is calibration policy behavior under constrained sample budgets, not the use of Mel spectrograms, kNN or uncertainty alone. A negative result remains an honest result. Optional stretch: compact PyTorch autoencoder, frozen licensed embeddings, supervised safe bench audio or prospective acquisition. Only add after baseline reproducibility.
