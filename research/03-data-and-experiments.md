# Dataset and experimental protocol

## Dataset decision
Start with one or two machine types from MIMII DUE (e.g., fan and pump if confirmed in archive), then expand to at least three if time permits. Do not mix benchmark versions. Inspect metadata and license at R3; record version, URL, archive hash, file counts and verified parsing rules. Never assume filename patterns before inspection. Download only requested archives after license/disk review; keep audio outside Git. Use DCASE 2025/2026 only as separately identified benchmarks if data/time allow. No dataset is included in this pack.

## Data split
Create immutable manifest.csv: clip_id, relative_path, dataset_version, machine_type, section_id, domain, label, recording_group, split, sha256. Verify known normal/abnormal labels using metadata. Split by recording/session/group where available, not randomly by overlapping windows. Source-normal fit; target-normal candidate enrollment pool; separate normal threshold validation; held-out labeled evaluation. Hold out whole machine sections/types for policy tuning vs final reporting where feasible. Keep exact hashes and group IDs disjoint. If group metadata is unavailable, document the limitation and check duplicate/near-duplicate audio. No test labels, test embeddings, or test scores in model selection, scaling, stopping or thresholds. Do not treat an official evaluation set as labeled unless verified. If insufficient target normals, use budgets supported by actual data and report scarcity.

## Controlled comparisons
- A: RMS-energy baseline using normal-fit center and deviation, with thresholds learned only on validation normals.
- B: standardized log-Mel mean/std features + kNN distance, fixed random budget.
- C: same features and kNN, diversity-selected fixed budget; isolates selection.
- D: same features and kNN, diversity selection + adaptive stopping; isolates stopping.
- E: D + uncertainty/abstention, reported separately; optional autoencoder or official baseline comparison if time permits. Do not call a simplified implementation the official DCASE baseline.

Pre-register budget grid (e.g., 5, 10, 20, 40, clipped to actual pool size), seeds (e.g., 11, 22, 33, 44, 55), kNN neighbors (e.g., 3 capped by fit count), feature settings and selection/stopping hyperparameters on development sections. Use identical candidate pools, fixed held-out validation clips and evaluation examples per seed for fair comparisons. Fixed-budget models include full grid. Fit scaler on source-normal only. Use target-normal verified pool only for enrollment. Reserve normal validation clips for thresholding/stability; count any target clips requiring manual verification in total enrollment cost, not just selected examples. A separate development set tunes stop parameters. Freeze configuration before final evaluation.

## Metrics
AUROC (ranking), AUPRC (imbalance-sensitive), standardized partial AUROC at FPR <= 0.1 (state definition and distinguish from official DCASE metric), FPR = FP/(FP+TN), recall = TP/(TP+FN), median enrolled count, target calibration effort including validation, CPU p50/p95 latency, and model size. Report by machine and domain with raw counts and seeds; aggregate only with clearly stated weighting. For abstention report coverage = decided/all, selective error = incorrect/decided, normal and anomaly abstention separately, and all-sample conservative missed anomaly rate. Abstention is not a correct classification. AUC uses scores for all evaluable clips, before abstention. Use group bootstrap confidence intervals if sample sizes support it; otherwise report seed variation descriptively and explicitly avoid statistical certainty.

## Predeclared example gates (not measured results)
Target FPR <= 10%, recall >= 70%, adaptive median selected budget <= 75% of the smallest qualifying fixed-budget policy; include validation cost; aim for <= 2 seconds per 10-second WAV on declared CPU. These are proposed research targets, not safety thresholds. Choose thresholds and stopping parameters on development only. If no method meets gates, report that clearly. Compare performance-vs-budget curves even if gates fail. Small validation samples yield coarse quantile estimates: report sample count and uncertainty; do not promise 10% FPR.

## Reproducibility artifacts
Each run writes config.yaml, split manifest hash, environment/commit/seed metadata, per-clip predictions.csv (IDs, label, scores, decision, domain), metrics.json and figures. Keep test labels in evaluation module only. Report simulated noise stress tests separately from natural domain shift. For robustness test add seeded recorded or synthetic noise at declared SNR levels, not on fitting data unless planned; do not claim synthetic noise represents all factories. Never manufacture successful results. Use `templates/experiment-log.md`.
