# Safety, testing and verification

## Safety case
ForgeSense is an experimental advisory tool. It does not diagnose failures, predict remaining life, certify safe operation, replace inspections, or control machinery. False negatives could miss faults and false positives could waste maintenance time. Use human review and explicitly label uncertain results. No unsafe experiments: do not loosen, overload, damage or modify operating machinery, bypass guards, or enter restricted areas. Collect recordings only with supervisor and site permission; stay outside moving parts. Avoid speech or personal data, collect minimal clips, delete recordings after use as agreed, do not publish identifying recordings, and do not collect audio in school without permission. Public demo uses licensed benchmark audio only if redistribution allowed. Document physical, emotional and data safety as contest requires.

## Test matrix
| Level | Cases | Pass criteria |
|---|---|---|
| Audio | valid sine, malformed, empty, long, clipped, stereo, NaN | expected shape or explicit rejection; no crash |
| Features | deterministic output, finite vector, two frequencies | dimension 128, repeatable, distinguish fixtures |
| Manifest | duplicate hashes, group overlap, bad labels, absent paths | fail with useful error |
| Scoring | known 2D distances, zero variance, tiny fit set | expected numeric values; finite |
| Calibration | same seed, min/max budgets, tied distance, missing validation | deterministic, bounded, reason logged; no eval access |
| Decisions | boundary values, quality failure, unready profile | clear reason codes; no probability claims |
| Evaluation | known confusion matrix, single-class subset, abstention | metrics verified by hand; undefined flagged not zeroed |
| API | valid, oversized, wrong type, invalid profile, unavailable model | correct status codes; no raw file persistence |
| UI | loading, success, error, uncertain, keyboard navigation | accessible, understandable, no mock-as-real metrics |
| End-to-end | fixture profile + WAV + response | CLI/API consistent score and decision |

## Operational controls
Use local service only, explicit CORS, file size/duration limits, temporary cleanup, bounded concurrency, no unsafe deserialization, dependency lock and security review. If deployed later, threat-model auth, tenant separation, retention, rate limits and abuse before public access. Do not include secrets or licensed data in Git. Validate provenance hashes and model version. Keep research results immutable and never edit after contest deadline unless the organizer explicitly opens later stage submission.

## Quality gate
CI runs unit tests and fixture integration on each commit; actual dataset experiments are separate. Capture command, exit code, commit and stdout summary. A test not run is NOT PASS. Report metrics with uncertainty and sample counts. No AI-fabricated data, citations, user feedback or results. Record failures and limitations. Review all AI-assisted code and document usage.
