# ForgeSense progress

## Demo for submission

- **Shareable preview:** [ForgeSense on GitHub Pages](https://shaypat112.github.io/ForgeSense/).
  Visitors can expand three examples to see decisions, scores, and reason codes
  from a synthetic fixture run. The page is labeled as a smoke test.
- **Live product walkthrough:** Follow the [local demo instructions](notes/m8.md)
  to generate the fixture profile and WAVs, start FastAPI and Next.js, and open
  [the local interface](http://127.0.0.1:3000). Select the `fixture` profile,
  upload `normal.wav`, `abnormal.wav`, and `quiet.wav`, and show the three
  decision states. Enter run ID `demo` to view the labeled evaluation summary.
  Use the local walkthrough for the screen recording or a live presentation.

## What is done

| Milestone | Implemented and verified with fixtures |
|---|---|
| M0–M2 | Locked Python environment, manifest and split validation, WAV preprocessing, and deterministic log-Mel features. |
| M3–M5 | RMS and kNN scoring, random and diverse enrollment, adaptive stopping, and reason-coded decisions and abstention. |
| M6–M7 | Saved kNN profiles, frozen single-profile evaluation export, local CLI and FastAPI inspection, and approved summaries. |
| M8–M9 | Next.js inspection interface, browser smoke test, clean locked install rehearsal, and evaluator-to-API parity test. |

At source commit `92d0bd4`, 102 Python tests, Ruff, and the Next.js production
build passed. The GitHub Actions Python workflow also passed. Headless Chrome
verified successful inspection, uncertain results, malformed uploads, and
approved summaries against the local API. The public preview is deployed from
`gh-pages` commit `65a2fc9`. [CI run](https://github.com/shaypat112/ForgeSense/actions/runs/48638623906)
· [Reproducibility notes](notes/m9.md) · [Preview build instructions](apps/preview/README.md)

## What remains

1. **Rehearse the submission demo on the presenting machine.** Run the local
   fixture walkthrough from a clean checkout, capture the student-narrated
   recording, and verify the public link in a signed-out browser. Confirm with
   the Team Leader which demo format the submission calls for and whether
   fixture-only evidence is sufficient. Submission-format confirmation and
   the final recording are pending.
2. **Approve and audit the benchmark data.** The DCASE 2022 fan pilot proposes
   separate target-normal enrollment and validation pools and reserves one
   section for a frozen check. Obtain Team Leader approval of the protocol
   and explicit download approval before acquiring the archive. Then verify
   its checksum and audit group provenance and duplicates. Archive checks
   and real-data manifest validation are **NOT RUN**.
   [Benchmark proposal](notes/m1.md)
3. **Run the benchmark and publish honest evidence in the submission.** Run
   comparable development policies on the approved normal pool, freeze the
   settings, and evaluate the held-out section. The current evaluator handles
   one saved kNN profile per run. The comparison still needs repeatable
   profile generation across policies and seeds, plus budget and performance
   figures. Real benchmark evaluation is **NOT RUN**.
4. **Finish the student-authored materials.** Record the student's code
   contributions and AI assistance, and complete the report and video in
   the student's own words. Describe the hosted figures as software smoke-test
   evidence. Detection performance and enrollment savings remain unmeasured.
