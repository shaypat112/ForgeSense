# Iterative Git roadmap
One milestone per branch; each milestone may have several small commits. Dates are proposed, not requirements. Do not squash away learning evidence locally. Never backdate commits or automatically push. For each milestone, inspect diff, run checks, write learning and AI-use logs, and approve before advancing.

| Milestone / dates | Commit subjects (suggested) | Acceptance gate |
|---|---|---|
| M0 Dec 6 | `docs: define hypothesis and scope`; `chore: scaffold python project and ci` | Team Leader contacted; prior-art gap reviewed; environment locked; fixture test passes |
| M1 Dec 7–8 | `feat: add dataset manifest parser`; `test: enforce split isolation` | Real metadata inspected; manifest counts, hashes and leakage checks; license recorded |
| M2 Dec 8–9 | `feat: validate and preprocess wav audio`; `feat: extract logmel statistics` | Deterministic finite features; fixture plots; corruption tests |
| M3 Dec 10–11 | `feat: implement energy and knn baselines`; `feat: evaluate fixed budgets` | Hand-checked scoring; normal-only fits; dev metrics with real counts |
| M4 Dec 12–13 | `feat: select diverse calibration clips`; `feat: add budget-aware stopping` | Same pool/seed comparison; selection and stopping unit tests; full history |
| M5 Dec 14 | `feat: add abstention and reason codes`; `test: verify coverage and error metrics` | Uncertain not counted as correct; boundary and quality tests |
| M6 Dec 15–16 | `feat: export reproducible experiment artifacts`; `research: record frozen benchmark results` | Freeze config then evaluate once; save run metadata, plots, negative results |
| M7 Dec 17 | `feat: expose local inspection api`; `test: enforce upload and profile limits` | API/CLI match, cleanup and status tests |
| M8 Dec 18–19 | `feat: build local demo interface`; `feat: visualize actual experiment summaries` | Upload and review workflow; accessible UI; no fictitious numbers |
| M9 Dec 20–22 | `docs: record limitations and reproducibility`; `test: add end-to-end smoke workflow` | Fresh install rehearsal, final evidence review, student-authored report/video, verified link |

## Git workflow (example)
```bash
git status
git switch -c feat/audio-features
# edit only the milestone files; run tests
git diff
git add src/forgesense/audio.py tests/unit/test_audio.py
git diff --cached
git commit -m "feat: validate and preprocess wav audio"
```
Review before commit, merge only after acceptance. Do not use `git add .` blindly. Do not use reset --hard, force push, delete user files or rewrite history. Keep large data and models ignored. If behind schedule, drop optional neural network, deployment, hardware, database and fancy UI first. Preserve research, safety, reproducibility and submission. A working CLI with clear demo is preferable to an unvalidated web dashboard. Register by Dec 18 regardless of technical progress.
