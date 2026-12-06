# Research and novelty dossier
Research snapshot: December 5–6, 2026. This is an initial landscape scan, not a systematic review or patent search.

## Source register
| ID | Source | What it supports / what to verify |
|---|---|---|
| R1 | [NIST MEP](https://www.nist.gov/tpo/small-business-innovation-research-program-sbir/interest/nist-manufacturing-extension) | National network supporting small and medium manufacturers. Does not quantify ForgeSense's potential savings. |
| R2 | [Tanabe et al., MIMII DUE, 2021](https://arxiv.org/abs/2105.02702) | Operating and environmental shifts affect sound detection. Read methods and data protocol. |
| R3 | [MIMII DUE dataset](https://zenodo.org/records/4740355) | Public benchmark with source and target domains. Verify archive structure, labels and license before downloading. |
| R4 | [DCASE 2025 Task 2](https://dcase.community/challenge2025/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring) and [task paper](https://arxiv.org/abs/2506.10097) | First-shot detection, source/target distribution shift, normal-only training and official metrics. |
| R5 | [DCASE 2026 Task 2](https://dcase.community/challenge2026/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring) | Noise-aware first-shot task; near/far channels and AE/Mahalanobis baselines. |
| R6 | [DCASE 2026 results](https://dcase.community/challenge2026/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring-results) | Prior robust normal calibration, risk gating, frozen embeddings and domain adaptation; significant overlap. See Zhang & Li, Robust Train-Normal Calibration. |
| R7 | [MIMII DG](https://zenodo.org/records/6529888) | Alternative domain-generalization dataset. |
| R8 | [DCASE 2025 results](https://dcase.community/challenge2025/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring-results) | Methods and competing baselines, including domain generalization. |
| R9 | [DCASE 2026 evaluation dataset](https://zenodo.org/records/20437238) | Potential external robustness test; verify terms, metadata and labels; not needed for initial MVP. |
| R10 | [Official SI Challenge rules](https://orise.orau.gov/si-challenge/complete-the-challenge/rules.html) and [FAQ](https://orise.orau.gov/si-challenge/resources/faq.html) | Original content, disclosed SI use, eligibility and submission. |

## Prior-art comparison
| Approach | Already established | ForgeSense experiment |
|---|---|---|
| Energy threshold | Cheap deterministic signal baseline | Compare false alarms under noise shifts. |
| Autoencoder / Mahalanobis | Official DCASE baseline approaches | Compare sample efficiency; do not claim invention. |
| Frozen audio embeddings / kNN | Common first-shot approach, including 2026 systems | Optional stronger representation, not novelty by itself. |
| Normal calibration / reliability gating | Explicitly studied by Zhang & Li (2026), among others | Separate adaptive selection/stopping policy from score calibration. |
| Representative sampling / active learning | General ML techniques already exist | Test budget-constrained acquisition on a specific machine-sound task; novelty is unverified. |

## Candidate contribution (not a claim of firstness)
A budget-aware enrollment policy chooses additional verified-normal clips from a candidate pool using coverage in embedding space and stops when a development-tuned normal-score stability criterion is satisfied, or the maximum recording budget is reached. Compare against random acquisition and fixed budgets with identical features and scoring. Separate abstention from sample selection to measure each effect. Offline pool selection assumes candidate embeddings can be computed in advance: it reduces clips retained/verified, not necessarily recordings made. A genuine online recording-effort claim needs a prospective collection protocol; defer that until regional stage.

Hypothesis H1: at equivalent target-domain false-positive and recall requirements, adaptive acquisition reduces the median number of verified-normal calibration clips relative to a fixed-budget policy. H2: abstention reduces errors among decided clips at a measurable coverage cost. Neither is guaranteed.

## Literature work before M1
Search scholarly databases for: `acoustic anomaly detection active learning normal sample selection`, `first-shot machine sound sample efficient calibration`, `budgeted anomaly detection prototype selection`, `selective prediction domain shift`, `adaptive stopping few shot anomaly detection`. Read at least 8 relevant full papers (not just abstracts), especially 2026 calibration work. Record method, dataset, metric, overlap, limitation and citation for each. Search patents if making an invention claim; do not make patentability claims. If exact approach already exists, narrow contribution to a reproducible comparison, revise the research question, or consult the organizer about Standard Track. The Trailblazer eligibility gate requires novelty and national reach; empirical reproduction alone may not qualify.

Use original writing and implementations; cite inspirations, dependencies and datasets. Confirm allowable extent of coding assistance and source use with the Team Leader/organizers. Log prompts, output use and student modifications.
