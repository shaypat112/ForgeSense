# Problem and national relevance

## Problem statement
Small and medium-sized manufacturers need ways to recognize unusual machine operation without expensive deployments or extensive labeled failure recordings. Machine acoustics offer a non-contact signal, but ordinary changes in speed, location, load and background noise can resemble faults. A detection model calibrated in one setting may raise false alarms or miss abnormal clips in another. The specific bottleneck ForgeSense investigates is enrollment of a new operating environment: how many verified-normal examples are needed before anomaly scores become useful?

## Stakeholder and use case
A maintenance technician enrolls a non-safety-critical fan or similar machine with permission, confirms recordings represent normal operation, and reviews later clips flagged for investigation. The technician remains responsible for decisions. Small shops are the intended audience; no customer interviews or actual industrial deployments have occurred yet. NIST's Manufacturing Extension Partnership supports technology adoption for small and medium U.S. manufacturers nationwide [R1], establishing national relevance, not proving that this product saves money.

## Evidence to obtain
- Interview 2–3 maintenance professionals or robotics mentors with permission: current inspection workflow, available sensors, false-alarm burden, willingness to record normal samples. Do not invent interviews or generalize a small sample.
- Obtain benchmark data that documents domain shift [R2–R5].
- Record costs only from real parts or documented sources; distinguish optional prototype hardware from deployment total cost.
- Compare existing systems on sensing modality, enrollment burden, noise resilience, uncertainty and evaluation. Do not claim vendors cannot do a feature without evidence.

## Scope
State-stage prototype: offline WAV analysis, reproducible benchmark, calibration policy, abstention and a small local demonstration. No live industrial control, remaining useful life prediction, failure diagnosis, surveillance, cloud audio retention or universal machine support. National scale is a plausible future distribution pathway through manufacturers and technical education, not demonstrated impact. An abnormal sound is evidence of deviation, not proof of damage. A normal score is not a safety clearance.

See `02-literature-and-novelty.md` for source IDs.
