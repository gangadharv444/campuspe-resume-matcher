# Project: Resume–Job Suitability Matcher (CampusPe AI/ML assignment)

## Rules
- Python 3.10+, free/open-source libraries only. No paid APIs, no LLM API calls at inference.
- Must run offline after install; reproducible (fixed seeds, requirements.txt, `make train`).
- Genuine ML required: trained models on engineered features, not a rules-only system. Rules are allowed only as extraction helpers and safety guards.
- No data leakage: split by JOB DESCRIPTION group (GroupKFold / GroupShuffleSplit), fit all vectorizers/scalers inside the training fold only.
- Distinguish "missing information" (not stated in resume) from "confirmed mismatch" (stated and conflicting). Never penalise missing info as a mismatch.
- Never fabricate results. Every number in docs must come from a script that was actually run; save outputs to /reports.
- Keep code simple, typed, commented, and explainable: I must be able to explain and modify every line in a live interview.
- Log every experiment (model, features, params, metrics) to reports/experiment_log.csv.
- `predict(resume, job_description)` must return a JSON-serializable dict and never crash on empty, short, non-English, or garbage input.
- Keep functions short with a one-line docstring explaining WHY, not what. After each major file, give me a 5-bullet summary of the design choices and trade-offs so I can explain it.

## Working rules for every task
- After each numbered item run `python -m pytest -q`; commit each item separately with a clear message. Do not push.
- Never write a number into any doc unless a script in this repo produced it.
- Do not change the text or label generation logic in src/generate_data.py unless a task says so. If a task touches it, verify that existing generated files stay byte-identical (compare file hashes before and after).
- Keep code simple, with short WHY comments; I must explain every line in an interview.
- If something fails twice, stop and report instead of working around it.
- When finished, print: files changed, tests status, measured numbers, anything skipped and why.