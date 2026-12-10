# Delivery validation

Executed locally on 16 November 2026.

- PyTorch 2.15.0+cpu with CUDA unavailable. Training used four CPU threads.
- 48 completed fits: four models, four conditions, three optimization seeds.
- 5,000 patients per condition and a fixed 3,500/750/750 patient split.
- Four saved condition-level cohort audits and split manifests.
- 48 saved test-prediction files, fitted checkpoints and per-run metric records.
- Paired test-patient bootstrap comparisons, ROC/PR/calibration curves and training curves generated from measured predictions.
- 36 model/intervention combinations assessed over 200 test patients per mechanism.
- 12 frozen-model noise/prevalence stress evaluations, each over 1,000 generated patients.
- `python -m pytest -q`: **14 passed**, including saved-model application inference.
- `python -m pip check`: **No broken requirements found**.
- Five-page report rendered and visually inspected. Six-slide editable presentation rendered and inspected slide by slide in the artifact viewer; not inspected in Microsoft PowerPoint.
- Local browser verified synthetic patient inference and the comparison table. Gap edits left counts/order-only predictions unchanged. Timeline label placement was corrected after visual inspection.

## Practical limits

No CUDA run, real EHR extraction, external validation, pretraining or prospective clinical validation was performed. Library installation and model fitting were completed locally; this is not a benchmark of a deployed clinical model. The attached publications were source material, not reproduced experiments. Novelty has not been established by a systematic literature review.

The tested virtual environment is in the parent workspace's `work/.venv`. It is intentionally excluded from the shareable archive. A recipient must install the pinned dependencies following README.md. The repository includes all synthetic data, source, fitted checkpoints, figures and reports needed to inspect the completed study.
