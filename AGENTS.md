# Research development instructions

## Scope and preservation

- Inspect relevant code and configuration before editing. Preserve existing files,
  scientific behavior, and public imports unless the task explicitly changes them.
- Explain planned changes first. Do not install packages, delete files, commit,
  push, publish, or invite collaborators without the user's approval.
- Keep changes focused and reviewable. Do not refactor unrelated working code.
- `src/models.py` is the current model module. Do not add `src/models/__init__.py`
  without a deliberate migration of implementations, imports, and tests.

## Python and PyTorch

- Write small, modular functions with explicit inputs, outputs, and configuration.
  Add type hints and docstrings for new public interfaces and non-obvious shapes.
- Separate data preparation, model definitions, training, and evaluation. Use the
  new directories for future work without silently relocating existing modules.
- Avoid import-time training, downloads, or file writes. Use main entry points.
- Keep CPU execution available; pass devices explicitly rather than assuming CUDA.
- Use appropriate train/eval modes, gradient control, padding masks, and finite
  loss checks. Do not silently change model budgets or baseline comparisons.

## Reproducibility and research integrity

- Put experiment parameters in configs. Record seeds for data, splits, and training,
  package versions, the Git revision, and the exact configuration with results.
- Seed Python, NumPy, and PyTorch where used; document remaining nondeterminism.
- Split at the patient or donor level before fitting preprocessing. Keep related
  samples together. Fit transforms and choose thresholds on training/validation
  only; never use held-out test results for tuning.
- Enforce temporal cutoffs and keep outcomes and future information out of inputs.
- Preserve previous runs. Use a new output directory after scientific code or
  configuration changes; report limitations and negative findings honestly.
- Use only synthetic or explicitly approved fixtures in tests. Keep credentials,
  private patient/genomic data, and model artifacts out of Git and CI logs.
- Treat `source_manifest.json` as a historical delivery record, not current hashes.

## Validation and collaboration

- Use Python 3.12 and the existing approved environment when available. From the
  project root, run `python -m pytest` with that environment's interpreter.
- Add meaningful tests for changed behavior: reproducibility, leakage, shapes,
  masks, gradients, and metrics as applicable. Keep unit tests small and CPU-only.
- Run relevant tests and report results and skips. Do not claim hosted CI passed
  before observing it. Avoid long training runs for routine development checks.
- Use a focused feature branch and pull request; explain the problem, resulting
  behavior, validation, and any scientific limitations. Request teammate review.
- Review filenames, sizes, and staged content before any authorized commit. Ignore
  rules are a guardrail and do not prove that arbitrary files contain no secrets.
