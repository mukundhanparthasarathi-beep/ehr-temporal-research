# Temporal Evidence Lab

**Evaluating event order and irregular timing in transformer models for longitudinal patient risk prediction.**

A local PyTorch research prototype for a first discussion with Moshir Harsh. It implements the supplied project brief as a reproducible synthetic experiment and an interactive application. All events and outcomes are invented. This repository does not reproduce the attached papers, estimate real cancer risk, or establish clinical validity. Novelty remains a research question.

## Collaborative development

Start with [the three-developer workflow](docs/development.md) for environment
setup, tests, branches, review, and the initial private GitHub publication.
[AGENTS.md](AGENTS.md) records coding and reproducibility expectations for Codex.
The existing EHR demonstration remains the starting point for future computational
genomics work; this setup does not add genomic models or real patient data.

```text
src/
  data/          # Future data loading and preprocessing modules
  models/        # Reserved for a reviewed migration from src/models.py
  training/      # Future training modules
  evaluation/    # Future evaluation modules
  *.py           # Existing working implementation, preserved
configs/         # CPU and GPU experiment configurations
tests/           # Synthetic-data unit tests and optional artifact integration test
scripts/         # Execution helpers and Slurm example
docs/            # Setup and collaboration guide
.github/workflows/ # Pull-request CI
```

The new directories are documented extension points. In particular, `src/models/`
has no `__init__.py`: existing `from src.models import TemporalTransformer`
imports must continue to resolve to `src/models.py` until an explicit migration.

Run `python -m pytest` from the project root using your chosen environment.
CI runs on Python 3.12 with CPU PyTorch and synthetic inputs. It uses the portable
`requirements.txt`; `requirements-lock.txt` preserves the original Windows
environment snapshot. The saved-model integration test skips on a clean clone
without generated results. GitHub Actions still needs its first hosted run after
publication.

`results/`, datasets, checkpoints, and local credentials are excluded from Git.
A fresh clone needs the experiment commands below before saved predictions or
benchmark views work. Existing reports are retained as documentation and should
be reviewed before publication. `source_manifest.json` remains the historical
delivery snapshot, not a manifest of subsequent collaboration changes.

## Present the project in 15-30 minutes

Open [the research walkthrough](reports/Moshir_research_walkthrough.pptx). Slides 1-19 form a roughly 22-minute presentation; slides 20-27 are an appendix for questions. Each slide includes speaker notes, and the tables and charts are editable. The earlier six-slide presentation remains available separately.

Read [the plain-language call guide](reports/plain_language_call_guide.pdf) before presenting. It covers the input data, actual outputs, paper connections, graph meanings, likely questions, and a two-minute VS Code demonstration. [Speaker notes in text form](reports/presentation_speaker_notes.md) are also available.

## Open the showcase on this laptop

Double-click **Launch Demo.cmd**. It starts the local application and opens `http://127.0.0.1:8765`. If the browser opens before the server is ready, refresh once. Keep the terminal open while using the app. Stop with Ctrl+C. The installed environment is at `../../work/.venv`; no global Python installation was changed.

1. In **Timeline explorer**, select the gap task and a held-out synthetic patient.
2. Compare a 5-day and 50-day marker interval. Counts remain identical.
3. Switch to the order task and swap A/B. Read the model changes beside the known synthetic rule.
4. Open **Benchmark results**, including the negative control. A model that fails to learn is a finding worth discussing.
5. Use `reports/research_summary.pdf` and the mentor slides for the PI meeting.

## Demonstrate the models in a terminal

No browser or web server is needed. From the project folder, use the installed environment:

```powershell
& ..\..\work\.venv\Scripts\python.exe -m src.terminal_demo --scenario gap
& ..\..\work\.venv\Scripts\python.exe -m src.terminal_demo --scenario order
& ..\..\work\.venv\Scripts\python.exe -m src.terminal_demo --scenario frequency
```

The gap/frequency comparisons set the same patient's marker interval to 5 and 50 days. The order comparison swaps marker identities. Each prints saved-model predictions and the known synthetic probability, checks count preservation and pre-cutoff inputs, and asserts expected model invariances. Add `--patient 1` to choose another held-out patient or `--show-events` to inspect timestamps. These commands perform inference, not fresh training. With a newly installed project environment, replace the executable with `.\.venv\Scripts\python.exe`.

## Fresh Windows setup

Install 64-bit Python 3.12 from https://www.python.org/downloads/windows/, VS Code from https://code.visualstudio.com/, and Git from https://git-scm.com/download/win. The code does not depend on VS Code or Git to run. In PowerShell, open this project folder, then:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe app.py
```

No activation or permanent execution-policy change is required. `requirements-lock.txt` records the tested Windows CPU environment. `requirements.txt` is the less restrictive cross-platform specification. pandas is pinned to 2.2.3 because Windows Application Control blocked a binary in the initially downloaded 3.1.1 build. Security settings were not changed.

To rerun from PowerShell on this laptop:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_experiments.ps1
```

The policy argument applies only to that launcher process. To run commands directly in a fresh local environment:

```powershell
.\.venv\Scripts\python.exe -m src.experiments --config configs/cpu.yaml
.\.venv\Scripts\python.exe -m src.stress_tests --config configs/cpu.yaml
.\.venv\Scripts\python.exe -m src.make_report
```

Completed runs resume from per-run JSON records. Use a new output directory for a changed experiment configuration. Never reuse an output directory after modifying scientific code: retain the original result and configuration as an audit trail. A checkpoint is selected by validation loss and the classification threshold by validation Youden J. Test results never select hyperparameters.

## What the experiment does

The generator creates 5,000 patients per task, each with 5-50 events. Marker codes 1 and 2 occur once in an adjacent pair at a random position. Other abstract diagnosis/medication tokens are 3-23. Event times are irregular and strictly before cutoff day 0. A Bernoulli outcome is assessed at day 180. There is no censoring in this demonstration.

| Task | Active signal | P(outcome) |
|---|---|---|
| Frequency | Token 3 appears at least twice | 0.80 if active, else 0.10 |
| Order | Marker A precedes B | 0.80 if active, else 0.10 |
| Gap | Absolute A-B interval is below 14 days | 0.80 if active, else 0.10 |
| Shuffled control | Gap-task labels permuted independently inside each split | Original split prevalence retained, signal removed |

Randomness for event generation and outcome sampling uses separate generators. The same event histories underlie the three label mechanisms, enabling controlled comparisons. Label noise is intrinsic: even a perfect representation cannot perfectly classify individual labels. The main results use one fixed dataset and one fixed 70/15/15 patient split (3,500/750/750); seeds 17, 29 and 43 vary model optimization. This is **not three independent cohorts**.

## Models and fairness

1. **Counts LR:** standardized counts for 23 event types, logistic regression.
2. **Temporal LR:** counts, token recency, 30/90/365-day counts, interval summaries, and marker-specific order/gap features. It includes the true 14-day boundary and token-3 threshold. This deliberately strong mechanism-informed baseline has privileged feature knowledge. Disclose this in any comparison.
3. **Order transformer:** event and learned position embeddings, two transformer layers, 64 hidden units, four heads, masked mean pooling, binary prediction head.
4. **Time transformer:** identical architecture plus nonzero continuous time inputs: log inter-event gap and log time to cutoff. The order-only ablation uses zeros in the same projection, matching nominal parameter count, optimizer and training budget. Effective temporal information differs by design.

Both neural models use AdamW, 8 CPU epochs, batch size 128, gradient clipping, dropout and validation checkpoint selection. Logistic regression selects C from four fixed values using validation log loss. These are reasonable model-specific selection procedures, not equal computational search budgets. No class weighting, test recalibration or post-test tuning is applied.

## Reading the results

- `results/tables/comparison.csv`: means and sample SD across seeds for AUROC, average precision (AUPRC), log loss, Brier score, sensitivity, specificity and fit runtime.
- `results/tables/runs.csv`: every fitted configuration, selected epoch/C, threshold, prevalence and parameter count.
- `results/tables/paired_bootstrap.csv`: paired test-patient bootstrap intervals for the seed-ensemble AUROC difference. They condition on the trained models and fixed generator, and are not uncertainty over model development or institutions.
- `results/figures/`: ROC, PR, calibration and training curves. Seed 17 diagnostic plots are descriptive.
- `results/tables/interventions.csv`: 200 test patients, count-preserving order/gap edits, oracle-delta error and directional accuracy. Edited timelines are sensitivity probes; they are not clinical causal interventions.
- `results/tables/noise_prevalence_stress.csv`: frozen gap models evaluated on 1,000 new patients at each of three outcome-noise/prevalence settings. No retraining or tuning. Compare average precision to prevalence.
- `results/checkpoints/`: fitted model artifacts. Load only checkpoints you trust; joblib files are Python serialization.
- `results/data/`: synthetic records, split IDs and cutoff audits.
- `results/manifest.json`: configuration and environment provenance. `source_manifest.json` records source-file hashes for the delivered code.

The application averages probabilities across the three seeds. Its seed SD measures model disagreement, not a patient confidence interval. The application accepts only generated demo patients; it has no real EHR upload feature or external inference API.

## Learning guide and debugging

Read `src/generate_data.py` first: changing one known mechanism tells us what information should be useful. Then read `dataset.py`: padding and time scaling prepare batches while excluding outcome metadata. `models.py` shows the sole time-input ablation. `train.py` separates training from validation selection. `experiments.py` records the test results, and `evaluate.py` defines the metrics.

Expected terminal output includes each model, epoch train/validation loss, test AUROC/AP and elapsed seconds, then `COMPLETE`. A flat loss near the prevalence-only entropy can mean optimization failure rather than proof that the inputs lack information. Use the strong temporal baseline and intervention checks to distinguish these cases. Counts should be exactly invariant to both count-preserving edits; the order-only transformer must be exactly invariant to gap-only edits in evaluation mode.

If a module is missing, use the same environment's `python.exe -m pip`, not a different Python on PATH. If a process stops, inspect the traceback before resuming. If port 8765 is occupied by this demo, use the existing browser page or stop its terminal before relaunching. If CUDA is unavailable, retain the CPU config. A Windows application-control error should be resolved through compatible approved packages or institutional IT, never by disabling controls.

## Linux / optional NVIDIA cluster

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
python -m src.experiments --config configs/cpu.yaml
```

For CUDA, install the PyTorch build appropriate to the cluster's driver using the official https://pytorch.org/get-started/locally/ selector. Verify `python -c "import torch; print(torch.cuda.is_available())"`. Set `CUBLAS_WORKSPACE_CONFIG=:4096:8` for deterministic CUDA operations. Then use `configs/gpu.yaml`, which writes separately to `results_gpu`. The sample `scripts/train.slurm` is only for clusters supporting Slurm and needs local account/partition choices. GPU experiments have not been executed in this delivery.

## Research positioning

See `reports/literature_and_novelty.md`, `reports/real_ehr_plan.md` and `reports/mentor_talking_points.md`. This is a working methods demonstration with publication-oriented evaluation practices. It is not a publication-ready clinical model. Pretraining, external validation, censoring-aware endpoints, real code vocabularies and observation-process modeling are future extensions.
