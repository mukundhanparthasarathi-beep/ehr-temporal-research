#!/bin/bash
# Example only: use if your authorized cluster supports Slurm.
# Set partition/account directives for your institution before submission.
#SBATCH --job-name=ehr-temporal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=ehr-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m pytest -q
python -m src.experiments --config configs/gpu.yaml
python -m src.stress_tests --config configs/gpu.yaml
