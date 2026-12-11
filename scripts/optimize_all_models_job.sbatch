#!/bin/bash -l
# One job of the Optuna search; submitted as an array (task id = job 0-7) by
# scripts/optimize_all_models.sh, which also sets PYTHON, WEIGHTS_FILE, DB_FILE and OUTPUT_ROOT.
# Do not submit it directly.
#SBATCH --partition=gpu
#SBATCH --gres=gpu:tesla:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G

set -euo pipefail
umask 002
unset PYTHONHOME PYTHONPATH PYTHONUSERBASE

if [[ -z ${SLURM_ARRAY_TASK_ID:-} || -z ${PYTHON:-} ]]; then
    echo "Start this with: bash scripts/optimize_all_models.sh --name NAME ..." >&2
    exit 1
fi
export KERAS_BACKEND=torch
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

if ! "$PYTHON" -c "import torch; torch.ones(1, device='cuda').add_(1).cpu()"; then
    echo "PyTorch cannot run on this GPU; see scripts/train_vit_estonia.sh for the V100 fix." >&2
    exit 1
fi
echo "job $SLURM_ARRAY_TASK_ID on $(hostname): $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"

srun "$PYTHON" -m tree_species.models.optimize_all_models \
    --job "$SLURM_ARRAY_TASK_ID" \
    --storage "$DB_FILE" \
    --output-root "$OUTPUT_ROOT" \
    --presto-weights "$WEIGHTS_FILE" \
    "$@"
