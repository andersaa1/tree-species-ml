#!/bin/bash -l
# Train the temporal transformer (one token per date, ~0.5 M parameters) on all of Estonia:
# the same data, split, streaming, early stopping and resume as scripts/train_vit_estonia.sh,
# which this runs with --model-name temporal_transformer. Defaults: batch size 1024, learning
# rate 5e-4, weight decay 0.01, at most 20 epochs. Submit from the repository root:
#
#   sbatch scripts/train_temporal_transformer_estonia.sh
#   sbatch scripts/train_temporal_transformer_estonia.sh --model-path outputs/models/<run>.pt --resume
#
# Options are passed through, e.g. --learning-rate, --batch-size, --epochs, --patience.
#SBATCH --job-name=temporal_transformer_estonia
#SBATCH --partition=gpu
#SBATCH --gres=gpu:tesla:1
#SBATCH --time=1-00:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/gpfs/helios/projects/forest-species-ml26/tree-species-ml/outputs/job_outputs/temporal-transformer-estonia-%j.out

set -euo pipefail

PROJECT_BASE=${PROJECT_BASE:-/gpfs/helios/projects/forest-species-ml26}
PROJECT_DIR=${PROJECT_DIR:-$PROJECT_BASE/tree-species-ml}
cd "$PROJECT_DIR"
exec bash scripts/train_vit_estonia.sh --model-name temporal_transformer "$@"
