#!/bin/bash -l
# Score the stacked ensembles (and soft voting) of scripts/stack_ensemble.sh on the thesis test
# set: Liis Lille's Subregion 2 test stands, which the est_final models never saw
# (tree_species.models.evaluate_ensemble_thesis_test). Run stack_ensemble.sh first; its fitted
# meta-models are used as they are. Submit from the repository root:
#
#   sbatch scripts/evaluate_ensemble_thesis_test.sh
#   sbatch scripts/evaluate_ensemble_thesis_test.sh --groups best3 all    # only these groups
#   sbatch --partition=main --gres=none scripts/evaluate_ensemble_thesis_test.sh --skip-predict
#
# The thesis test pixels are the test split of processed/cnn_splits_estonia (made by
# scripts/split_pixels_estonia.sh). Each model's predictions are saved once, in
# est_final_ensemble/features/<job>_thesis_test.csv.
# Results: outputs/optuna_all_models/est_final_ensemble/thesis_test/ (summary.csv, one folder per
# group). Override PROJECT_BASE, PROJECT_DIR, VENV_DIR, RUN_DIR, ENSEMBLE_DIR or THESIS_SPLIT_DIR.
#SBATCH --job-name=ensemble_thesis_test
#SBATCH --partition=gpu
#SBATCH --gres=gpu:tesla:1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/gpfs/helios/projects/forest-species-ml26/tree-species-ml/outputs/job_outputs/ensemble-thesis-test-%j.out

set -euo pipefail
umask 002
unset PYTHONHOME PYTHONPATH PYTHONUSERBASE

PROJECT_BASE=${PROJECT_BASE:-/gpfs/helios/projects/forest-species-ml26}
PROJECT_DIR=${PROJECT_DIR:-$PROJECT_BASE/tree-species-ml}
VENV_DIR=${VENV_DIR:-$PROJECT_BASE/venvs/tree-species-ml}
RUN_DIR=${RUN_DIR:-$PROJECT_DIR/outputs/optuna_all_models/est_final}
ENSEMBLE_DIR=${ENSEMBLE_DIR:-$PROJECT_DIR/outputs/optuna_all_models/est_final_ensemble}
THESIS_SPLIT_DIR=${THESIS_SPLIT_DIR:-$PROJECT_BASE/data/processed/cnn_splits_estonia}
PYTHON=$VENV_DIR/bin/python

cd "$PROJECT_DIR"
if [[ ! -x $PYTHON ]]; then
    echo "Python environment not found: $PYTHON" >&2
    exit 1
fi
if ! compgen -G "$ENSEMBLE_DIR/*/meta_model.joblib" > /dev/null; then
    echo "No fitted meta-models in $ENSEMBLE_DIR; run scripts/stack_ensemble.sh first" >&2
    exit 1
fi
if [[ " $* " != *" --skip-predict "* ]]; then
    for path in "$RUN_DIR" "$THESIS_SPLIT_DIR/test_X.npy" "$THESIS_SPLIT_DIR/meta.json"; do
        if [[ ! -e $path ]]; then
            echo "Not found: $path" >&2
            [[ $path == "$THESIS_SPLIT_DIR"* ]] && echo "Make it with: sbatch scripts/split_pixels_estonia.sh" >&2
            exit 1
        fi
    done
    # Run one operation on the GPU: a torch build can see a GPU it has no kernels for
    # (cu13x wheels dropped the V100 of the tesla nodes)
    if ! "$PYTHON" -c "import torch; torch.ones(1, device='cuda').add_(1).cpu()"; then
        echo "PyTorch cannot run on a GPU here. On tesla (V100) nodes torch needs a cu126" >&2
        echo "build; or submit with --gres=gpu:a100-40g:1" >&2
        exit 1
    fi
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
fi

export KERAS_BACKEND=torch
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}

echo "[$(date '+%F %T')] Thesis test scoring on $(hostname), job ${SLURM_JOB_ID:-local}"
echo "Models: $RUN_DIR"
echo "Meta-models: $ENSEMBLE_DIR"
echo "Thesis test pixels: $THESIS_SPLIT_DIR"
"$PYTHON" -m tree_species.models.evaluate_ensemble_thesis_test \
    --run-dir "$RUN_DIR" --ensemble-dir "$ENSEMBLE_DIR" \
    --thesis-split-dir "$THESIS_SPLIT_DIR" "$@"
echo "[$(date '+%F %T')] Finished"
