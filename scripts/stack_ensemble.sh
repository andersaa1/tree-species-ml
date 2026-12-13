#!/bin/bash -l
# Stack the best models of the est_final Optuna run (tree_species.models.stack_ensemble):
# every model predicts the val and test pixels once, each stand gets the mean, 25 % / 75 %
# quantiles and std of its pixel probabilities per class, and an L2 logistic regression is fitted
# on the val stands and scored on the test stands, for each model alone, the best 3 and all
# models. Each group's L2 alpha is chosen by 5-fold cross-validation on the val stands.
# Submit from the repository root:
#
#   sbatch scripts/stack_ensemble.sh
#   sbatch scripts/stack_ensemble.sh --cv-metric log_loss       # options go to the Python module
#   sbatch --partition=main --gres=none scripts/stack_ensemble.sh --skip-predict   # restack, no GPU
#
# Features are saved once per model (est_final_ensemble/features/); a later run only predicts the
# models that have none, unless --overwrite-features is given.
# Results: outputs/optuna_all_models/est_final_ensemble/ (summary.csv and one folder per group).
# Override PROJECT_BASE, PROJECT_DIR, VENV_DIR, RUN_DIR or OUTPUT_DIR if needed.
#SBATCH --job-name=stack_ensemble
#SBATCH --partition=gpu
#SBATCH --gres=gpu:tesla:1
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/gpfs/helios/projects/forest-species-ml26/tree-species-ml/outputs/job_outputs/stack-ensemble-%j.out

set -euo pipefail
umask 002
unset PYTHONHOME PYTHONPATH PYTHONUSERBASE

PROJECT_BASE=${PROJECT_BASE:-/gpfs/helios/projects/forest-species-ml26}
PROJECT_DIR=${PROJECT_DIR:-$PROJECT_BASE/tree-species-ml}
VENV_DIR=${VENV_DIR:-$PROJECT_BASE/venvs/tree-species-ml}
RUN_DIR=${RUN_DIR:-$PROJECT_DIR/outputs/optuna_all_models/est_final}
OUTPUT_DIR=${OUTPUT_DIR:-$PROJECT_DIR/outputs/optuna_all_models/est_final_ensemble}
PYTHON=$VENV_DIR/bin/python

cd "$PROJECT_DIR"
if [[ ! -x $PYTHON ]]; then
    echo "Python environment not found: $PYTHON" >&2
    exit 1
fi
if [[ ! -d $RUN_DIR ]]; then
    echo "Optuna run folder not found: $RUN_DIR" >&2
    exit 1
fi
MISSING=$("$PYTHON" -c "
import importlib.util
names = ['torch', 'keras', 'einops', 'pyproj', 'geopandas', 'sklearn', 'joblib', 'tree_species']
print(' '.join(n for n in names if importlib.util.find_spec(n) is None))
")
if [[ -n $MISSING ]]; then
    echo "Missing from $PYTHON: $MISSING" >&2
    echo "Install them with: $PYTHON -m pip install -e ${PROJECT_DIR}[dl,torch]" >&2
    exit 1
fi
if [[ " $* " != *" --skip-predict "* ]]; then
    # Run one operation on the GPU: a torch build can see a GPU it has no kernels for
    # (cu13x wheels dropped the V100 of the tesla nodes)
    if ! "$PYTHON" -c "import torch; torch.ones(1, device='cuda').add_(1).cpu()"; then
        echo "PyTorch cannot run on a GPU here; predicting on CPU would not fit the time limit." >&2
        echo "On tesla (V100) nodes torch needs a cu126 build; or submit with" >&2
        echo "  sbatch --gres=gpu:a100-40g:1 scripts/stack_ensemble.sh" >&2
        exit 1
    fi
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
fi

export KERAS_BACKEND=torch
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
mkdir -p "$OUTPUT_DIR" outputs/job_outputs

echo "[$(date '+%F %T')] Stacking on $(hostname), job ${SLURM_JOB_ID:-local}"
echo "Models: $RUN_DIR"
echo "Output: $OUTPUT_DIR"
"$PYTHON" -m tree_species.models.stack_ensemble \
    --run-dir "$RUN_DIR" --output-dir "$OUTPUT_DIR" "$@"
echo "[$(date '+%F %T')] Finished"
