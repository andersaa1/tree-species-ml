#!/bin/bash -l
# Submit from the repository root with: sbatch scripts/optimize_hyperparams.sh
# Options accepted by the optimizer can be passed after the script, e.g.:
#   sbatch scripts/optimize_hyperparams.sh --model-name temporal
# Override PROJECT_DIR, VENV_DIR, PROCESSED_DIR, SPLIT_FILE, or CONFIG_FILE if needed.
#SBATCH --job-name=optuna_cnn
#SBATCH --partition=main
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/gpfs/helios/projects/forest-species-ml26/tree-species-ml/outputs/job_outputs/optuna-%j.out

set -euo pipefail

unset PYTHONHOME PYTHONPATH PYTHONUSERBASE

PROJECT_BASE=${PROJECT_BASE:-/gpfs/helios/projects/forest-species-ml26}
PROJECT_DIR=${PROJECT_DIR:-$PROJECT_BASE/tree-species-ml}
VENV_DIR=${VENV_DIR:-$PROJECT_BASE/venvs/tree-species-ml}
PROCESSED_DIR=${PROCESSED_DIR:-$PROJECT_BASE/data/processed/cnn2d_pixels}
SPLIT_FILE=${SPLIT_FILE:-$PROJECT_BASE/data/5_split/final_split_clean.gpkg}
CONFIG_FILE=${CONFIG_FILE:-$PROJECT_DIR/conf/hyperparameters.toml}
PYTHON=$VENV_DIR/bin/python

cd "$PROJECT_DIR"

if [[ ! -x $PYTHON ]]; then
    echo "Python environment not found: $PYTHON" >&2
    echo "Create it and install the project with: $PYTHON -m pip install -e ${PROJECT_DIR}[dl,optuna]" >&2
    exit 1
fi

if ! "$PYTHON" -c "import geopandas, keras, tensorflow, optuna"; then
    echo "The optimization environment needs GeoPandas, Keras, TensorFlow, and Optuna." >&2
    echo "Install them with: $PYTHON -m pip install -e ${PROJECT_DIR}[dl,optuna]" >&2
    exit 1
fi

if [[ ! -d $PROCESSED_DIR ]]; then
    echo "Processed pixel directory not found: $PROCESSED_DIR" >&2
    exit 1
fi
if [[ ! -f $SPLIT_FILE ]]; then
    echo "Reference split file not found: $SPLIT_FILE" >&2
    exit 1
fi
if [[ ! -f $CONFIG_FILE ]]; then
    echo "Hyperparameter config not found: $CONFIG_FILE" >&2
    exit 1
fi

OPTIMIZE_ARGS=(
    --config "$CONFIG_FILE"
    --processed-dir "$PROCESSED_DIR"
    --split-file "$SPLIT_FILE"
)

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export TF_NUM_INTRAOP_THREADS=${SLURM_CPUS_PER_TASK:-8}
export TF_NUM_INTEROP_THREADS=2

echo "Starting Optuna optimization on $(hostname)"
echo "Config: $CONFIG_FILE"
echo "Processed pixels: $PROCESSED_DIR"
echo "Reference split: $SPLIT_FILE"

srun "$PYTHON" -m tree_species.models.optimize_hyperparams \
    "${OPTIMIZE_ARGS[@]}" \
    "$@"
