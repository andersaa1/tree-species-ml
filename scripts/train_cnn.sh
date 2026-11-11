#!/bin/bash -l
# Submit this script from the repository root with: sbatch scripts/train_cnn.sh
# Training options can be passed after the script, e.g.:
#   sbatch scripts/train_cnn.sh --model-name simple --epochs 200 --max-pixels-per-stand 100
# Override PROJECT_DIR, VENV_DIR, MODEL_PATH, or HISTORY_PATH if needed.
#SBATCH --job-name=train_cnn
#SBATCH --partition=main
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/gpfs/helios/projects/forest-species-ml26/tree-species-ml/outputs/job_outputs/cnn-train-%j.out

set -euo pipefail

# Prevent Python paths from loaded cluster modules leaking incompatible packages
# (for example, Python 3.8 NumPy) into this virtual environment.
unset PYTHONHOME PYTHONPATH PYTHONUSERBASE

PROJECT_BASE=${PROJECT_BASE:-/gpfs/helios/projects/forest-species-ml26}
PROJECT_DIR=${PROJECT_DIR:-$PROJECT_BASE/tree-species-ml}
VENV_DIR=${VENV_DIR:-$PROJECT_BASE/venvs/tree-species-ml}
PROCESSED_DIR=${PROCESSED_DIR:-$PROJECT_BASE/data/processed/cnn2d_pixels}
SPLIT_FILE=${SPLIT_FILE:-$PROJECT_BASE/data/5_split/final_split_clean.gpkg}
PYTHON=$VENV_DIR/bin/python

HAS_MODEL_NAME=false
for arg in "$@"; do
    case $arg in
        --model-name|--model-name=*) HAS_MODEL_NAME=true ;;
    esac
done
if [[ $HAS_MODEL_NAME != true ]]; then
    echo "Specify a model architecture with --model-name <name>." >&2
    exit 2
fi

cd "$PROJECT_DIR"

if [[ ! -x $PYTHON ]]; then
    echo "Python environment not found: $PYTHON" >&2
    echo "Create it and install the project with: $PYTHON -m pip install -e ${PROJECT_DIR}[dl]" >&2
    exit 1
fi

if ! "$PYTHON" -c "import geopandas, keras, tensorflow"; then
    echo "The training environment needs geopandas, Keras, and TensorFlow." >&2
    echo "Install them with: $PYTHON -m pip install -e ${PROJECT_DIR}[dl]" >&2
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

TRAIN_ARGS=(
    --processed-dir "$PROCESSED_DIR"
    --split-file "$SPLIT_FILE"
)
if [[ -n ${MODEL_PATH:-} ]]; then
    TRAIN_ARGS+=(--model-path "$MODEL_PATH")
fi
if [[ -n ${HISTORY_PATH:-} ]]; then
    TRAIN_ARGS+=(--history-path "$HISTORY_PATH")
fi

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export TF_NUM_INTRAOP_THREADS=${SLURM_CPUS_PER_TASK:-8}
export TF_NUM_INTEROP_THREADS=2

echo "Training pixel CNN on $(hostname)"
echo "Processed pixels: $PROCESSED_DIR"
echo "Reference split: $SPLIT_FILE"

TRAIN_LOG=$(mktemp "${TMPDIR:-/tmp}/tree-species-train.XXXXXX")
trap 'rm -f "$TRAIN_LOG"' EXIT

srun "$PYTHON" -m tree_species.models.train \
    "${TRAIN_ARGS[@]}" \
    "$@" | tee "$TRAIN_LOG"

HISTORY_PATH=$(sed -n 's/^Saved training history to //p' "$TRAIN_LOG" | tail -n 1)
if [[ -z $HISTORY_PATH ]]; then
    echo "Could not determine the saved training history path; cannot create plot." >&2
    exit 1
fi
if [[ ! -f $HISTORY_PATH ]]; then
    echo "Training history file not found: $HISTORY_PATH" >&2
    exit 1
fi

echo "Plotting training history: $HISTORY_PATH"
export MPLBACKEND=Agg
srun "$PYTHON" -m tree_species.evaluation.plot_fitting \
    --history "$HISTORY_PATH"
