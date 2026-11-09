#!/bin/bash -l
# Submit this script from the repository root with: sbatch scripts/train_cnn.sh
# Training options can be passed after the script, e.g.:
#   sbatch scripts/train_cnn.sh --epochs 200 --max-pixels-per-stand 100
# Override PROJECT_DIR, VENV_DIR, MODEL_PATH, or HISTORY_PATH in the environment if needed.
#SBATCH --job-name=train_cnn
#SBATCH --partition=main
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=outputs/cnn-train-%j.out

set -euo pipefail

# Prevent Python paths from loaded cluster modules leaking incompatible packages
# (for example, Python 3.8 NumPy) into this virtual environment.
unset PYTHONHOME PYTHONPATH PYTHONUSERBASE

PROJECT_BASE=${PROJECT_BASE:-/gpfs/helios/projects/forest-species-ml26}
PROJECT_DIR=${PROJECT_DIR:-$PROJECT_BASE/tree-species-ml}
VENV_DIR=${VENV_DIR:-$PROJECT_BASE/venvs/tree-species-ml}
PROCESSED_DIR=${PROCESSED_DIR:-$PROJECT_DIR/data/processed/cnn2d_pixels}
SPLIT_FILE=${SPLIT_FILE:-$PROJECT_DIR/data/5_split/final_split_clean.gpkg}
MODEL_PATH=${MODEL_PATH:-$PROJECT_DIR/outputs/models/cnn2d_first.keras}
HISTORY_PATH=${HISTORY_PATH:-$PROJECT_DIR/outputs/models/cnn2d_first_history.json}
PYTHON=$VENV_DIR/bin/python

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

mkdir -p "$(dirname "$MODEL_PATH")" "$(dirname "$HISTORY_PATH")"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export TF_NUM_INTRAOP_THREADS=${SLURM_CPUS_PER_TASK:-8}
export TF_NUM_INTEROP_THREADS=2

echo "Training pixel CNN on $(hostname)"
echo "Processed pixels: $PROCESSED_DIR"
echo "Reference split: $SPLIT_FILE"
echo "Model output: $MODEL_PATH"
echo "History output: $HISTORY_PATH"

srun "$PYTHON" -m tree_species.models.train \
    --processed-dir "$PROCESSED_DIR" \
    --split-file "$SPLIT_FILE" \
    --model-path "$MODEL_PATH" \
    --history-path "$HISTORY_PATH" \
    "$@"
