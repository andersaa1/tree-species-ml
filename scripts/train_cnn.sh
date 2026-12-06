#!/bin/bash -l
# Train the Estonia-wide pseudo-image CNN using memory-mapped pixel splits. Submit from the
# repository root with: sbatch scripts/train_cnn.sh
# Training options can be passed after the script, e.g.:
#   sbatch scripts/train_cnn.sh --epochs 20 --patience 3 --batch-size 64
# The held-out test split from final_split_val10.gpkg is evaluated after training.
# Override PROJECT_BASE, PROJECT_DIR, VENV_DIR, SPLIT_DIR, MODEL_PATH, or HISTORY_PATH if needed.
#SBATCH --job-name=train_cnn
#SBATCH --partition=gpu
#SBATCH --gres=gpu:tesla:1
#SBATCH --time=7-00:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/gpfs/helios/projects/forest-species-ml26/tree-species-ml/outputs/job_outputs/cnn-train-%j.out

set -euo pipefail

# Prevent Python paths from loaded cluster modules leaking incompatible packages
# (for example, Python 3.8 NumPy) into this virtual environment.
unset PYTHONHOME PYTHONPATH PYTHONUSERBASE

PROJECT_BASE=${PROJECT_BASE:-/gpfs/helios/projects/forest-species-ml26}
PROJECT_DIR=${PROJECT_DIR:-$PROJECT_BASE/tree-species-ml}
VENV_DIR=${VENV_DIR:-${VIRTUAL_ENV:-$PROJECT_BASE/venvs/tree-species-ml}}
SPLIT_DIR=${SPLIT_DIR:-$PROJECT_BASE/data/processed/cnn_splits_estonia}
SPLIT_FILE=${SPLIT_FILE:-$PROJECT_BASE/data/5_split/final_split_val10.gpkg}
PYTHON=$VENV_DIR/bin/python

cd "$PROJECT_DIR"

if [[ ! -x $PYTHON ]]; then
    echo "Python environment not found: $PYTHON" >&2
    echo "Create it and install the project with: $PYTHON -m pip install -e ${PROJECT_DIR}[dl]" >&2
    exit 1
fi

MISSING=$("$PYTHON" -c "
import importlib.util
names = ['keras', 'tensorflow', 'tree_species']
print(' '.join(n for n in names if importlib.util.find_spec(n) is None))
")
if [[ -n $MISSING ]]; then
    echo "Missing from $PYTHON: $MISSING" >&2
    echo "Install them with: $PYTHON -m pip install -e ${PROJECT_DIR}[dl]" >&2
    exit 1
fi

if ! "$PYTHON" -c "import tensorflow as tf; gpus=tf.config.list_physical_devices('GPU'); print(gpus); raise SystemExit(not gpus)"; then
    echo "TensorFlow cannot use a GPU on this job; refusing to run the Estonia-wide CNN on CPU." >&2
    exit 1
fi
if [[ ! -f $SPLIT_FILE ]]; then
    echo "Estonia-wide reference split file not found: $SPLIT_FILE" >&2
    exit 1
fi
for file in meta.json train_X.npy train_labels.csv val_X.npy val_labels.csv test_X.npy test_labels.csv; do
    if [[ ! -f $SPLIT_DIR/$file ]]; then
        echo "Missing $SPLIT_DIR/$file; run scripts/split_pixels_estonia.sh first" >&2
        exit 1
    fi
done

TRAIN_ARGS=(
    --split-dir "$SPLIT_DIR"
)
if [[ -n ${MODEL_PATH:-} ]]; then
    TRAIN_ARGS+=(--model-path "$MODEL_PATH")
fi
if [[ -n ${HISTORY_PATH:-} ]]; then
    TRAIN_ARGS+=(--history-path "$HISTORY_PATH")
fi

export KERAS_BACKEND=tensorflow
export TF_FORCE_GPU_ALLOW_GROWTH=true
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export TF_NUM_INTRAOP_THREADS=${SLURM_CPUS_PER_TASK:-4}
export TF_NUM_INTEROP_THREADS=2
export PYTHONUNBUFFERED=1

echo "Training Estonia-wide pseudo-image CNN on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "Split directory: $SPLIT_DIR"
echo "Reference split: $SPLIT_FILE"

TRAIN_LOG=$(mktemp "${TMPDIR:-/tmp}/tree-species-train.XXXXXX")
trap 'rm -f "$TRAIN_LOG"' EXIT

srun "$PYTHON" -m tree_species.models.train_cnn_estonia \
    "${TRAIN_ARGS[@]}" \
    "$@" | tee "$TRAIN_LOG"

MODEL_PATH=$(sed -n 's/^.*Saved pseudo_image Estonia model to //p' "$TRAIN_LOG" | tail -n 1)
if [[ -z $MODEL_PATH || ! -f $MODEL_PATH ]]; then
    echo "Could not determine the saved model path from the training log." >&2
    exit 1
fi

HISTORY_PATH=$(sed -n 's/^.*Saved training history to //p' "$TRAIN_LOG" | tail -n 1)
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

echo "Evaluating the held-out test stands from $SPLIT_FILE"
srun "$PYTHON" -m tree_species.evaluation.evaluate_cnn_estonia \
    --model-path "$MODEL_PATH" \
    --split-dir "$SPLIT_DIR" \
    --splits test
