#!/bin/bash -l
# Train the Estonia-wide pseudo-image CNN using memory-mapped pixel splits. Submit from the
# repository root with: sbatch scripts/train_cnn.sh
# Training options can be passed after the script, e.g.:
#   sbatch scripts/train_cnn.sh --epochs 20 --patience 3 --batch-size 64
# Use --export=ALL,CNN_GPU_SMOKE_TEST_ONLY=1 with a short time limit to test CUDA without training.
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

echo "Training Estonia-wide pseudo-image CNN on $(hostname)"
if ! nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; then
    echo "No usable NVIDIA GPU is visible to this Slurm job." >&2
    echo "Check the GPU partition and --gres request before retrying." >&2
    exit 1
fi
if ! "$PYTHON" -c "import tensorflow as tf; gpus=tf.config.list_physical_devices('GPU'); print(gpus); raise SystemExit(not gpus)"; then
    echo "A GPU is allocated, but TensorFlow cannot load its CUDA libraries." >&2
    echo "This venv needs the Linux GPU-enabled TensorFlow extra, not only 'tensorflow'." >&2
    GPU_VENV=$PROJECT_BASE/venvs/tree-species-ml-cnn-gpu
    echo "Create a separate venv to avoid changing the shared PyTorch environment:" >&2
    echo "  module load miniconda3" >&2
    echo "  python -m venv $GPU_VENV" >&2
    echo "  module unload miniconda3" >&2
    echo "  $GPU_VENV/bin/python -m pip install -e '${PROJECT_DIR}[dl]' 'tensorflow[and-cuda]==2.21.0' 'nvidia-cudnn-cu12==9.3.0.75'" >&2
    echo "Then submit with:" >&2
    echo "  VENV_DIR=$GPU_VENV sbatch scripts/train_cnn.sh --epochs 20 --patience 3 --batch-size 64" >&2
    echo "Then verify on a GPU node with:" >&2
    echo "  $GPU_VENV/bin/python -c \"import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))\"" >&2
    exit 1
fi

CUDNN_VERSION=$("$PYTHON" -c "from importlib.metadata import version; print(version('nvidia-cudnn-cu12'))")
if [[ $CUDNN_VERSION != 9.3.0.75 ]]; then
    echo "This job requests Tesla GPUs including V100 (compute capability 7.0), which cuDNN $CUDNN_VERSION does not support." >&2
    echo "Install the Volta-compatible cuDNN in $VENV_DIR with:" >&2
    echo "  $PYTHON -m pip install 'nvidia-cudnn-cu12==9.3.0.75'" >&2
    exit 1
fi

if ! "$PYTHON" - <<'PY'
import tensorflow as tf

gpu = tf.config.list_physical_devices("GPU")[0]
with tf.device("/GPU:0"):
    inputs = tf.ones((2, 8, 8, 3))
    layer = tf.keras.layers.Conv2D(4, 3, padding="same")
    with tf.GradientTape() as tape:
        tape.watch(inputs)
        outputs = layer(inputs)
        loss = tf.reduce_sum(outputs)
    gradients = tape.gradient(loss, [inputs, *layer.trainable_variables])

if "GPU:0" not in outputs.device.upper():
    raise RuntimeError(f"Convolution ran on {outputs.device}, not the allocated GPU")
if any(gradient is None or "GPU:0" not in gradient.device.upper() for gradient in gradients):
    raise RuntimeError("GPU convolution did not produce all expected GPU gradients")
print(f"GPU Conv2D forward/backward smoke test passed on {gpu.name}")
PY
then
    echo "TensorFlow detected a GPU, but a GPU Conv2D forward/backward pass failed." >&2
    echo "Do not submit full training until the GPU environment passes this check." >&2
    exit 1
fi
if [[ ${CNN_GPU_SMOKE_TEST_ONLY:-0} == 1 ]]; then
    echo "GPU smoke test passed; exiting without starting training."
    exit 0
fi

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
