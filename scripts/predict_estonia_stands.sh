#!/bin/bash -l
# Predict one class per stand across all Estonia-wide pixel tiles.
# Submit from the repository root, for example:
#   sbatch scripts/predict_estonia_stands.sh --model-path outputs/models/<model>.keras
# Temporal-transformer checkpoints can use a GPU when available:
#   sbatch --partition=gpu --gres=gpu:tesla:1 scripts/predict_estonia_stands.sh --model-path outputs/models/<model>.pt
#
# Override PROJECT_BASE, PROJECT_DIR, VENV_DIR, PROCESSED_DIR, OUTPUT_DIR, or MODEL_PATH
# in the environment. Options for the Python command can also be passed after the script.
#SBATCH --job-name=predict_estonia_stands
#SBATCH --partition=main
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/gpfs/helios/projects/forest-species-ml26/tree-species-ml/outputs/job_outputs/predict-estonia-stands-%j.out

set -euo pipefail

# Prevent Python paths from loaded cluster modules leaking incompatible packages
# into this virtual environment.
unset PYTHONHOME PYTHONPATH PYTHONUSERBASE

PROJECT_BASE=${PROJECT_BASE:-/gpfs/helios/projects/forest-species-ml26}
PROJECT_DIR=${PROJECT_DIR:-$PROJECT_BASE/tree-species-ml}
VENV_DIR=${VENV_DIR:-${VIRTUAL_ENV:-$PROJECT_BASE/venvs/tree-species-ml}}
PROCESSED_DIR=${PROCESSED_DIR:-$PROJECT_BASE/data/processed/cnn2d_pixels_estonia}
OUTPUT_DIR=${OUTPUT_DIR:-$PROJECT_DIR/outputs/models}
PYTHON=$VENV_DIR/bin/python

# Determine effective paths for preflight checks while preserving all CLI options.
ARG_MODEL_PATH=
ARG_PROCESSED_DIR=
ARG_OUTPUT_DIR=
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
    case ${args[i]} in
        --model-path)
            ARG_MODEL_PATH=${args[i + 1]:-}
            i=$((i + 1))
            ;;
        --model-path=*) ARG_MODEL_PATH=${args[i]#--model-path=} ;;
        --processed-dir)
            ARG_PROCESSED_DIR=${args[i + 1]:-}
            i=$((i + 1))
            ;;
        --processed-dir=*) ARG_PROCESSED_DIR=${args[i]#--processed-dir=} ;;
        --output-dir)
            ARG_OUTPUT_DIR=${args[i + 1]:-}
            i=$((i + 1))
            ;;
        --output-dir=*) ARG_OUTPUT_DIR=${args[i]#--output-dir=} ;;
    esac
done

MODEL_PATH=${ARG_MODEL_PATH:-${MODEL_PATH:-}}
PROCESSED_DIR=${ARG_PROCESSED_DIR:-$PROCESSED_DIR}
OUTPUT_DIR=${ARG_OUTPUT_DIR:-$OUTPUT_DIR}
if [[ -z $MODEL_PATH ]]; then
    echo "Specify the trained model with --model-path <file.keras|file.pt> or MODEL_PATH." >&2
    exit 2
fi

cd "$PROJECT_DIR"

if [[ ! -x $PYTHON ]]; then
    echo "Python environment not found: $PYTHON" >&2
    echo "Install the project with: $PYTHON -m pip install -e $PROJECT_DIR" >&2
    exit 1
fi
if [[ ! -f $MODEL_PATH ]]; then
    echo "Model file not found: $MODEL_PATH (relative paths start at $PROJECT_DIR)" >&2
    exit 1
fi
if [[ ! -d $PROCESSED_DIR ]]; then
    echo "Processed pixel directory not found: $PROCESSED_DIR" >&2
    exit 1
fi

case $MODEL_PATH in
    *.keras)
        PACKAGES="geopandas sklearn keras tensorflow"
        if [[ ! -f ${MODEL_PATH%.keras}_metadata.json ]]; then
            echo "Training metadata not found: ${MODEL_PATH%.keras}_metadata.json" >&2
            exit 1
        fi
        export KERAS_BACKEND=tensorflow
        ;;
    *.pt)
        PACKAGES="geopandas sklearn torch"
        # Keep TensorFlow from being loaded when the PyTorch checkpoint is imported.
        export KERAS_BACKEND=torch
        ;;
    *)
        echo "Expected a .keras or temporal-transformer .pt model file, got: $MODEL_PATH" >&2
        exit 2
        ;;
esac

MISSING=$("$PYTHON" -c "
import importlib.util
import sys
print(' '.join(name for name in sys.argv[1].split() if importlib.util.find_spec(name) is None))
" "$PACKAGES")
if [[ -n $MISSING ]]; then
    EXTRAS=dl
    if [[ $MODEL_PATH == *.pt ]]; then
        EXTRAS=torch
    fi
    echo "Missing from $PYTHON: $MISSING" >&2
    echo "Install them with: $PYTHON -m pip install -e '${PROJECT_DIR}[$EXTRAS]'" >&2
    exit 1
fi

if [[ $MODEL_PATH == *.pt ]] &&
    ! "$PYTHON" -c "import torch; raise SystemExit(not torch.cuda.is_available())" 2>/dev/null; then
    echo "Warning: no usable GPU; temporal-transformer inference will run on CPU." >&2
    echo "For a GPU, submit with --partition=gpu --gres=gpu:tesla:1." >&2
fi

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export TF_NUM_INTRAOP_THREADS=${SLURM_CPUS_PER_TASK:-8}
export TF_NUM_INTEROP_THREADS=2
export PYTHONUNBUFFERED=1
mkdir -p "$OUTPUT_DIR"

RUN_ARGS=()
[[ -n $ARG_MODEL_PATH ]] || RUN_ARGS+=(--model-path "$MODEL_PATH")
[[ -n $ARG_PROCESSED_DIR ]] || RUN_ARGS+=(--processed-dir "$PROCESSED_DIR")
[[ -n $ARG_OUTPUT_DIR ]] || RUN_ARGS+=(--output-dir "$OUTPUT_DIR")
RUN_ARGS+=("$@")

echo "Estonia-wide stand inference on $(hostname)"
echo "Model: $MODEL_PATH"
echo "Processed pixels: $PROCESSED_DIR"
echo "Output directory: $OUTPUT_DIR"

srun "$PYTHON" -m tree_species.evaluation.predict_estonia_stands "${RUN_ARGS[@]}"
