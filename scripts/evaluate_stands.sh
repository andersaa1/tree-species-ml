#!/bin/bash -l
# Stand-level evaluation of an already trained model (no training happens here).
# Submit this script from the repository root with the saved model, e.g.:
#   sbatch scripts/evaluate_stands.sh --model-path outputs/models/temporal_20261110T195012_9f6280b5.keras
# Evaluation options can be passed after the script, e.g.:
#   sbatch scripts/evaluate_stands.sh --model-path <model> --splits val test --aggregation majority
# Use the same --max-pixels-per-stand and --seed as the training run, if the run used a cap.
#
# Keras (.keras) models run on CPU. A vision transformer (.pt) needs a GPU, so request one at
# submit time (command-line options override the #SBATCH lines below):
#   sbatch --partition=gpu --gres=gpu:a100-40g:1 scripts/evaluate_stands.sh --model-path <model>.pt
#
# Results are saved in outputs/stand_metrics/<model>/ unless --output-dir is given.
# Override PROJECT_BASE, PROJECT_DIR, VENV_DIR, PROCESSED_DIR, SPLIT_FILE, or MODEL_PATH if needed.
#SBATCH --job-name=evaluate_stands
#SBATCH --partition=main
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/gpfs/helios/projects/forest-species-ml26/tree-species-ml/outputs/job_outputs/evaluate-stands-%j.out

set -euo pipefail

# Prevent Python paths from loaded cluster modules leaking incompatible packages
# (for example, Python 3.8 NumPy) into this virtual environment.
unset PYTHONHOME PYTHONPATH PYTHONUSERBASE

PROJECT_BASE=${PROJECT_BASE:-/gpfs/helios/projects/forest-species-ml26}
PROJECT_DIR=${PROJECT_DIR:-$PROJECT_BASE/tree-species-ml}
VENV_DIR=${VENV_DIR:-${VIRTUAL_ENV:-$PROJECT_BASE/venvs/tree-species-ml}}
PROCESSED_DIR=${PROCESSED_DIR:-$PROJECT_BASE/data/processed/cnn2d_pixels}
SPLIT_FILE=${SPLIT_FILE:-$PROJECT_BASE/data/5_split/final_split_clean.gpkg}
PYTHON=$VENV_DIR/bin/python

# The model path comes from --model-path or, failing that, the MODEL_PATH variable
ARG_MODEL_PATH=
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
    case ${args[i]} in
        --model-path) ARG_MODEL_PATH=${args[i + 1]:-} ;;
        --model-path=*) ARG_MODEL_PATH=${args[i]#--model-path=} ;;
    esac
done
EVAL_ARGS=(
    --processed-dir "$PROCESSED_DIR"
    --split-file "$SPLIT_FILE"
)
if [[ -n $ARG_MODEL_PATH ]]; then
    MODEL_PATH=$ARG_MODEL_PATH
elif [[ -n ${MODEL_PATH:-} ]]; then
    EVAL_ARGS+=(--model-path "$MODEL_PATH")
else
    echo "Specify the trained model with --model-path <file.keras|file.pt>." >&2
    exit 2
fi

cd "$PROJECT_DIR"

if [[ ! -f $MODEL_PATH ]]; then
    echo "Model file not found: $MODEL_PATH (relative paths start at $PROJECT_DIR)" >&2
    exit 1
fi

case $MODEL_PATH in
    *.keras)
        PACKAGES="geopandas sklearn keras tensorflow"
        EXTRAS=dl
        ;;
    *.pt)
        PACKAGES="geopandas sklearn torch torchvision"
        EXTRAS=torch
        # TensorFlow and PyTorch both bundle LLVM; keep Keras off TensorFlow if it gets imported.
        export KERAS_BACKEND=torch
        ;;
    *)
        echo "Expected a .keras or .pt model file, got: $MODEL_PATH" >&2
        exit 2
        ;;
esac

if [[ ! -x $PYTHON ]]; then
    echo "Python environment not found: $PYTHON" >&2
    echo "Create it and install the project with: $PYTHON -m pip install -e ${PROJECT_DIR}[$EXTRAS]" >&2
    exit 1
fi

echo "Python: $PYTHON ($("$PYTHON" --version 2>&1))"
MISSING=$("$PYTHON" -c "
import importlib.util
print(' '.join(n for n in '$PACKAGES'.split() if importlib.util.find_spec(n) is None))
")
if [[ -n $MISSING ]]; then
    echo "Missing from $PYTHON: $MISSING" >&2
    echo "Install them into this environment with: $PYTHON -m pip install -e ${PROJECT_DIR}[$EXTRAS]" >&2
    exit 1
fi

if [[ $MODEL_PATH == *.pt ]]; then
    # A torch build can see a GPU it has no kernels for (e.g. cu13x wheels dropped the V100 on
    # 'tesla' nodes), so run one operation on it rather than only asking whether CUDA exists.
    if ! "$PYTHON" -c "import torch; torch.ones(1, device='cuda').add_(1).cpu()"; then
        echo "PyTorch cannot run on a GPU here; ViT-B/16 on CPU would take many hours." >&2
        echo "Submit with e.g. --partition=gpu --gres=gpu:a100-40g:1 (see script header)." >&2
        exit 1
    fi
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
fi

if [[ ! -d $PROCESSED_DIR ]]; then
    echo "Processed pixel directory not found: $PROCESSED_DIR" >&2
    exit 1
fi
if [[ ! -f $SPLIT_FILE ]]; then
    echo "Reference split file not found: $SPLIT_FILE" >&2
    exit 1
fi

# Write Python output to the Slurm log as it happens instead of in blocks at the end
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export TF_NUM_INTRAOP_THREADS=${SLURM_CPUS_PER_TASK:-8}
export TF_NUM_INTEROP_THREADS=2

echo "[$(date +%H:%M:%S)] Stand-level evaluation on $(hostname), job ${SLURM_JOB_ID:-local}"
echo "Model: $MODEL_PATH"
echo "Processed pixels: $PROCESSED_DIR"
echo "Reference split: $SPLIT_FILE"

srun "$PYTHON" -m tree_species.evaluation.stand_evaluation \
    "${EVAL_ARGS[@]}" \
    "$@"
echo "[$(date +%H:%M:%S)] Finished"
