#!/bin/bash -l
# Submit this script from the repository root with: sbatch scripts/train_transformer.sh
# Training options can be passed after the script, e.g.:
#   sbatch scripts/train_transformer.sh --epochs 30 --patience 5 --max-pixels-per-stand 100
# --model-name defaults to vision_transformer and --epochs to 40 (max; early stopping can end
# training sooner). For the small per-date transformer, which trains from scratch:
#   sbatch --time=04:00:00 scripts/train_transformer.sh --model-name temporal_transformer \
#       --learning-rate 5e-4 --batch-size 1024 --epochs 100 --patience 10 Pick a GPU type at submit time if needed:
#   sbatch --gres=gpu:a100-40g:1 scripts/train_transformer.sh
# (types: tesla, a100-40g, a100-80g, h200-141g, b200-180g; Ampere+ GPUs train in bfloat16)
#
# The ImageNet weights are cached in TORCH_HOME. To pre-download them on the login node
# (optional: compute nodes have internet, so the job downloads them itself if missing):
#   TORCH_HOME=/gpfs/helios/projects/forest-species-ml26/torch_cache \
#     $VENV_DIR/bin/python -c "from torchvision.models import vit_b_16, ViT_B_16_Weights; \
#     vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)"
# Python comes from the virtualenv active when you run sbatch (sbatch passes on VIRTUAL_ENV);
# with none active, the shared project venv is used. VENV_DIR overrides both.
# Override PROJECT_DIR, TORCH_HOME, MODEL_PATH, or HISTORY_PATH if needed.
#SBATCH --job-name=train_transformer
#SBATCH --partition=gpu
#SBATCH --gres=gpu:tesla:1
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/gpfs/helios/projects/forest-species-ml26/tree-species-ml/outputs/job_outputs/transformer-train-%j.out

set -euo pipefail

# Prevent Python paths from loaded cluster modules leaking incompatible packages
# (for example, Python 3.8 NumPy) into this virtual environment.
unset PYTHONHOME PYTHONPATH PYTHONUSERBASE

PROJECT_BASE=${PROJECT_BASE:-/gpfs/helios/projects/forest-species-ml26}
PROJECT_DIR=${PROJECT_DIR:-$PROJECT_BASE/tree-species-ml}
VENV_DIR=${VENV_DIR:-${VIRTUAL_ENV:-$PROJECT_BASE/venvs/tree-species-ml}}
PROCESSED_DIR=${PROCESSED_DIR:-$PROJECT_BASE/data/processed/cnn2d_pixels}
SPLIT_FILE=${SPLIT_FILE:-$PROJECT_BASE/data/5_split/final_split_clean.gpkg}
export TORCH_HOME=${TORCH_HOME:-$PROJECT_BASE/torch_cache}
PYTHON=$VENV_DIR/bin/python
# TensorFlow and PyTorch each bundle LLVM; loading both in one process aborts with
# "Option ... registered more than once". Run Keras on PyTorch so TensorFlow is never imported.
export KERAS_BACKEND=torch
VIT_WEIGHTS=$TORCH_HOME/hub/checkpoints/vit_b_16-c867db91.pth

MODEL_ARGS=(--model-name vision_transformer)
EPOCH_ARGS=(--epochs 40)
MODEL_NAME=vision_transformer
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
    case ${args[i]} in
        --model-name) MODEL_ARGS=(); MODEL_NAME=${args[i + 1]:-} ;;
        --model-name=*) MODEL_ARGS=(); MODEL_NAME=${args[i]#--model-name=} ;;
        --epochs|--epochs=*) EPOCH_ARGS=() ;;
    esac
done

cd "$PROJECT_DIR"

if [[ ! -x $PYTHON ]]; then
    echo "Python environment not found: $PYTHON" >&2
    echo "Create it and install the project with: $PYTHON -m pip install -e ${PROJECT_DIR}[dl,torch]" >&2
    exit 1
fi

echo "Python: $PYTHON ($("$PYTHON" --version 2>&1))"
MISSING=$("$PYTHON" -c "
import importlib.util
names = ['geopandas', 'keras', 'torch', 'torchvision']
print(' '.join(n for n in names if importlib.util.find_spec(n) is None))
")
if [[ -n $MISSING ]]; then
    echo "Missing from $PYTHON: $MISSING" >&2
    echo "Install them into this environment with: $PYTHON -m pip install -e ${PROJECT_DIR}[dl,torch]" >&2
    exit 1
fi
if ! "$PYTHON" -c "import geopandas, keras, torch, torchvision"; then
    echo "Importing the training packages together failed with $PYTHON (see error above)." >&2
    exit 1
fi

if ! "$PYTHON" -c "import sys, torch; sys.exit(not torch.cuda.is_available())"; then
    echo "PyTorch cannot see a GPU; refusing to train ViT-B/16 on CPU." >&2
    echo "Check the --partition=gpu/--gres request and that torch was installed with CUDA." >&2
    exit 1
fi
# A torch build can see a GPU it has no kernels for (e.g. cu13x wheels dropped the V100 on
# 'tesla' nodes), so run one operation on it before spending time loading the data.
if ! "$PYTHON" -c "import torch; torch.ones(1, device='cuda').add_(1).cpu()"; then
    echo "PyTorch $("$PYTHON" -c 'import torch; print(torch.__version__)') cannot run on this GPU." >&2
    echo "Request a newer GPU (e.g. --gres=gpu:a100-40g:1) or reinstall torch for CUDA 12.6:" >&2
    echo "  $PYTHON -m pip uninstall -y torch torchvision" >&2
    echo "  $PYTHON -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126" >&2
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
if [[ $MODEL_NAME == vision_transformer && ! -f $VIT_WEIGHTS ]]; then
    echo "Pretrained weights not cached at $VIT_WEIGHTS; torchvision will try to download them." >&2
    echo "If this node has no internet, pre-download them on the login node (see script header)." >&2
fi

TRAIN_ARGS=(
    --processed-dir "$PROCESSED_DIR"
    --split-file "$SPLIT_FILE"
    ${MODEL_ARGS[@]+"${MODEL_ARGS[@]}"}
    ${EPOCH_ARGS[@]+"${EPOCH_ARGS[@]}"}
)
if [[ -n ${MODEL_PATH:-} ]]; then
    TRAIN_ARGS+=(--model-path "$MODEL_PATH")
fi
if [[ -n ${HISTORY_PATH:-} ]]; then
    TRAIN_ARGS+=(--history-path "$HISTORY_PATH")
fi

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

echo "Training $MODEL_NAME on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "Processed pixels: $PROCESSED_DIR"
echo "Reference split: $SPLIT_FILE"
echo "Torch cache: $TORCH_HOME"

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
