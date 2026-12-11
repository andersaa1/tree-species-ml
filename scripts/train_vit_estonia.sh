#!/bin/bash -l
# Train the vision transformer on the pixels of all of Estonia (tree_species.models.
# train_vit_estonia): split final_split_val10.gpkg, at most 20 epochs with early stopping,
# learning rate 2e-5, weight decay 7e-4, batches streamed from disk.
#
# Needs the output of scripts/split_pixels_estonia.sh (data/processed/cnn_splits_estonia).
# Submit from the repository root:
#
#   sbatch scripts/train_vit_estonia.sh
#
# After every epoch the best model, the history and a resume checkpoint are saved; the log
# prints the --model-path of the run. If the job stops (time limit, node failure), continue
# after the last finished epoch with:
#
#   sbatch scripts/train_vit_estonia.sh --model-path outputs/models/<run>.pt --resume
#
# Training options are passed through, e.g. --epochs, --patience, --batch-size. With
# --model-name temporal_transformer it trains the small per-date transformer instead; use
# scripts/train_temporal_transformer_estonia.sh for that (own log and a 1-day limit).
# Override PROJECT_BASE, PROJECT_DIR, VENV_DIR, SPLIT_DIR or TORCH_HOME if needed.
#SBATCH --job-name=train_vit_estonia
#SBATCH --partition=gpu
#SBATCH --gres=gpu:tesla:1
#SBATCH --time=7-00:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/gpfs/helios/projects/forest-species-ml26/tree-species-ml/outputs/job_outputs/vit-estonia-%j.out

set -euo pipefail

# Prevent Python paths from loaded cluster modules leaking incompatible packages
unset PYTHONHOME PYTHONPATH PYTHONUSERBASE

PROJECT_BASE=${PROJECT_BASE:-/gpfs/helios/projects/forest-species-ml26}
PROJECT_DIR=${PROJECT_DIR:-$PROJECT_BASE/tree-species-ml}
VENV_DIR=${VENV_DIR:-${VIRTUAL_ENV:-$PROJECT_BASE/venvs/tree-species-ml}}
SPLIT_DIR=${SPLIT_DIR:-$PROJECT_BASE/data/processed/cnn_splits_estonia}
export TORCH_HOME=${TORCH_HOME:-$PROJECT_BASE/torch_cache}
PYTHON=$VENV_DIR/bin/python
# Keep TensorFlow out of the process: it and PyTorch both bundle LLVM and abort together
export KERAS_BACKEND=torch
# Write Python output to the Slurm log as it happens
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}

if [[ -z ${SLURM_JOB_ID:-} ]]; then
    echo "submit this script with sbatch: sbatch scripts/train_vit_estonia.sh" >&2
    exit 1
fi

cd "$PROJECT_DIR"

if [[ ! -x $PYTHON ]]; then
    echo "Python environment not found: $PYTHON" >&2
    echo "Create it and install the project with: $PYTHON -m pip install -e ${PROJECT_DIR}[torch]" >&2
    exit 1
fi
echo "Python: $PYTHON ($("$PYTHON" --version 2>&1))"
MISSING=$("$PYTHON" -c "
import importlib.util
names = ['torch', 'torchvision', 'sklearn', 'tree_species']
print(' '.join(n for n in names if importlib.util.find_spec(n) is None))
")
if [[ -n $MISSING ]]; then
    echo "Missing from $PYTHON: $MISSING" >&2
    echo "Install them with: $PYTHON -m pip install -e ${PROJECT_DIR}[torch]" >&2
    exit 1
fi

# A torch build can see a GPU it has no kernels for (e.g. cu13x wheels dropped the V100 on
# 'tesla' nodes), so run one operation on it before starting a week-long job.
if ! "$PYTHON" -c "import torch; torch.ones(1, device='cuda').add_(1).cpu()"; then
    echo "PyTorch $("$PYTHON" -c 'import torch; print(torch.__version__)') cannot run on this GPU." >&2
    echo "Reinstall torch for CUDA 12.6 (supports the V100):" >&2
    echo "  $PYTHON -m pip uninstall -y torch torchvision" >&2
    echo "  $PYTHON -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126" >&2
    exit 1
fi

for file in meta.json train_X.npy train_labels.csv val_X.npy val_labels.csv; do
    if [[ ! -f $SPLIT_DIR/$file ]]; then
        echo "Missing $SPLIT_DIR/$file; run scripts/split_pixels_estonia.sh first" >&2
        exit 1
    fi
done

VIT_WEIGHTS=$TORCH_HOME/hub/checkpoints/vit_b_16-c867db91.pth
if [[ ! -f $VIT_WEIGHTS ]]; then
    echo "Pretrained weights not cached at $VIT_WEIGHTS; torchvision will download them." >&2
fi

echo "[$(date '+%F %T')] Training ViT on all of Estonia on $(hostname), job $SLURM_JOB_ID"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "Split dir: $SPLIT_DIR ($(du -sh "$SPLIT_DIR"/train_X.npy | cut -f1) train pixels)"

TRAIN_LOG=$(mktemp "${TMPDIR:-/tmp}/vit-estonia.XXXXXX")
trap 'rm -f "$TRAIN_LOG"' EXIT

srun "$PYTHON" -m tree_species.models.train_vit_estonia \
    --split-dir "$SPLIT_DIR" \
    "$@" | tee "$TRAIN_LOG"

HISTORY_PATH=$(sed -n 's/.*Saved training history to //p' "$TRAIN_LOG" | tail -n 1)
if [[ -n $HISTORY_PATH && -f $HISTORY_PATH ]]; then
    echo "Plotting training history: $HISTORY_PATH"
    export MPLBACKEND=Agg
    srun "$PYTHON" -m tree_species.evaluation.plot_fitting --history "$HISTORY_PATH"
fi
echo "[$(date '+%F %T')] Finished"
