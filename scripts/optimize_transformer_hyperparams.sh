#!/bin/bash -l
# Optuna search for a PyTorch transformer on the Subregion 2 pixels. Submit from the repository
# root; the model comes from [training].model_name of the config:
#   sbatch scripts/optimize_transformer_hyperparams.sh                    # ViT (default config)
#   CONFIG_FILE=conf/temporal_transformer_hyperparameters.toml \
#     sbatch --time=12:00:00 scripts/optimize_transformer_hyperparams.sh  # temporal transformer
# Arguments are passed on (e.g. --model-name to override the config's model).
# Override PROJECT_DIR, VENV_DIR, PROCESSED_DIR, SPLIT_FILE, or CONFIG_FILE if needed.
# Adjust the trial count and search ranges in the config file.
#SBATCH --job-name=optuna_transformer
#SBATCH --partition=gpu
#SBATCH --gres=gpu:tesla:1
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/gpfs/helios/projects/forest-species-ml26/tree-species-ml/outputs/job_outputs/optuna-transformer-%j.out

set -euo pipefail
# Create the database and result files group-writable, so teammates can continue a study
umask 002

unset PYTHONHOME PYTHONPATH PYTHONUSERBASE

PROJECT_BASE=${PROJECT_BASE:-/gpfs/helios/projects/forest-species-ml26}
PROJECT_DIR=${PROJECT_DIR:-$PROJECT_BASE/tree-species-ml}
VENV_DIR=${VENV_DIR:-$PROJECT_BASE/venvs/tree-species-ml}
PROCESSED_DIR=${PROCESSED_DIR:-$PROJECT_BASE/data/processed/cnn2d_pixels}
SPLIT_FILE=${SPLIT_FILE:-$PROJECT_BASE/data/5_split/final_split_clean.gpkg}
CONFIG_FILE=${CONFIG_FILE:-$PROJECT_DIR/conf/vision_transformer_hyperparameters.toml}
export TORCH_HOME=${TORCH_HOME:-$PROJECT_BASE/torch_cache}
VIT_WEIGHTS=$TORCH_HOME/hub/checkpoints/vit_b_16-c867db91.pth
PYTHON=$VENV_DIR/bin/python

cd "$PROJECT_DIR"

if [[ ! -x $PYTHON ]]; then
    echo "Python environment not found: $PYTHON" >&2
    echo "Create it and install the project with: $PYTHON -m pip install -e ${PROJECT_DIR}[dl,torch,optuna]" >&2
    exit 1
fi

export KERAS_BACKEND=torch
if ! "$PYTHON" -c "import geopandas, keras, torch, torchvision, optuna"; then
    echo "The transformer optimization environment needs GeoPandas, Keras, PyTorch, torchvision, and Optuna." >&2
    echo "Install them with: $PYTHON -m pip install -e ${PROJECT_DIR}[dl,torch,optuna]" >&2
    exit 1
fi
if ! "$PYTHON" -c "import sys, torch; sys.exit(not torch.cuda.is_available())"; then
    echo "PyTorch cannot see a GPU; refusing to run the optimization on CPU." >&2
    exit 1
fi
if ! "$PYTHON" -c "import torch; torch.ones(1, device='cuda').add_(1).cpu()"; then
    echo "PyTorch cannot run a CUDA operation on this GPU; refusing to start optimization." >&2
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
MODEL_NAME=$("$PYTHON" -c "import sys, tomllib; print(tomllib.load(open(sys.argv[1], 'rb'))['training']['model_name'])" "$CONFIG_FILE")
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
    case ${args[i]} in
        --model-name) MODEL_NAME=${args[i + 1]:-} ;;
        --model-name=*) MODEL_NAME=${args[i]#--model-name=} ;;
    esac
done
# Optuna writes every trial to its SQLite database. SQLite needs write access to the file and to
# its folder (it puts a journal file next to it), so check now instead of after loading the data.
DB_PATH=$("$PYTHON" -c "import sys, tomllib; print(tomllib.load(open(sys.argv[1], 'rb'))['optuna']['storage'].removeprefix('sqlite:///'))" "$CONFIG_FILE")
DB_DIR=$(dirname "$DB_PATH")
mkdir -p "$DB_DIR" 2>/dev/null || true
if [[ ! -w $DB_DIR || ( -e $DB_PATH && ! -w $DB_PATH ) ]]; then
    echo "Cannot write the Optuna database $DB_PATH (you are $(id -un)):" >&2
    ls -ld "$DB_DIR" "$DB_PATH" >&2 2>/dev/null || true
    echo "Ask the owner to give the group write access:" >&2
    echo "  chmod g+w $DB_DIR $DB_PATH" >&2
    echo "or set [optuna].storage in $CONFIG_FILE to a database file of your own." >&2
    exit 1
fi
echo "Optuna database: $DB_PATH"

if [[ $MODEL_NAME == vision_transformer && ! -f $VIT_WEIGHTS ]]; then
    echo "Pretrained ViT weights are not cached at $VIT_WEIGHTS; torchvision will try to download them." >&2
fi

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

echo "Starting $MODEL_NAME hyperparameter optimization on $(hostname)"
echo "Config: $CONFIG_FILE"
echo "Processed pixels: $PROCESSED_DIR"
echo "Reference split: $SPLIT_FILE"

srun "$PYTHON" -m tree_species.models.optimize_hyperparams \
    --config "$CONFIG_FILE" \
    --processed-dir "$PROCESSED_DIR" \
    --split-file "$SPLIT_FILE" \
    "$@"
