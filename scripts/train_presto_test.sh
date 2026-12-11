#!/bin/bash -l
# Smoke test of Presto (https://github.com/nasaharvest/presto): fine-tune the pretrained model on
# the Subregion 2 pixels (processed/cnn2d_pixels, thesis split final_split_clean.gpkg) for one
# epoch with class-aware oversampling, then score validation pixels and stands
# (tree_species.models.train_presto_test, which explains the input conversion). Submit from the
# repository root:
#
#   sbatch scripts/train_presto_test.sh
#   sbatch scripts/train_presto_test.sh --max-batches 200     # even quicker
#   sbatch scripts/train_presto_test.sh --epochs 3 --learning-rate 3e-4
#
# The pretrained weights (3.3 MB) are downloaded once to data/external/presto/ from the pinned
# Presto commit and checked against their SHA-256. Results: the model in outputs/models/, the
# validation metrics in outputs/stand_metrics/presto_test_<run>/.
# Override PROJECT_BASE, PROJECT_DIR, VENV_DIR, PROCESSED_DIR, SPLIT_FILE or WEIGHTS_FILE.
#SBATCH --job-name=presto_test
#SBATCH --partition=gpu
#SBATCH --gres=gpu:tesla:1
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/gpfs/helios/projects/forest-species-ml26/tree-species-ml/outputs/job_outputs/presto-test-%j.out

set -euo pipefail
unset PYTHONHOME PYTHONPATH PYTHONUSERBASE

PROJECT_BASE=${PROJECT_BASE:-/gpfs/helios/projects/forest-species-ml26}
PROJECT_DIR=${PROJECT_DIR:-$PROJECT_BASE/tree-species-ml}
VENV_DIR=${VENV_DIR:-${VIRTUAL_ENV:-$PROJECT_BASE/venvs/tree-species-ml}}
PROCESSED_DIR=${PROCESSED_DIR:-$PROJECT_BASE/data/processed/cnn2d_pixels}
SPLIT_FILE=${SPLIT_FILE:-$PROJECT_BASE/data/5_split/final_split_clean.gpkg}
WEIGHTS_FILE=${WEIGHTS_FILE:-$PROJECT_BASE/data/external/presto/default_model.pt}
PRESTO_COMMIT=11e207a668a34336ced1d8e492a1bd5849b96c4a
WEIGHTS_URL=https://raw.githubusercontent.com/nasaharvest/presto/$PRESTO_COMMIT/data/default_model.pt
WEIGHTS_SHA256=559c9d76f525bdf2dd3774da8b1e7f1510769b73baacac12e9e4d8d5c67fbe65
PYTHON=$VENV_DIR/bin/python
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}

if [[ -z ${SLURM_JOB_ID:-} ]]; then
    echo "submit this script with sbatch: sbatch scripts/train_presto_test.sh" >&2
    exit 1
fi

cd "$PROJECT_DIR"

if [[ ! -x $PYTHON ]]; then
    echo "Python environment not found: $PYTHON" >&2
    exit 1
fi
MISSING=$("$PYTHON" -c "
import importlib.util
names = ['torch', 'einops', 'pyproj', 'sklearn', 'tree_species']
print(' '.join(n for n in names if importlib.util.find_spec(n) is None))
")
if [[ -n $MISSING ]]; then
    echo "Missing from $PYTHON: $MISSING" >&2
    echo "Install them with: $PYTHON -m pip install -e ${PROJECT_DIR}[torch]" >&2
    exit 1
fi
if ! "$PYTHON" -c "import torch; torch.ones(1, device='cuda').add_(1).cpu()"; then
    echo "PyTorch cannot run on this GPU; see scripts/train_vit_estonia.sh for the V100 fix." >&2
    exit 1
fi
for path in "$PROCESSED_DIR" "$SPLIT_FILE"; do
    [[ -e $path ]] || { echo "Not found: $path" >&2; exit 1; }
done

if [[ ! -f $WEIGHTS_FILE ]]; then
    echo "Downloading the Presto weights to $WEIGHTS_FILE"
    mkdir -p "$(dirname "$WEIGHTS_FILE")"
    curl -sfL -o "$WEIGHTS_FILE.part" "$WEIGHTS_URL"
    mv "$WEIGHTS_FILE.part" "$WEIGHTS_FILE"
fi
if ! echo "$WEIGHTS_SHA256  $WEIGHTS_FILE" | sha256sum --check --status; then
    echo "$WEIGHTS_FILE does not match the pinned Presto weights; delete it to download again" >&2
    exit 1
fi

echo "Presto smoke test on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
srun "$PYTHON" -m tree_species.models.train_presto_test \
    --processed-dir "$PROCESSED_DIR" \
    --split-file "$SPLIT_FILE" \
    --weights "$WEIGHTS_FILE" \
    "$@"
