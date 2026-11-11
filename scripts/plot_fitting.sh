#!/bin/bash -l
# Submit this script from the repository root with: sbatch scripts/plot_fitting.sh
# Pass plotting options through, e.g.:
#   sbatch scripts/plot_fitting.sh --history outputs/models/run_history.json
# Override PROJECT_BASE, PROJECT_DIR, VENV_DIR, HISTORY_PATH, or OUTPUT_PATH if needed.
#SBATCH --job-name=plot_fitting
#SBATCH --partition=main
#SBATCH --time=00:10:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=/gpfs/helios/projects/forest-species-ml26/tree-species-ml/outputs/job_outputs/plot-fitting-%j.out

set -euo pipefail

unset PYTHONHOME PYTHONPATH PYTHONUSERBASE

PROJECT_BASE=${PROJECT_BASE:-/gpfs/helios/projects/forest-species-ml26}
PROJECT_DIR=${PROJECT_DIR:-$PROJECT_BASE/tree-species-ml}
VENV_DIR=${VENV_DIR:-$PROJECT_BASE/venvs/tree-species-ml}
PYTHON=$VENV_DIR/bin/python

cd "$PROJECT_DIR"

if [[ ! -x $PYTHON ]]; then
    echo "Python environment not found: $PYTHON" >&2
    echo "Create it and install the project with: $PYTHON -m pip install -e $PROJECT_DIR" >&2
    exit 1
fi

if ! "$PYTHON" -c "import matplotlib, tree_species"; then
    echo "The plotting environment needs the project and matplotlib installed." >&2
    echo "Install them with: $PYTHON -m pip install -e $PROJECT_DIR" >&2
    exit 1
fi

PLOT_ARGS=()
if [[ -n ${HISTORY_PATH:-} ]]; then
    PLOT_ARGS+=(--history "$HISTORY_PATH")
fi
if [[ -n ${OUTPUT_PATH:-} ]]; then
    PLOT_ARGS+=(--output "$OUTPUT_PATH")
fi

echo "Plotting training history on $(hostname)"
srun "$PYTHON" -m tree_species.evaluation.plot_fitting \
    "${PLOT_ARGS[@]}" \
    "$@"