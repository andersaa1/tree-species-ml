#!/bin/bash -l
# Ensemble saved stand predictions of several models by soft and hard voting
# (tree_species.evaluation.ensemble_voting). Submit from the repository root with the
# mean_proba stand prediction CSVs of three or more models:
#
#   sbatch scripts/ensemble_voting.sh outputs/stand_metrics/*/*_mean_proba_stand_predictions_val.csv
#
# Results are printed in outputs/job_outputs/ensemble-voting-<job-id>.out and saved in
# outputs/stand_metrics/ensembles/ as ensemble_val_*. Options such as --output-dir or --name are passed through.
#SBATCH --job-name=ensemble_voting
#SBATCH --partition=main
#SBATCH --time=00:15:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=/gpfs/helios/projects/forest-species-ml26/tree-species-ml/outputs/job_outputs/ensemble-voting-%j.out

set -euo pipefail
unset PYTHONHOME PYTHONPATH PYTHONUSERBASE

PROJECT_BASE=${PROJECT_BASE:-/gpfs/helios/projects/forest-species-ml26}
PROJECT_DIR=${PROJECT_DIR:-$PROJECT_BASE/tree-species-ml}
PYTHON=${VENV_DIR:-$PROJECT_BASE/venvs/tree-species-ml}/bin/python

if [[ $# -lt 2 ]]; then
    echo "Give at least two mean_proba stand prediction CSVs, e.g.:" >&2
    echo "  sbatch scripts/ensemble_voting.sh outputs/stand_metrics/*/*_mean_proba_stand_predictions_val.csv" >&2
    exit 2
fi

cd "$PROJECT_DIR"
echo "[$(date '+%F %T')] Ensembling stand predictions on $(hostname)"
"$PYTHON" -m tree_species.evaluation.ensemble_voting "$@"
echo "[$(date '+%F %T')] Finished"
