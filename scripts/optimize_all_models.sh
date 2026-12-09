#!/bin/bash
# Start the Optuna search of 4 models x 2 class-balancing modes as 8 parallel GPU jobs, and a
# small job that collects their best results when all 8 have ended. Run it with bash (not
# sbatch) from the login node, in the repository root:
#
#   bash scripts/optimize_all_models.sh --name smoke --epochs 1 --trials 2      # quick test
#   bash scripts/optimize_all_models.sh --name sub2_v1                 # 10 epochs, 20 trials
#   bash scripts/optimize_all_models.sh --name est_v1 --data estonia --metric stand_macro_f1
#
# Options (all passed on to python -m tree_species.models.optimize_all_models):
#   --name NAME       run name, the output folder and the study names (default: run_<date>)
#   --data            subregion2 (default; thesis split, in memory) or estonia (the split folder
#                     of scripts/split_pixels_estonia_new_test.sh)
#   --metric          pixel_macro_f1 (default), stand_macro_f1 or stand_macro_f1_no_muu (val)
#   --epochs N        most epochs per trial (default 10); --patience N stops a trial after N
#                     epochs without improvement (default 3)
#   --trials N        trials per job (default 20)
# Jobs: 0 pseudo_image_class_weights, 1 pseudo_image_oversampling, 2 tempcnn_class_weights,
#       3 tempcnn_oversampling, 4 temporal_transformer_class_weights,
#       5 temporal_transformer_oversampling, 6 presto_class_weights, 7 presto_oversampling.
# JOBS=4,5 runs only some of them; TIME=12:00:00 changes the time limit (default 48 h).
#
# Results: outputs/optuna_all_models/<name>/<job>/ (best model, its settings, stand metrics and
# stand predictions on val and test, trials.csv) and <name>/summary.csv. The Optuna database is
# outputs/optuna_all_models/optuna.db (one study <name>-<job> per job). Running again with the
# same --name continues the studies; the best files are only replaced by a better trial.
# Override PROJECT_BASE, PROJECT_DIR, VENV_DIR, or WEIGHTS_FILE if needed.

set -euo pipefail
umask 002

PROJECT_BASE=${PROJECT_BASE:-/gpfs/helios/projects/forest-species-ml26}
PROJECT_DIR=${PROJECT_DIR:-$PROJECT_BASE/tree-species-ml}
VENV_DIR=${VENV_DIR:-$PROJECT_BASE/venvs/tree-species-ml}
WEIGHTS_FILE=${WEIGHTS_FILE:-$PROJECT_BASE/data/external/presto/default_model.pt}
OUTPUT_ROOT=$PROJECT_DIR/outputs/optuna_all_models
DB_FILE=$OUTPUT_ROOT/optuna.db
JOBS=${JOBS:-0-7}
TIME=${TIME:-48:00:00}
PRESTO_COMMIT=11e207a668a34336ced1d8e492a1bd5849b96c4a
WEIGHTS_URL=https://raw.githubusercontent.com/nasaharvest/presto/$PRESTO_COMMIT/data/default_model.pt
WEIGHTS_SHA256=559c9d76f525bdf2dd3774da8b1e7f1510769b73baacac12e9e4d8d5c67fbe65
PYTHON=$VENV_DIR/bin/python

if [[ -n ${SLURM_JOB_ID:-} ]]; then
    echo "Run this with bash, not sbatch: it submits the jobs itself." >&2
    exit 1
fi
cd "$PROJECT_DIR"

# The run name and data choice are needed here; everything is passed on unchanged
NAME="" DATA=subregion2
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
    case ${args[i]} in
        --name) NAME=${args[i + 1]:-} ;;
        --name=*) NAME=${args[i]#--name=} ;;
        --data) DATA=${args[i + 1]:-} ;;
        --data=*) DATA=${args[i]#--data=} ;;
        --job | --job=* | --summarize | --storage* | --output-root*)
            echo "${args[i]%%=*} is set by this script" >&2
            exit 1
            ;;
    esac
done
if [[ -z $NAME ]]; then
    NAME=run_$(date +%Y%m%d_%H%M)
    args=(--name "$NAME" "${args[@]}")
fi
if [[ ! $NAME =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "--name may only contain letters, digits, '.', '_' and '-': $NAME" >&2
    exit 1
fi

if [[ ! -x $PYTHON ]]; then
    echo "Python environment not found: $PYTHON" >&2
    exit 1
fi
MISSING=$("$PYTHON" -c "
import importlib.util
names = ['torch', 'keras', 'einops', 'optuna', 'pyproj', 'geopandas', 'sklearn', 'tree_species']
print(' '.join(n for n in names if importlib.util.find_spec(n) is None))
")
if [[ -n $MISSING ]]; then
    echo "Missing from $PYTHON: $MISSING" >&2
    echo "Install them with: $PYTHON -m pip install -e ${PROJECT_DIR}[dl,torch,optuna]" >&2
    exit 1
fi
# Checks the arguments (choices, numbers) before anything is submitted
"$PYTHON" -m tree_species.models.optimize_all_models --check "${args[@]}"

case $DATA in
    subregion2)
        for path in "$PROJECT_BASE/data/processed/cnn2d_pixels" \
            "$PROJECT_BASE/data/5_split/final_split_clean.gpkg"; do
            [[ -e $path ]] || { echo "Not found: $path" >&2; exit 1; }
        done
        ;;
    estonia)
        SPLIT_DIR=$PROJECT_BASE/data/processed/cnn_split_estonia_new_test
        if [[ ! -f $SPLIT_DIR/meta.json ]]; then
            echo "Not found: $SPLIT_DIR/meta.json; run scripts/split_pixels_estonia_new_test.sh" >&2
            exit 1
        fi
        ;;
esac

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

# SQLite needs write access to the database and its folder (journal file next to it)
mkdir -p "$OUTPUT_ROOT/$NAME" outputs/job_outputs
for path in "$OUTPUT_ROOT" "$DB_FILE"; do
    if [[ -e $path && ! -w $path ]]; then
        echo "Cannot write $path (owner $(stat -c %U "$path")); ask them to run: chmod g+w $path" >&2
        exit 1
    fi
done

ARRAY_ID=$(sbatch --parsable --array="$JOBS" --time="$TIME" \
    --job-name="optuna_$NAME" \
    --output="$PROJECT_DIR/outputs/job_outputs/optuna-all-${NAME}-%A_%a.out" \
    --export=ALL,PYTHON="$PYTHON",WEIGHTS_FILE="$WEIGHTS_FILE",DB_FILE="$DB_FILE",OUTPUT_ROOT="$OUTPUT_ROOT" \
    scripts/optimize_all_models_job.sbatch "${args[@]}")
SUMMARY_ID=$(sbatch --parsable --dependency=afterany:"$ARRAY_ID" \
    --partition=main --time=00:15:00 --cpus-per-task=1 --mem=4G \
    --job-name="optuna_${NAME}_summary" \
    --output="$PROJECT_DIR/outputs/job_outputs/optuna-all-${NAME}-summary-%j.out" \
    --wrap="umask 002; cd '$PROJECT_DIR' && '$PYTHON' -m tree_species.models.optimize_all_models --name '$NAME' --summarize --output-root '$OUTPUT_ROOT'")

echo "Run $NAME: array job $ARRAY_ID (tasks $JOBS), summary job $SUMMARY_ID after it"
echo "  logs:    outputs/job_outputs/optuna-all-${NAME}-${ARRAY_ID}_<task>.out"
echo "  results: $OUTPUT_ROOT/$NAME/"
echo "  watch:   squeue -u $USER;  tail -f outputs/job_outputs/optuna-all-${NAME}-${ARRAY_ID}_0.out"
