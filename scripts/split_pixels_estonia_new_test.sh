#!/bin/bash -l
# Split the output of scripts/preprocess_estonia.sh into train/val/test 80/10/10 with a new test
# set: the thesis test set is removed first, so it stays unseen.
#
#   1. Split file data/5_split/final_split_new_test.gpkg, made here if it does not exist with
#        python src/preproccessing/split_data.py --new-test
#      The thesis test stands (Subregion2 test of final_split_clean.gpkg) and every stand in their
#      5 km grid cells are removed. All other stands of Estonia are split 80/10/10 into
#      train/val/test by 5 km grid cell, so no grid cell is in two splits.
#   2. The pixel tiles are split with scripts/split_pixels_estonia.sh (same output files, see
#      there) into processed/cnn_split_estonia_new_test/. The test cohort in test_stands.csv is
#      filtered with the Estonia-wide clear-cut list of preprocess_estonia.sh, as the pixels were.
#
# Submit from the repository root once preprocess_estonia.sh has finished:
#
#   sbatch scripts/split_pixels_estonia_new_test.sh
#   sbatch scripts/split_pixels_estonia_new_test.sh --max-pixels-per-stand 100
#
# Arguments are passed on to split_pixels.py. An existing output folder is never overwritten;
# delete it to rebuild. Delete the split file too to redraw the split.
#
# Environment overrides: PROJECT_BASE, DATA_DIR, PIXEL_DIR, ORIGINAL_SPLIT_FILE, SUBREGION_DIR,
# SPLIT_FILE, CLEARCUT_FILE, OUTPUT_DIR, VENV_DIR.
#SBATCH --job-name=split_pixels_estonia_new_test
#SBATCH --partition=main
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=/gpfs/helios/projects/forest-species-ml26/tree-species-ml/outputs/job_outputs/split-pixels-estonia-new-test-%j.out

set -euo pipefail
unset PYTHONHOME PYTHONPATH PYTHONUSERBASE

PROJECT_BASE=${PROJECT_BASE:-/gpfs/helios/projects/forest-species-ml26}
PROJECT_DIR=${PROJECT_DIR:-$PROJECT_BASE/tree-species-ml}
DATA_DIR=${DATA_DIR:-$PROJECT_BASE/data}
ORIGINAL_SPLIT_FILE=${ORIGINAL_SPLIT_FILE:-$DATA_DIR/5_split/final_split_clean.gpkg}
SUBREGION_DIR=${SUBREGION_DIR:-$DATA_DIR/2_subregions}
SPLIT_FILE=${SPLIT_FILE:-$DATA_DIR/5_split/final_split_new_test.gpkg}
CLEARCUT_FILE=${CLEARCUT_FILE:-\
$DATA_DIR/processed/clearcuts/stands_overlapping_clearcuts_over20pct_estonia.csv}
OUTPUT_DIR=${OUTPUT_DIR:-$DATA_DIR/processed/cnn_split_estonia_new_test}
VENV_DIR=${VENV_DIR:-$PROJECT_BASE/venvs/tree-species-ml}
PYTHON=$VENV_DIR/bin/python

if [[ -z ${SLURM_JOB_ID:-} ]]; then
    echo "submit this script with sbatch: sbatch scripts/split_pixels_estonia_new_test.sh" >&2
    exit 1
fi

cd "$PROJECT_DIR"

# Checked before making the split file, so a wrong path fails fast
if [[ -e $OUTPUT_DIR ]]; then
    echo "Output exists: $OUTPUT_DIR (delete it to rebuild)" >&2
    exit 1
fi
if [[ ! -f $CLEARCUT_FILE ]]; then
    echo "Estonia-wide clear-cut list not found: $CLEARCUT_FILE" >&2
    echo "It is made by scripts/preprocess_estonia.sh" >&2
    exit 1
fi

if [[ -f $SPLIT_FILE ]]; then
    echo "Using existing split file: $SPLIT_FILE"
else
    if [[ ! -f $ORIGINAL_SPLIT_FILE ]]; then
        echo "Thesis split file not found: $ORIGINAL_SPLIT_FILE" >&2
        exit 1
    fi
    if ! compgen -G "$SUBREGION_DIR/*.shp" > /dev/null; then
        echo "No subregion shapefiles in $SUBREGION_DIR" >&2
        exit 1
    fi
    echo "Making split file $SPLIT_FILE from $ORIGINAL_SPLIT_FILE"
    "$PYTHON" src/preproccessing/split_data.py --new-test \
        --original-file "$ORIGINAL_SPLIT_FILE" \
        --subregion-folder "$SUBREGION_DIR" \
        --output "$SPLIT_FILE"
fi

# The thesis clear-cut list only covers Subregion 2, so the new test set (all of Estonia) is
# filtered with the Estonia-wide list instead
export PROJECT_BASE PROJECT_DIR DATA_DIR SPLIT_FILE OUTPUT_DIR VENV_DIR
export THESIS_CLEARCUT_FILE=$CLEARCUT_FILE
exec bash scripts/split_pixels_estonia.sh "$@"
