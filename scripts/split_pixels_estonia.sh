#!/bin/bash -l
# Split the output of scripts/preprocess_estonia.sh into train, val and test files for all of
# Estonia (src/preproccessing/split_pixels.py).
#
# Split: data/5_split/final_split_val10.gpkg, made with
#   python src/preproccessing/split_data.py --from-original
# Test assignment is the thesis Subregion2 test; every other stand of Estonia is split 90/10 into
# train/val by 5 km grid cell, with no stand or grid cell shared with test.
# Test stands are filtered with data/4_feature_tables/stands_overlapping_clearcuts_over20pct.csv,
# the same clear-cut list used by the thesis. test_stands.csv records the full cohort and pixel
# availability; stands without usable pixels cannot receive CNN predictions.
# Clear-cut stands are already removed by preprocess_estonia.sh.
#
# Submit from the repository root once preprocess_estonia.sh has finished:
#
#   sbatch scripts/split_pixels_estonia.sh
#   sbatch scripts/split_pixels_estonia.sh --max-pixels-per-stand 100
#   sbatch scripts/split_pixels_estonia.sh --keep-pieces   # also keep the per-tile files
#
# Arguments are passed on to split_pixels.py. It reads the tile folders one at a time, writes
# each tile's pixels to pieces/{train,val,test}/, then joins each folder into one file:
#
#   processed/cnn_splits_estonia/{train,val,test}_X.npy        raw pixels, NaN = cloudy
#   processed/cnn_splits_estonia/{train,val,test}_labels.csv   one row per pixel
#   processed/cnn_splits_estonia/test_stands.csv               all thesis test stands + pixel flag
#   processed/cnn_splits_estonia/meta.json                     dates, classes, train scaler, counts
#
# Read them in the model with tree_species.data.split_files.open_split(), which memory-maps X so
# only the rows of a batch are read. An existing output folder is never overwritten; delete it
# to rebuild. Only one tile is in memory at a time, so little memory is needed; disk use is about
# the size of the pixel tiles (twice that while it runs).
#
# For tiles with Sentinel-1 bands (preprocess_estonia.sh with S1_TILES_DIR), point it at their
# folder and write to a separate output; meta.json then lists the 16 bands:
#
#   PIXEL_DIR=$DATA_DIR/processed/cnn2d_pixels_estonia_s1 \
#   OUTPUT_DIR=$DATA_DIR/processed/cnn_splits_estonia_s1 sbatch scripts/split_pixels_estonia.sh
#
# Environment overrides: PROJECT_BASE, DATA_DIR, PIXEL_DIR, SPLIT_FILE, THESIS_CLEARCUT_FILE,
# OUTPUT_DIR, VENV_DIR.
#SBATCH --job-name=split_pixels_estonia
#SBATCH --partition=main
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=/gpfs/helios/projects/forest-species-ml26/tree-species-ml/outputs/job_outputs/split-pixels-estonia-%j.out

set -euo pipefail

# Keep Python paths of loaded cluster modules out of the venv
unset PYTHONHOME PYTHONPATH PYTHONUSERBASE

PROJECT_BASE=${PROJECT_BASE:-/gpfs/helios/projects/forest-species-ml26}
PROJECT_DIR=${PROJECT_DIR:-$PROJECT_BASE/tree-species-ml}
DATA_DIR=${DATA_DIR:-$PROJECT_BASE/data}
PIXEL_DIR=${PIXEL_DIR:-$DATA_DIR/processed/cnn2d_pixels_estonia}
SPLIT_FILE=${SPLIT_FILE:-$DATA_DIR/5_split/final_split_val10.gpkg}
THESIS_CLEARCUT_FILE=${THESIS_CLEARCUT_FILE:-\
$DATA_DIR/4_feature_tables/stands_overlapping_clearcuts_over20pct.csv}
OUTPUT_DIR=${OUTPUT_DIR:-$DATA_DIR/processed/cnn_splits_estonia}
VENV_DIR=${VENV_DIR:-$PROJECT_BASE/venvs/tree-species-ml}
PYTHON=$VENV_DIR/bin/python

if [[ -z ${SLURM_JOB_ID:-} ]]; then
    echo "submit this script with sbatch: sbatch scripts/split_pixels_estonia.sh" >&2
    exit 1
fi

cd "$PROJECT_DIR"

if ! "$PYTHON" -c "import geopandas, tree_species" 2>/dev/null; then
    echo "Python environment not ready: $PYTHON" >&2
    echo "Create it and install the project with: $PYTHON -m pip install -e $PROJECT_DIR" >&2
    exit 1
fi
if [[ ! -d $PIXEL_DIR ]]; then
    echo "Pixel tiles not found: $PIXEL_DIR (run scripts/preprocess_estonia.sh first)" >&2
    exit 1
fi
if [[ ! -f $SPLIT_FILE ]]; then
    echo "Split file not found: $SPLIT_FILE" >&2
    echo "Make it with: python src/preproccessing/split_data.py --from-original" >&2
    exit 1
fi
if [[ ! -f $THESIS_CLEARCUT_FILE ]]; then
    echo "Thesis clear-cut list not found: $THESIS_CLEARCUT_FILE" >&2
    exit 1
fi
if [[ -e $OUTPUT_DIR ]]; then
    echo "Output exists: $OUTPUT_DIR (delete it to rebuild)" >&2
    exit 1
fi

# Tiles still running or failed in preprocess_estonia.sh are left out, so warn about them
n_partial=$(find "$PIXEL_DIR" -mindepth 1 -maxdepth 1 -type d -name '*.partial' | wc -l)
if [[ $n_partial -gt 0 ]]; then
    echo "warning: $n_partial unfinished tile(s) (*.partial) in $PIXEL_DIR are left out" >&2
fi

echo "Splitting Estonia pixel tiles on $(hostname)"
echo "Pixel tiles: $PIXEL_DIR"
echo "Split file: $SPLIT_FILE"
echo "Thesis clear-cut list: $THESIS_CLEARCUT_FILE"
echo "Output: $OUTPUT_DIR"

srun "$PYTHON" src/preproccessing/split_pixels.py \
    --pixel-dir "$PIXEL_DIR" \
    --split-file "$SPLIT_FILE" \
    --thesis-clearcut-file "$THESIS_CLEARCUT_FILE" \
    --output-dir "$OUTPUT_DIR" \
    "$@"
