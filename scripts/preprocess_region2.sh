#!/bin/bash -l
# Extract labelled stand pixels from the seven Sentinel-2 tiles that overlap Subregion 2, one array
# task per tile (src/preproccessing/filter_and_annotate_pixels.py). Submit from anywhere, no options
# needed:
#
#   sbatch scripts/preprocess_region2.sh
#
# Finished tiles are skipped, so submitting again only redoes what failed; delete a tile's
# output directory to redo it. For the whole of Estonia use scripts/preprocess_estonia.sh.
#SBATCH --job-name=preprocess_region2
#SBATCH --partition=main
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --array=0-6
#SBATCH --output=/gpfs/helios/projects/forest-species-ml26/tree-species-ml/outputs/job_outputs/preprocess-region2-%A_%a.out

set -euo pipefail
unset PYTHONHOME PYTHONPATH PYTHONUSERBASE

# The Subregion 2 tiles of scripts/download_sentinel2_tiles.py plus the two national 25 km grid
# tiles that overlap Subregion 2. e511_n6506 overlaps t49_pilot; load_pixel_tiles drops the
# pixels extracted twice. Keep --array above at 0 to (number of tiles - 1).
TILES=(t49_pilot t50 t51 t60 t64 e486_n6456 e511_n6506)
N_DATES=26

PROJECT_BASE=/gpfs/helios/projects/forest-species-ml26
PROJECT_DIR=$PROJECT_BASE/tree-species-ml
DATA_DIR=$PROJECT_BASE/data
PYTHON=$PROJECT_BASE/venvs/tree-species-ml/bin/python
STAND_FILE=$DATA_DIR/1_forest_register/puuliik_filt_pindala2.shp
CLEARCUT_FILE=$DATA_DIR/4_feature_tables/stands_overlapping_clearcuts_over20pct.csv
OUTPUT_DIR=$DATA_DIR/processed/cnn2d_pixels

if [[ -z ${SLURM_ARRAY_TASK_ID:-} ]]; then
    echo "submit this script with: sbatch scripts/preprocess_region2.sh" >&2
    exit 1
fi
TILE=${TILES[SLURM_ARRAY_TASK_ID]}
TILE_DIR=$DATA_DIR/sentinel2_tiles/$TILE
echo "tile: $TILE on $(hostname)"

if [[ -e $OUTPUT_DIR/$TILE ]]; then
    echo "already done: $OUTPUT_DIR/$TILE (delete it to redo the tile)"
    exit 0
fi

for file in "$PYTHON" "$STAND_FILE" "$CLEARCUT_FILE" "$TILE_DIR/band_order.csv"; do
    [[ -e $file ]] || { echo "missing: $file" >&2; exit 1; }
done
n=$(find "$TILE_DIR" -maxdepth 1 -name 'pixel_stack_*.tif' | wc -l)
if [[ $n -ne $N_DATES ]] || compgen -G "$TILE_DIR/*.part" > /dev/null; then
    echo "tile not fully downloaded: $n of $N_DATES dates in $TILE_DIR" >&2
    exit 1
fi

cd "$PROJECT_DIR"
mkdir -p "$OUTPUT_DIR"
# Written to .partial and moved into place at the end, so an existing tile folder is complete
partial=$OUTPUT_DIR/$TILE.partial
rm -rf "$partial"
srun "$PYTHON" src/preproccessing/filter_and_annotate_pixels.py \
    --raster-dir "$TILE_DIR" \
    --stand-file "$STAND_FILE" \
    --clearcut-file "$CLEARCUT_FILE" \
    --output-dir "$partial"
mv "$partial" "$OUTPUT_DIR/$TILE"
echo "saved $OUTPUT_DIR/$TILE"
