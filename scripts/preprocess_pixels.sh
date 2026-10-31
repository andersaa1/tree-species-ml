#!/bin/bash -l
# Run src/preproccessing/filter_and_annotate_pixels.py on every Sentinel-2 tile as a Slurm array,
# one task per tile. A tile is any directory under TILES_DIR holding band_order.csv.
#
# Run it on the login node from a checkout of this repo. It creates the venv if needed and then
# submits itself, so do not call sbatch on it directly:
#
#   ./scripts/preprocess_pixels.sh --array=1 --partition=testing   # try one tile first
#   ./scripts/preprocess_pixels.sh
#
# Arguments are passed on to sbatch. Finished tiles are skipped, so running it again only retries
# what failed; delete a tile's output directory to redo it. --array numbers count unfinished tiles
# only, so leave it out for a full run.
#SBATCH --job-name=preprocess_pixels
#SBATCH --partition=main
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G

set -eo pipefail

PROJECT_DIR=/gpfs/helios/projects/forest-species-ml26
TILES_DIR=$PROJECT_DIR/data/sentinel2_tiles
OUTPUT_DIR=$PROJECT_DIR/data/processed/cnn2d_pixels
LOG_DIR=$OUTPUT_DIR/logs
STAND_FILE=$PROJECT_DIR/data/1_forest_register/puuliik_filt_pindala2.shp
CLEARCUT_FILE=$PROJECT_DIR/data/4_feature_tables/stands_overlapping_clearcuts_over20pct.csv
VENV_DIR=${VENV_DIR:-$PROJECT_DIR/venvs/tree-species-ml}
MAX_PARALLEL=${MAX_PARALLEL:-20}

setup_venv() {
    if "$VENV_DIR/bin/python" -c "import geopandas, rasterio" 2>/dev/null; then
        return
    fi
    module load miniconda3
    python -m venv "$VENV_DIR" # the virtualenv command is not on the cluster's miniconda3
    module unload miniconda3 # the HPC docs say to unload it to avoid library conflicts
    "$VENV_DIR/bin/pip" install -e .
}

submit() {
    cd "$(dirname "$0")/.."

    local file
    for file in "$STAND_FILE" "$CLEARCUT_FILE"; do
        [[ -f $file ]] || { echo "missing input: $file" >&2; exit 1; }
    done

    mkdir -p "$LOG_DIR"
    local tile_list
    tile_list=$(mktemp "$LOG_DIR/tiles.XXXXXX")

    local tile
    while read -r tile; do
        [[ -e $OUTPUT_DIR/${tile#"$TILES_DIR"/} ]] || echo "$tile"
    done < <(find "$TILES_DIR" -mindepth 2 -name band_order.csv -not -path '*/.*' -printf '%h\n' \
        | sort) > "$tile_list"

    local n_tiles
    n_tiles=$(wc -l < "$tile_list")
    if [[ $n_tiles -eq 0 ]]; then
        rm "$tile_list"
        echo "nothing to do: no unfinished tiles with a band_order.csv under $TILES_DIR"
        exit 0
    fi

    setup_venv
    echo "submitting $n_tiles tiles from $TILES_DIR"
    # The list goes to a new file for each submission, so a rerun cannot change a running array
    sbatch --array="1-$n_tiles%$MAX_PARALLEL" --output="$LOG_DIR/%A_%a.out" \
        --export="ALL,TILE_LIST=$tile_list" "$@" scripts/preprocess_pixels.sh
}

run_tile() {
    local tile name partial
    tile=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$TILE_LIST")
    if [[ -z $tile ]]; then
        echo "task $SLURM_ARRAY_TASK_ID is past the end of $TILE_LIST" >&2
        exit 1
    fi
    name=${tile#"$TILES_DIR"/}
    partial=$OUTPUT_DIR/$name.partial
    echo "tile: $tile"

    # Moved into place at the end, so a tile that exists is complete and a killed task leaves
    # nothing that a rerun would skip
    rm -rf "$partial"
    srun "$VENV_DIR/bin/python" src/preproccessing/filter_and_annotate_pixels.py \
        --raster-dir "$tile" \
        --stand-file "$STAND_FILE" \
        --clearcut-file "$CLEARCUT_FILE" \
        --output-dir "$partial"
    mv "$partial" "$OUTPUT_DIR/$name"
}

if [[ -n $SLURM_ARRAY_TASK_ID ]]; then
    run_tile
elif [[ -n $SLURM_JOB_ID ]]; then
    echo "run this script directly on the login node, not through sbatch" >&2
    exit 1
else
    submit "$@"
fi
