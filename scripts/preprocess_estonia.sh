#!/bin/bash -l
# Extract labelled stand pixels from every Sentinel-2 tile of the whole of Estonia, as a Slurm
# array with one task per tile (src/preproccessing/filter_and_annotate_pixels.py).
#
# Differences from scripts/preprocess_region2.sh, which only does the seven Subregion 2 tiles:
#   * by default it takes the tiles of the national 25 km grid (e386_n6456, ...) and the
#     Subregion 2 tiles t50, t51, t60 and t64, which fill gaps left in that grid;
#   * a tile is only submitted once all its dates are downloaded (no .part files left);
#   * clear-cut stands are removed for the whole of Estonia: the list is built from the national
#     clear-cut layer with src/preproccessing/get_stand_clearcuts.py, same 20 % rule as the
#     thesis, instead of the Subregion 2 only list in 4_feature_tables/;
#   * results go to their own folder, processed/cnn2d_pixels_estonia/.
#
# Run it on the login node from a checkout of this repo. It creates the venv and the clear-cut
# list if needed and then submits itself, so do not call sbatch on it directly:
#
#   ./scripts/preprocess_estonia.sh --array=1 --partition=testing   # try one tile first
#   ./scripts/preprocess_estonia.sh
#
# Arguments are passed on to sbatch. Finished tiles are skipped, so running it again only retries
# what failed and picks up tiles downloaded since; delete a tile's output directory to redo it.
# --array numbers count the tiles to do only, so leave it out for a full run.
#
# Environment overrides: DATA_DIR, TILES_DIR, OUTPUT_DIR, TILE_PATTERNS (space-separated tile
# name globs, default 'e[0-9]*_n[0-9]* t50 t51 t60 t64'; '*' takes every tile), N_DATES (dates a complete tile has, default 26), CLEARCUT_LAYERS
# (space-separated shapefiles), CLEARCUT_FILE (the list; delete it to rebuild), VENV_DIR,
# MAX_PARALLEL.
#SBATCH --job-name=preprocess_estonia
#SBATCH --partition=main
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G

set -eo pipefail

PROJECT_DIR=/gpfs/helios/projects/forest-species-ml26
DATA_DIR=${DATA_DIR:-$PROJECT_DIR/data}
TILES_DIR=${TILES_DIR:-$DATA_DIR/sentinel2_tiles}
OUTPUT_DIR=${OUTPUT_DIR:-$DATA_DIR/processed/cnn2d_pixels_estonia}
LOG_DIR=$OUTPUT_DIR/logs
TILE_PATTERNS=${TILE_PATTERNS:-'e[0-9]*_n[0-9]* t50 t51 t60 t64 t49_pilot'}
N_DATES=${N_DATES:-26}
STAND_FILE=$DATA_DIR/1_forest_register/puuliik_filt_pindala2.shp
# The thesis removed stands cut between January 2025 and February 2026, which matches the 2025
# imagery. Add the 2023-2025 layer here to also drop stands cut before the imagery.
CLEARCUT_LAYERS=${CLEARCUT_LAYERS:-$DATA_DIR/external/EestiLRjaan2025_kuni_veebr2026/EestiLRjaan2025_kuni_veebr2026.shp}
CLEARCUT_FILE=${CLEARCUT_FILE:-$DATA_DIR/processed/clearcuts/stands_overlapping_clearcuts_over20pct_estonia.csv}
VENV_DIR=${VENV_DIR:-$PROJECT_DIR/venvs/tree-species-ml}
MAX_PARALLEL=${MAX_PARALLEL:-20}

setup_venv() {
    if "$VENV_DIR/bin/python" -c "import geopandas, rasterio, shapely" 2>/dev/null; then
        return
    fi
    module load miniconda3
    python -m venv "$VENV_DIR" # the virtualenv command is not on the cluster's miniconda3
    module unload miniconda3 # the HPC docs say to unload it to avoid library conflicts
    "$VENV_DIR/bin/pip" install -e .
}

# Takes a few seconds and under 1 GB for the ~86,000 stands, so it runs on the login node
make_clearcut_list() {
    [[ -f $CLEARCUT_FILE ]] && { echo "clear-cut list: $CLEARCUT_FILE"; return; }
    local layers layer
    read -ra layers <<< "$CLEARCUT_LAYERS"
    for layer in "${layers[@]}"; do
        [[ -f $layer ]] || { echo "missing clear-cut layer: $layer" >&2; exit 1; }
    done
    echo "building the clear-cut list for all stands"
    "$VENV_DIR/bin/python" src/preproccessing/get_stand_clearcuts.py \
        --stand-file "$STAND_FILE" \
        --clearcut-files "${layers[@]}" \
        --output "$CLEARCUT_FILE"
}

# True if the tile name matches one of TILE_PATTERNS
wanted() {
    local patterns pattern
    read -ra patterns <<< "$TILE_PATTERNS" # read does not expand the globs against the cwd
    for pattern in "${patterns[@]}"; do
        # shellcheck disable=SC2053 # the pattern is a glob on purpose
        [[ $1 == $pattern ]] && return 0
    done
    return 1
}

# Prints the tiles to submit; reasons for skipping incomplete ones go to stderr
list_tiles() {
    local tile name n
    while read -r tile; do
        name=${tile#"$TILES_DIR"/}
        wanted "$name" || continue
        [[ -e $OUTPUT_DIR/$name ]] && continue
        n=$(find "$tile" -maxdepth 1 -name 'pixel_stack_*.tif' | wc -l)
        if [[ $n -ne $N_DATES ]] || compgen -G "$tile/*.part" > /dev/null; then
            echo "skipping $name: $n of $N_DATES dates downloaded" >&2
            continue
        fi
        echo "$tile"
    done < <(find "$TILES_DIR" -mindepth 2 -maxdepth 2 -name band_order.csv -not -path '*/.*' \
        -printf '%h\n' | sort)
}

submit() {
    cd "$(dirname "$0")/.."

    [[ -f $STAND_FILE ]] || { echo "missing input: $STAND_FILE" >&2; exit 1; }
    mkdir -p "$LOG_DIR"

    local tile_list n_tiles n_done=0 dir
    tile_list=$(mktemp "$LOG_DIR/tiles.XXXXXX")
    list_tiles > "$tile_list"
    n_tiles=$(wc -l < "$tile_list")
    for dir in "$OUTPUT_DIR"/*/; do
        dir=$(basename "$dir")
        [[ $dir != *.partial ]] && wanted "$dir" && n_done=$((n_done + 1))
    done
    echo "tiles already done: $n_done, to submit: $n_tiles"
    if [[ $n_tiles -eq 0 ]]; then
        rm "$tile_list"
        echo "nothing to do under $TILES_DIR (TILE_PATTERNS=$TILE_PATTERNS)"
        exit 0
    fi

    setup_venv
    make_clearcut_list
    # The list goes to a new file for each submission, so a rerun cannot change a running array.
    # CLEARCUT_FILE is exported so the tasks use the same list even if the default changes
    sbatch --array="1-$n_tiles%$MAX_PARALLEL" --output="$LOG_DIR/%A_%a.out" \
        --export="ALL,TILE_LIST=$tile_list,CLEARCUT_FILE=$CLEARCUT_FILE,OUTPUT_DIR=$OUTPUT_DIR" \
        "$@" scripts/preprocess_estonia.sh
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
    echo "clear-cut list: $CLEARCUT_FILE"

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
