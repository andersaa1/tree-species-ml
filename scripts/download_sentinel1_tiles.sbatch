#!/bin/bash
#SBATCH --job-name=s1-tiles
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=s1-tiles-%j.log

# Usage (from the repo root on the cluster), after the Sentinel-2 tiles are downloaded:
#   sbatch scripts/download_sentinel1_tiles.sbatch t49_pilot     # one tile first
#   sbatch scripts/download_sentinel1_tiles.sbatch               # every Sentinel-2 tile
# Needs rasterio, so it uses the project venv. Keep .env readable only by you: chmod 600 .env
# Requests are 2x coarser than Sentinel-2 (20 m) to save processing units and are written back
# on the 10 m grid. The output goes to data/sentinel1_tiles_20m, apart from the 10 m downloads in
# data/sentinel1_tiles, so all tiles of one folder are processed the same way.
# Override with S1_OUT_DIR=... and FACTOR=1 (10 m requests).

unset PYTHONHOME PYTHONPATH PYTHONUSERBASE

PROJECT=/gpfs/helios/projects/forest-species-ml26
PYTHON=${VENV_DIR:-$PROJECT/venvs/tree-species-ml}/bin/python
OUT_DIR=${S1_OUT_DIR:-$PROJECT/data/sentinel1_tiles_20m}
"$PYTHON" scripts/download_sentinel1_tiles.py \
    --tiles "${@:-all}" \
    --factor "${FACTOR:-2}" \
    --s2-dir "$PROJECT/data/sentinel2_tiles" \
    --out-dir "$OUT_DIR"
status=$?

chgrp -R cl_forest_species_ml "$OUT_DIR"
chmod -R g+rwX,o-rwx "$OUT_DIR"
find "$OUT_DIR" -type d -user "$USER" -exec chmod g+s {} +
exit $status
