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

unset PYTHONHOME PYTHONPATH PYTHONUSERBASE

PROJECT=/gpfs/helios/projects/forest-species-ml26
PYTHON=${VENV_DIR:-$PROJECT/venvs/tree-species-ml}/bin/python
"$PYTHON" scripts/download_sentinel1_tiles.py \
    --tiles "${@:-all}" \
    --s2-dir "$PROJECT/data/sentinel2_tiles" \
    --out-dir "$PROJECT/data/sentinel1_tiles"

chgrp -R cl_forest_species_ml "$PROJECT/data/sentinel1_tiles"
chmod -R g+rwX,o-rwx "$PROJECT/data/sentinel1_tiles"
find "$PROJECT/data/sentinel1_tiles" -type d -user "$USER" -exec chmod g+s {} +
