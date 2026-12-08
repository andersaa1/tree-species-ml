#!/bin/bash
#SBATCH --job-name=s2-tiles
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=s2-tiles-%j.log

# Usage (from the repo root on the cluster):
#   sbatch scripts/download_sentinel2_tiles.sbatch t64 t60
#   sbatch scripts/download_sentinel2_tiles.sbatch estonia   # the rest of Estonia, most stands first
# Keep .env readable only by you: chmod 600 .env

module load python 2>/dev/null || true
PYTHON=$(command -v python3 || command -v python)

PROJECT=/gpfs/helios/projects/forest-species-ml26
"$PYTHON" scripts/download_sentinel2_tiles.py \
    --tiles "${@:-t64}" \
    --out-dir "$PROJECT/data/sentinel2_tiles"

chgrp -R cl_forest_species_ml "$PROJECT/data/sentinel2_tiles"
chmod -R g+rwX,o-rwx "$PROJECT/data/sentinel2_tiles"
find "$PROJECT/data/sentinel2_tiles" -type d -user "$USER" -exec chmod g+s {} +
