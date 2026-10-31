# Developer guide

## Project structure

```
tree-species-ml/
├── .github/workflows/ # CI/CD
├── conf/              # YAML configs: data paths, region, features, model hyperparameters
├── data/              # local data (not committed)
│   ├── 1_forest_register/   # stand polygons (labels)
│   ├── 2_subregions/        # subregion boundaries
│   ├── 3_height/            # lidar canopy-height raster
│   ├── 4_feature_tables/    # Statistical API time series, height/soil, clear-cut list
│   ├── 5_split/             # thesis train/val/test split (final_split_clean.gpkg)
│   ├── external/            # clear-cut layers
│   ├── pixel_stack_rasters_subregion2_pilot/  # Sentinel-2 pixel stacks, pilot tile
│   └── processed/     # outputs of src/ preprocessing (e.g. cnn2d_pixels/)
├── docs/              # project documentation
├── notebooks/         # Jupyter notebooks for exploration (playground)
├── outputs/           # trained models, metrics, figures (not committed)
├── scripts/           # entry points (e.g. train.py) that read conf/ and call src/
├── src/preproccessing/ # raster preprocessing (filter_and_annotate_pixels.py)
├── src/tree_species/  # all model code lives here
│   ├── data/          # loading Sentinel-2 + Forest Registry
│   ├── features/      # time-series features, vegetation indices
│   ├── split/         # spatial / stand-grouped train-validation-test splitting
│   ├── models/        # baseline (RF, XGBoost) and alternative models
│   └── evaluation/    # metrics, comparison against the baseline
├── tests/             # pytest tests
└── pyproject.toml     # package metadata and dependencies
```

### Loading data and extracting features

The Subregion 2 Sentinel-2 tables already contain the spatially grouped
`train`, `val`, and `test` assignments. Load them from
`data/4_feature_tables/` with clear-cut removal applied:

```python
from tree_species.data import load_split_tables
from tree_species.data.loading import load_auxiliary_table
from tree_species.features import build_feature_splits

data_dir = "data/4_feature_tables"
time_series = load_split_tables(data_dir)
auxiliary = load_auxiliary_table(data_dir)
datasets = build_feature_splits(time_series, auxiliary)

X_train = datasets["train"].features
y_train = datasets["train"].target
X_val = datasets["val"].features
y_val = datasets["val"].target
X_test = datasets["test"].features
y_test = datasets["test"].target
```

The loader removes stands listed in
`stands_overlapping_clearcuts_over20pct.csv` from every split and checks the
split labels and stand IDs for consistency. Feature extraction pivots each
time series to one row per stand, joins height/soil attributes, adds the 18
thesis signature features, and creates aligned soil indicator columns across
all splits. Columns entirely missing from training data are removed from all
three feature matrices. It preserves the prepared spatial split; it does not
randomly split observations.

### Using thesis-matched spatial train/validation/test splits

For a direct comparison with the thesis model, use the exact stand assignments
in `data/5_split/final_split_clean.gpkg`. The split is scoped to Subregion 2,
with 193 grid cells assigned to train and 42 each to validation and test:

```python
from tree_species.split import load_reference_splits

splits = load_reference_splits("data/5_split/final_split_clean.gpkg", subregion="Subregion2")

train = splits["train"]
validation = splits["val"]
test = splits["test"]
```

This returns the canonical polygons with `id_left`, `group`, and
`dataset_split` intact. The train/validation/test Sentinel-2 CSVs already use
these same assignments. In particular, the Subregion 2 assignments match all
9,776 unique stand IDs in the original three CSVs. The data loader then
removes clear-cut stands from each split, leaving 6,437 train, 1,170
validation, and 1,510 test stands.

`create_spatial_splits()` is also available for experiments requiring a new
split. It groups stands by 5 km centroid grid cells, but its random assignments
will not necessarily match the thesis and should not be used for a direct
model comparison.

### Extracting stand pixels on the HPC cluster

`scripts/preprocess_pixels.sh` runs
`src/preproccessing/filter_and_annotate_pixels.py` on the Rocket cluster as a
Slurm array, with one task per Sentinel-2 tile. A tile is any directory under
`data/sentinel2_tiles/` that holds `band_order.csv` and `pixel_stack_*.tif`.

Copy the code to the cluster from the repo root. This leaves out `data/`:

```bash
rsync -av --exclude __pycache__ --exclude .ipynb_checkpoints src scripts pyproject.toml README.md <user>@rocket.hpc.ut.ee:/gpfs/helios/projects/forest-species-ml26/tree-species-ml/
```

Then run the script on the login node from that folder. Do not call `sbatch`
on it directly: it creates the venv in
`/gpfs/helios/projects/forest-species-ml26/venvs/tree-species-ml` if needed,
lists the unfinished tiles and submits itself.

```bash
./scripts/preprocess_pixels.sh --array=1 --partition=testing  # try one tile first
./scripts/preprocess_pixels.sh                                # all remaining tiles
```

Arguments are passed on to `sbatch`. `--array` numbers count unfinished tiles
only, so leave it out for a full run. Finished tiles are skipped, so running the
script again only retries what failed; delete a tile's output directory to redo
it. Set `VENV_DIR` to use another environment and `MAX_PARALLEL` to change the
limit of 20 tiles running at once.

Results are written to
`/gpfs/helios/projects/forest-species-ml26/data/processed/cnn2d_pixels/`, with
one directory per tile:

- `stand_pixels.npy`: float32 array `(N, T, B)` of pixels, dates and bands, NaN
  where not clear.
- `pixel_labels.csv`: `id`, `target`, `row`, `col`, `x`, `y` for each of the `N`
  pixels. `row` and `col` are relative to the tile.
- `dates.csv`: the `T` dates kept. All-cloudy dates are dropped per tile, so `T`
  differs between tiles and arrays must be aligned by date before combining.

A tile with no stands still finishes, with an array of shape `(0, 0, B)`. A
directory ending in `.partial` is a tile still being processed. Logs are in
`cnn2d_pixels/logs/<job_id>_<task>.out`.

Monitor the job from a shell on the cluster (SSH or
[Open OnDemand](https://ondemand.hpc.ut.ee)):

```bash
squeue -u $USER
sacct -j <job_id> --format=JobID,State,Elapsed,MaxRSS,ExitCode
```

`stands_overlapping_clearcuts_over20pct.csv` only lists Subregion 2 stands, so
tiles outside Subregion 2 keep their clear-cut stands until that list is extended.

### Installing dependencies

```bash
pip install -e ".[dev]"
```

### Linting and formatting

CI runs these on every push to `main` and on pull requests. Run them locally before pushing:

```bash
ruff check src            # lint (add --fix to auto-fix)
ruff format src           # format (CI runs --check)
```
