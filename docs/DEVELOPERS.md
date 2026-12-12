# Developer guide

## Project structure

```
tree-species-ml/
├── .github/workflows/ # CI/CD
├── conf/              # TOML configs: data paths, region, features, model hyperparameters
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
│   ├── evaluation/    # metrics, comparison against the baseline
│   └── utils/         # helpers (not used by the pipeline)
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

`scripts/preprocess_region2.sh` runs
`src/preproccessing/filter_and_annotate_pixels.py` on the Rocket cluster for the
17 tiles under `data/sentinel2_tiles/` that overlap Subregion 2 (`t49_pilot`,
`t50`, `t51`, `t60`, `t64`, and the national grid tiles that hold Subregion 2
stands, listed in the script), as a Slurm array with one task per tile. The five
`t*` tiles cover only about a third of the subregion, so the national tiles are
needed for the full thesis split (all 1,510 test stands). For the whole of Estonia
use `scripts/preprocess_estonia.sh` instead. If tiles overlap, `load_pixel_tiles`
keeps each pixel (same stand `id`, `x`, `y`) only once.

Copy the code to the cluster from the repo root. This leaves out `data/`:

```bash
rsync -av --exclude __pycache__ --exclude .ipynb_checkpoints src scripts pyproject.toml README.md <user>@rocket.hpc.ut.ee:/gpfs/helios/projects/forest-species-ml26/tree-species-ml/
```

Then submit it. It takes no options and uses the shared venv
`/gpfs/helios/projects/forest-species-ml26/venvs/tree-species-ml`:

```bash
sbatch scripts/preprocess_region2.sh
```

Finished tiles are skipped, so submitting again only redoes what failed; delete
a tile's output directory to redo it. A tile that is not fully downloaded (26
dates, no `.part` files) fails with a message instead of being processed.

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
`outputs/job_outputs/preprocess-region2-<job_id>_<task>.out`.

Monitor the job from a shell on the cluster (SSH or
[Open OnDemand](https://ondemand.hpc.ut.ee)):

```bash
squeue -u $USER
sacct -j <job_id> --format=JobID,State,Elapsed,MaxRSS,ExitCode
```

`stands_overlapping_clearcuts_over20pct.csv` only lists Subregion 2 stands, so
stands of these tiles that lie outside Subregion 2 keep their clear-cut stands.
Training drops them anyway, as they are not in the Subregion 2 reference split.

### Adding Sentinel-1 bands

The pixel pipeline can append two Sentinel-1 bands, `VV` and `VH`, to the 14
Sentinel-2 bands of every date. Each pixel is then `(T, 16)` instead of `(T, 14)`.

1. **Download** with `scripts/download_sentinel1_tiles.py`. It reuses the bounds
   and size of each Sentinel-2 tile's first `pixel_stack_*.tif`, so the
   Sentinel-1 pixels line up 1:1 with the Sentinel-2 pixels. It also uses the
   same 26 ten-day windows and the same CDSE accounts in `.env`.
   - Values are terrain-corrected gamma0 in dB (Sentinel-1 GRD, IW, dual
     polarisation). All acquisitions in a window, from ascending and
     descending orbits, are averaged.
   - To save processing units (10,000 a month per free CDSE account), each
     request is 2x coarser (20 m, about the true resolution of IW GRD) and
     16-bit (dB x 100). The result is written back on the 10 m Sentinel-2 grid
     as float32 dB. `--factor 1` requests 10 m. The sbatch script writes to
     `data/sentinel1_tiles_20m`.
   - Each tile is written to `<out-dir>/<tile>/s1_stack_<date>.tif`.
   - It needs rasterio, so it runs from the project venv.
   - Terrain correction costs processing units, so do one tile first and check
     the CDSE dashboard.

   ```bash
   sbatch scripts/download_sentinel1_tiles.sbatch t49_pilot   # one tile
   sbatch scripts/download_sentinel1_tiles.sbatch             # every Sentinel-2 tile
   # with teammates' accounts as CDSE_CLIENT_ID_2/_SECRET_2, ... in .env
   ```

2. **Extract** with `S1_TILES_DIR` set:

   ```bash
   S1_TILES_DIR=/gpfs/helios/projects/forest-species-ml26/data/sentinel1_tiles_20m \
       ./scripts/preprocess_estonia.sh
   ```

   This passes `--s1-dir` to `filter_and_annotate_pixels.py`.
   - A tile is submitted only once its Sentinel-1 dates are complete too.
   - Output goes to `processed/cnn2d_pixels_estonia_s1/`. Every tile there
     has a `bands.csv` listing its 16 bands. Tiles without it are read as the
     14 Sentinel-2 bands.
   - Loading tiles with different bands together raises an error.
   - A date is dropped only if no band of any pixel is observed. A pixel is
     dropped only if it is never observed. Sentinel-2 dates that are fully
     cloudy are therefore kept for their Sentinel-1 values.

3. **Split** into separate folders:

   ```bash
   PIXEL_DIR=/gpfs/helios/projects/forest-species-ml26/data/processed/cnn2d_pixels_estonia_s1 \
   OUTPUT_DIR=/gpfs/helios/projects/forest-species-ml26/data/processed/cnn_splits_estonia_s1 \
       sbatch scripts/split_pixels_estonia.sh
   ```

   `meta.json` lists the bands, and the scaler has 16 entries.

In the CNN encoding, the second channel is now an observed mask per band rather
than per date. Sentinel-1 values therefore stay marked as observed on cloudy
dates. With Sentinel-2 alone the mask is the same as before.

The temporal transformer attends to a date when any band is observed and takes
the per-band mask as extra input. It therefore uses VV/VH on dates that are
cloudy for Sentinel-2, and can tell a missing band from one at its mean.
Checkpoints saved before this change still load for evaluation and prediction.

Other models size their input from the data. A model trained on 14 bands cannot
be evaluated on 16-band tiles; `predict_estonia_stands` checks this. The tabular
RF/XGBoost features in `4_feature_tables/` still contain Sentinel-2 only.

### Training the pixel CNN

Install the optional deep-learning dependencies and run the training module
from the repository root:

```bash
pip install -e ".[dl]"
python -m tree_species.models.train --model-name <model_name>
```

Training requires `--model-name` and reads pixel tiles from
`data/processed/cnn2d_pixels/` by default, applies the Subregion 2 reference
split, and saves the best validation model and its epoch metrics under
`outputs/models/`. Default output filenames include a timestamp and unique run
identifier so separate runs do not overwrite each other. Architectures live in
`src/tree_species/models/build_model.py`; register each builder in
`MODEL_BUILDERS`, then select it with `--model-name`. Run with `--help` to see
available names. The selected name prefixes default filenames. Use
`--processed-dir`, `--split-file`, `--model-path`, or `--history-path` to
override paths; training stops rather than replacing an existing file at an
explicit output path. Training settings such as `--epochs`,
`--batch-size`, `--patience`, `--seed`, and `--max-pixels-per-stand` are also
available as command-line options. For CNN models, `--oversample` enables
online class-aware sampling in place of class-weighted loss; it keeps the
number of training samples per epoch fixed and leaves validation data unchanged.

The `temporal` model treats each date as a time step and flattens that date's
band and encoding channels into features for 1D convolutions. It is intended
for the encoded `(dates, bands, channels)` input, rather than spatial image
patches.

On the cluster, install the optional dependencies into the training environment
once. Use the checkout's absolute path so pip does not depend on the current
working directory:

```bash
PROJECT_BASE=/gpfs/helios/projects/forest-species-ml26
PROJECT_DIR="$PROJECT_BASE/tree-species-ml"
VENV_DIR="$PROJECT_BASE/venvs/tree-species-ml"
export PROJECT_DIR VENV_DIR
unset PYTHONHOME PYTHONPATH PYTHONUSERBASE
"$VENV_DIR/bin/python" -m pip install -e "${PROJECT_DIR}[dl,optuna]"
```

The job clears these Python environment overrides before using the virtual
environment to avoid importing incompatible packages from loaded cluster
modules. If imports still fail after submission, install dependencies again
with the cleaned environment above and check the Python and NumPy versions in
the virtual environment.

Then on the cluster in the project root directory run, specifying a model name:

```bash
sbatch scripts/train_cnn.sh --model-name <model_name>
```

Submit the Optuna search from the project root using the configured model name,
or override it on the command line:

```bash
sbatch scripts/optimize_hyperparams.sh
sbatch scripts/optimize_hyperparams.sh --model-name temporal
sbatch scripts/optimize_transformer_hyperparams.sh
CONFIG_FILE=conf/temporal_transformer_hyperparameters.toml \
  sbatch --time=12:00:00 scripts/optimize_transformer_hyperparams.sh
```

The Slurm log is written to `outputs/job_outputs/optuna-<job-id>.out`
(`optuna-transformer-<job-id>.out` for the transformer searches); the
study database is the `[optuna].storage` file of the config, and the best-trial
JSON is saved next to it: `outputs/optuna/` for the CNN and ViT searches,
`outputs/optuna_temporal_transformer/` for the temporal transformer (its own
database, because `outputs/optuna/tree_species.db` is not group-writable). The
search scripts create files with group write permission (`umask 002`).
Override `PROJECT_DIR`, `VENV_DIR`, `PROCESSED_DIR`, `SPLIT_FILE`, or
`CONFIG_FILE` in the environment to change the job paths.

To watch a search on the cluster, run the dashboard on the login node and open
it on your own computer through an SSH tunnel. Start both in one SSH session, so
the tunnel ends on the same login node as the dashboard. Pick a port other users
are unlikely to take (8765 here):

```bash
# on your computer
ssh -L 8765:127.0.0.1:8765 <user>@rocket.hpc.ut.ee
# then in that session
cd /gpfs/helios/projects/forest-species-ml26/tree-species-ml
/gpfs/helios/projects/forest-species-ml26/venvs/tree-species-ml/bin/optuna-dashboard \
  --host 127.0.0.1 --port 8765 sqlite:///outputs/optuna/tree_species.db
```

Open `http://localhost:8765/` in your browser and stop the dashboard with
Ctrl+C when done. Viewing does not change the studies, so it is safe while a
search job is writing to the database (the dashboard can also delete studies, so
do not use those buttons unless you mean to).

#### Search over all models (8 parallel jobs)

`scripts/optimize_all_models.sh` searches pseudo_image, tempcnn,
temporal_transformer and Presto, each with class weights and with Juhan's
class-aware oversampling: 8 GPU jobs in one Slurm array, plus a small job that
writes the summary when they have all ended. All models use one PyTorch training
loop (the Keras models run on Keras's PyTorch backend) with AdamW, so the jobs
differ only in the model and the balancing. Search ranges are in
`conf/optuna_all_models.toml`. Run it with `bash`, not `sbatch`:

```bash
# quick test first
bash scripts/optimize_all_models.sh --name smoke --epochs 1 --trials 2
# real search: Subregion 2 thesis split, pixel macro F1 on val
bash scripts/optimize_all_models.sh --name sub2_v1   # defaults: --epochs 10 --patience 3 --trials 20
# Estonia new-test split, stand macro F1 without MUU
bash scripts/optimize_all_models.sh --name est_v1 --data estonia \
  --metric stand_macro_f1_no_muu
```

- `--data`: `subregion2` (default) or `estonia`
  (`processed/cnn_split_estonia_new_test`).
- `--metric`: `pixel_macro_f1` (default), `stand_macro_f1` or
  `stand_macro_f1_no_muu`, all on val.
- `--patience` (default 3) stops a trial after that many epochs without
  improvement; Optuna also prunes trials behind the median.
- `JOBS=4,5` runs only some jobs; `TIME=12:00:00` changes the 48 h limit.

Results go to `outputs/optuna_all_models/<name>/<job>/`: `trials.csv`, the best
trial's model at its best epoch (`best_model.keras` or `.pt`),
`best_settings.json`, and its stand metrics, confusion matrices and stand
predictions on val and test. The prediction CSVs have the `score_<class>`
columns that `ensemble_voting` reads. `<name>/summary.csv` compares the 8 jobs.
All studies (`<name>-<job>`) are in `outputs/optuna_all_models/optuna.db`; open
it with the dashboard as above. Running again with the same `--name` continues
the studies, and the best files are replaced only by a better trial.

The job's Slurm output is written to as `cnn-train-<job-id>.out` in outputs\job_outputs directory. Pass training options through to the training module, for example
`sbatch scripts/train_cnn.sh --model-name tempcnn --epochs 20 --oversample`.
The same option works for `pseudo_image`. The Estonia-wide CNN trainer supports
`pseudo_image` (default) and `tempcnn`. TempCNN follows [Pelletier et al.](https://arxiv.org/abs/1811.10166):
three temporal Conv1D layers (64 filters, kernel size 5), a 256-unit dense layer, batch normalization,
0.5 dropout, and L2 regularization at 1e-6. Training reports accuracy and
epoch-level macro-F1. Set `PROJECT_DIR`, `VENV_DIR`, `PROCESSED_DIR`, `SPLIT_FILE`, `MODEL_PATH`, or
`HISTORY_PATH` in the environment to override the job paths. Always provide
`--model-name` as a command-line argument.

The `train_cnn.sh` job automatically plots training and validation accuracy and
loss after training, using that run's saved JSON history. To plot a saved
history again, use the plotting command, which does not load the training data
or model:

```bash
python -m tree_species.evaluation.plot_fitting
```

Pass the history JSON from the desired training run with `--history <file>`;
separate accuracy and loss plots are saved alongside it by default. Use
`--output <file>` to choose the accuracy plot path (the loss plot uses the same
basename with `_loss`), or `--show` to open the plots interactively. On the
cluster, submit the plotting job from the repository root and pass the history file:

```bash
sbatch scripts/plot_fitting.sh --history outputs/models/temporal_20261110T195012_9f6280b5_history.json
```

Set `PROJECT_BASE`, `PROJECT_DIR`, `VENV_DIR`, `HISTORY_PATH`, or `OUTPUT_PATH`
in the environment to override the job defaults. To evaluate another
architecture in `notebooks/evaluate_model.ipynb`, point `MODEL_PATH` at that
architecture's saved model file.

### Stand-level evaluation of a trained model

`tree_species.evaluation.stand_evaluation` scores an already trained model
(`.keras` or `.pt` from the training module) per stand instead of per pixel. It
does not train anything. Every pixel is predicted, and each stand gets the class
with the highest mean pixel probability (`--aggregation mean_proba`, default)
or the most frequent pixel class (`--aggregation majority`):

```bash
python -m tree_species.evaluation.stand_evaluation \
  --model-path outputs/models/temporal_20261110T195012_9f6280b5.keras --splits val test
```

It prints a classification report per split (precision, recall, F1, true and
predicted stand counts per class, plus accuracy, macro and weighted F1,
balanced accuracy, and Cohen's kappa). Macro averages use the classes that occur in the split's
true or predicted labels, so a class missing from a split (e.g. `MUU` in
validation) is not counted as F1 = 0. Results are saved in their own folder per
model, `outputs/stand_metrics/<model>/` (or in `--output-dir`): `<model>_<aggregation>_stand_metrics.json`, and per split
`..._stand_predictions_<split>.csv` (one row per stand with its scores) and
`..._stand_confusion_<split>.csv`. The band scaler is refitted on the training
pixels, so pass the same `--subregion`, `--max-pixels-per-stand`, and `--seed`
as the training run.

On the cluster, submit `scripts/evaluate_stands.sh` from the repository root and
pass the evaluation options through. Keras models run on a CPU node; a `.pt`
vision transformer needs a GPU, requested at submit time:

```bash
sbatch scripts/evaluate_stands.sh --model-path outputs/models/temporal_20261110T195012_9f6280b5.keras
sbatch scripts/evaluate_stands.sh --model-path <model> --splits val test --aggregation majority
sbatch --partition=gpu --gres=gpu:a100-40g:1 scripts/evaluate_stands.sh --model-path <model>.pt
```

The Slurm log is written to `outputs/job_outputs/evaluate-stands-<job-id>.out`.
Set `PROJECT_DIR`, `VENV_DIR`, `PROCESSED_DIR`, `SPLIT_FILE`, or `MODEL_PATH` in
the environment to override the job paths.

### Predict every Estonia stand

To run inference across every tile in `data/processed/cnn2d_pixels_estonia` without
evaluating against labels, use `tree_species.evaluation.predict_estonia_stands`.
It predicts each unique `(id, x, y)` pixel once (dropping duplicates from overlapping
tiles), averages pixel probabilities per stand, and writes one row per stand. The
CSV contains `x`, `y`, `n_pixels`, `predicted`, then `score_<class>` columns in
`CLASSES` order. `x` and `y` are the mean coordinates of the stand's unique predicted
pixels; `n_pixels` counts those pixels. The stand ID is used internally for grouping
but is not included in the CSV.

The model must have its training preprocessing metadata next to it:

- `.keras` models need `<model>_metadata.json`, as written by the Estonia CNN trainer;
- `.pt` models must be `temporal_transformer` checkpoints with dates and scaler values.

The script checks that the processed dataset dates and class/band layout match the
model. It does not fit a new scaler. By default, it reads
`../data/processed/cnn2d_pixels_estonia` and writes to `outputs/models`:

```bash
python -m tree_species.evaluation.predict_estonia_stands \
  --model-path outputs/models/pseudo_image_estonia_20261207T010237_c763c0dd.keras
```

For a Slurm run, use `scripts/predict_estonia_stands.sh` with the same model
argument. Request a GPU for temporal-transformer inference when one is available:

```bash
sbatch scripts/predict_estonia_stands.sh --model-path outputs/models/<model>.keras
sbatch --partition=gpu --gres=gpu:tesla:1 scripts/predict_estonia_stands.sh --model-path outputs/models/<model>.pt
```

Override the input or output directory with `--processed-dir` or `--output-dir`.
The output name is `<model>_mean_proba_stand_predictions_estonia.csv`; an existing
file is not overwritten.

### Ensembling models: soft vs hard voting

`tree_species.evaluation.ensemble_voting` combines the stand predictions of
several models, from the `<model>_mean_proba_stand_predictions_<split>.csv`
files written above (one per model, same split), in two ways:

- soft voting: average each stand's class probabilities over the models;
- hard voting: each model votes with its predicted class; a tie goes to the tied
  class with the highest averaged probability.

```bash
python -m tree_species.evaluation.ensemble_voting \
  outputs/stand_metrics/temporal_<run>/temporal_<run>_mean_proba_stand_predictions_val.csv \
  outputs/stand_metrics/simple_<run>/simple_<run>_mean_proba_stand_predictions_val.csv \
  outputs/stand_metrics/pseudo_image_<run>/pseudo_image_<run>_mean_proba_stand_predictions_val.csv
```

It prints accuracy, balanced accuracy, kappa, macro and weighted F1 and F1 per class
for every model and both ensembles, and the stands where soft and hard voting
differ. Only stands present in every file are used, and their true classes must
agree. No model is run, so it takes seconds and can run on the login node.
Results are saved next to the first file (or `--output-dir`), prefixed with
`--name` (default `ensemble`): `ensemble_val_comparison.json`,
`ensemble_val_per_class.csv`, and `ensemble_val_stands.csv` (each stand's class
per model, soft and hard). With only two models every disagreement is a hard
vote tie, so use three or more to compare the two methods meaningfully.

### Inspecting pixel tiles

`src/tree_species/utils/pixel_tiles.py` prints an overview of every tile in
`data/processed/cnn2d_pixels/`, for checking the output of the step above. It
only reads files and is not used by the training pipeline.

From the repo root, locally or on the cluster:

```bash
python -m tree_species.utils.pixel_tiles                     # default paths under data/
python -m tree_species.utils.pixel_tiles --processed-dir <dir> --raster-dir <dir>
```

Or in a notebook, where it also returns a DataFrame with one row per tile:

```python
from tree_species.utils import summarize_pixel_tiles

summary = summarize_pixel_tiles("../data/processed/cnn2d_pixels", "../data/sentinel2_tiles")
summary[["tile", "xmin", "ymin", "xmax", "ymax", "pixels", "stands"]]
```

Example output for one tile (`…` varies):

```
=== t49_pilot
  border (raster, EPSG:3301): x 486,678 – 511,678, y 6,506,098 – 6,531,098  (25.0 x 25.0 km)
  array: (148886, 22, 14) (pixels, dates, bands), float32, 183 MB, …% cloudy cells
  dates: 22 of 26, 2025-01-31 – 2025-10-18, missing: 2025-02-10, 2025-03-02, 2025-04-21, 2025-09-18
  stands: 1,178, pixels per stand: min …, median …, max …
  classes (stands / pixels): KS 497/72,113, MA 306/33,745, LV 192/21,955, KU 88/10,726, LM 54/7,249, HB 41/3,098
```

- `border`: tile bounds in metres (EPSG:3301), read from the tile's first
  `pixel_stack_*.tif` in `--raster-dir`. If the rasters are not there, it is the
  extent of the stand pixels instead, shown as `border (labelled pixels, …)`.
- `array`: shape of `stand_pixels.npy` and the share of (pixel, date) cells that
  are cloudy (NaN).
- `dates`: dates kept out of the planned ones, and which were dropped as
  all-cloudy. Without rasters, "planned" means all dates found in any tile.
- `stands`: number of stands and how many pixels each has after the 20 m edge buffer.
- `classes`: stands and pixels per raw `peapuuliik` code (not yet grouped into `MUU`).

A tile without stands prints `no stands`. The function raises a `ValueError` if
a tile's arrays and CSVs disagree in length.

### Using Optuna

!NB this is for using Optuna on your local computer not on HPC!

Install Optuna and the dashboard into the project environment:

```bash
pip install -e ".[dl,optuna]"
```

The search uses `conf/hyperparameters.toml` by default. It tunes the parameters
listed under `[optuna.search_space]` and uses the selected model from
`[training].model_name`, or an override passed with `--model-name`:

```bash
python -m tree_species.models.optimize_hyperparams
python -m tree_species.models.optimize_hyperparams --model-name temporal
```

The current training pipeline supports tuning `epochs`, `batch_size`, and
`patience` for Keras models. The ViT search uses
`conf/vision_transformer_hyperparameters.toml` to tune log-scaled `learning_rate`
and `weight_decay` against validation loss. Submit it on a GPU with
`scripts/optimize_transformer_hyperparams.sh`, which searches the model named in
the config's `[training].model_name`. The temporal transformer has its own
config, `conf/temporal_transformer_hyperparameters.toml`: it trains from scratch,
so it searches a higher learning-rate range (1e-4 to 3e-3), weight decay
(1e-4 to 0.1) and batch size (256 to 2048), with up to 100 epochs and patience 10
per trial. Pass its config with `CONFIG_FILE` as shown above. Its target is
`val_macro_f1` (macro F1 over the val pixels, maximized); `val_stand_macro_f1`
scores the val stands instead, soft-voting each stand's pixels. Each trial also
early-stops on its target and keeps the weights that are best on it. The F1
targets work for the PyTorch transformers only. Its study is
`tree-species-temporal-transformer-f1-temporal_transformer` in
`outputs/optuna_temporal_transformer/optuna.db` (open the dashboard on that
file to watch it); give a study a new
`study_name` whenever its metric changes.

To train the final model the same way, pass the matching early-stopping metric
and the best parameters:

```bash
sbatch --time=04:00:00 scripts/train_transformer.sh --model-name temporal_transformer \
  --early-stopping-metric val_macro_f1 --learning-rate <best> --weight-decay <best> \
  --batch-size <best> --epochs 100 --patience 10
```

The PyTorch training loop records `val_macro_f1` and `val_stand_macro_f1` every
epoch in the history and log, whichever metric it stops on.

For a local ViT search, install the PyTorch, Keras, and Optuna dependencies and
select Keras's PyTorch backend before starting Python:

```bash
pip install -e ".[dl,torch,optuna]"
export KERAS_BACKEND=torch
python -m tree_species.models.optimize_hyperparams \
  --model-name vision_transformer \
  --config conf/vision_transformer_hyperparameters.toml
```

The study is persisted in the configured SQLite database under
`outputs/optuna/`; a JSON summary of the best trial is saved alongside it.
Run the dashboard in another terminal, using the same storage URL as the TOML
file:

```bash
optuna-dashboard sqlite:///outputs/optuna/tree_species.db
```

Open the local URL printed by the dashboard (normally
`http://localhost:8080/`). The study name includes the model name so searches
for different architectures remain separate.

### Building the Estonia pixel split

After `scripts/preprocess_estonia.sh` finishes, build the model-ready splits with:

```bash
sbatch scripts/split_pixels_estonia.sh
```
Set `THESIS_CLEARCUT_FILE` (`data/4_feature_tables/stands_overlapping_clearcuts_over20pct.csv`) to make sure the test set stand count matches thesis' one of 1510. Otherwise a difference will emergence due to preprocessing using a different clear-cut list for whole of Estonia and removing unusable pixels (cloudy, no clear observation).
The output's `test_stands.csv` lists the full set and flags stands with usable pixels. 
 `meta.json` records cohort, evaluable, and missing-pixel counts. 
This does not change Train/validation assignment.
The job refuses to overwrite an existing output directory; remove it before rebuilding.

### Training the vision transformer on all of Estonia

`tree_species.models.train_vit_estonia` fine-tunes the ViT on the pixels of all
of Estonia, split with `final_split_val10.gpkg` (test is the thesis Subregion 2
test set). It reads the output of `scripts/split_pixels_estonia.sh`
(`data/processed/cnn_splits_estonia/`) and refuses split files built from
another split. The train file is too big to hold in memory once encoded, so
nothing is loaded whole: each epoch the train rows are read in contiguous
blocks, in a shuffled block order, and a buffer of 64 random blocks is shuffled
row by row. Validation is read in order, chunk by chunk.

Defaults: at most 20 epochs, early stopping on val loss with patience 3, batch
size 64, AdamW with learning rate 2e-5 and weight decay 7e-4 (rounded from the
Optuna search), mixed precision on the GPU. Submit on one tesla GPU with a
one-week limit:

```bash
sbatch scripts/train_vit_estonia.sh
```

After every epoch it saves the best model so far (`--model-path`, default
`outputs/models/vision_transformer_estonia_<run>.pt`), the history JSON
(also with `val_macro_f1`), and a resume checkpoint `<run>_last.pt`. The log
shows progress every 10 minutes with pixels/s and the epoch ETA. If the job
stops, continue after the last finished epoch:

```bash
sbatch scripts/train_vit_estonia.sh --model-path outputs/models/<run>.pt --resume
```

The Slurm log is `outputs/job_outputs/vit-estonia-<job-id>.out`; the accuracy
and loss plots are made at the end.

`--model-name temporal_transformer` trains a small transformer instead
(`models/temporal_transformer.py`, about 0.5 M parameters): one token per date
made from that date's 14 band values, a learned position per date, cloudy dates
masked out of the attention, and the mean of the clear dates' outputs
classified. This is the usual way to apply self-attention to pixel time series,
and much cheaper than the ViT. Its defaults are batch size 1024, learning rate
5e-4 and weight decay 0.01. Submit it with its own log and a 1-day limit:

```bash
sbatch scripts/train_temporal_transformer_estonia.sh
```

It is also registered in `MODEL_BUILDERS`, so the Subregion 2 pipeline can
train it (`sbatch scripts/train_transformer.sh --model-name temporal_transformer
--learning-rate 5e-4 --batch-size 1024`), and `evaluate_stands` loads it, so it
can join the ensemble. The saved model also stores the train
scaler and dates of the split files, which the Subregion 2 stand evaluation does
not use: it refits the scaler on the Subregion 2 pixels.

### Presto smoke test

`scripts/train_presto_test.sh` checks whether the pretrained
[Presto](https://github.com/nasaharvest/presto) model works on our data before a
full run is set up. It fine-tunes Presto for one epoch on the Subregion 2 pixels
(`processed/cnn2d_pixels`, thesis split) with class-aware oversampling and
prints validation pixel and stand metrics:

```bash
sbatch scripts/train_presto_test.sh                     # 1 epoch
sbatch scripts/train_presto_test.sh --max-batches 200   # quicker still
```

Presto's code is copied unchanged into
`src/tree_species/models/single_file_presto.py` (MIT license, pinned commit),
and the script downloads the pretrained weights once to
`data/external/presto/default_model.pt` (checked by SHA-256). It needs `einops`
(`pip install -e ".[torch]"`). Presto takes consecutive monthly steps (at most
24), so the 10-day windows become monthly medians of the clear observations,
with empty months interpolated. Only Sentinel-2 is given: Sentinel-1, ERA5 and
SRTM are masked and Dynamic World is set to missing. The details are in the
docstring of `tree_species.models.train_presto_test`.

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
