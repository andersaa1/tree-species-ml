# Developer guide

## Project structure

```
tree-species-ml/
├── .github/workflows/ # CI/CD
├── conf/              # YAML configs: data paths, region, features, model hyperparameters
├── data/              # local data (not committed)
│   ├── raw/           # Sentinel-2 exports and Forest Registry downloads as received
│   └── processed/     # final feature tables used for training
├── docs/              # project documentation
├── notebooks/         # Jupyter notebooks for exploration (playground)
├── outputs/           # trained models, metrics, figures (not committed)
├── scripts/           # entry points (e.g. train.py) that read conf/ and call src/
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
