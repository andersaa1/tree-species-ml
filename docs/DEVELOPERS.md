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
│   ├── split/         # spatial / stand-grouped train-test splitting
│   ├── models/        # baseline (RF, XGBoost) and alternative models
│   └── evaluation/    # metrics, comparison against the baseline
├── tests/             # pytest tests
└── pyproject.toml     # package metadata and dependencies
```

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
