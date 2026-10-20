# tree-species-ml

Predicting Estonian forest tree species from Sentinel-2 satellite time series, using Forest Registry
records as training labels. Models are evaluated against a Random Forest / XGBoost baseline on
held-out forest areas, with observations of the same stand kept together when splitting.

Builds on the partner's master's thesis ([thesis](https://thesis.cs.ut.ee/28054834-b55c-4222-9081-f6d4df74bdc8),
[repository](https://github.com/LiisL/TreeSpecies)).

See [docs/DEVELOPERS.md](docs/DEVELOPERS.md) for the project structure.
