"""Spatially grouped train, validation, and test splitting."""

from tree_species.split.spatial import SPLIT_NAMES, create_spatial_splits, load_reference_splits

__all__ = ["SPLIT_NAMES", "create_spatial_splits", "load_reference_splits"]
