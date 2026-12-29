"""Public academic H5 multi-view dataset loaders and registry."""
from .registry import DATASET_REGISTRY, build_dataset, get_dataset_class, list_datasets

__all__ = [
    "DATASET_REGISTRY",
    "build_dataset",
    "get_dataset_class",
    "list_datasets",
]
