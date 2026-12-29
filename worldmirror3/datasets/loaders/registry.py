"""Registry of all 55 public academic H5 multi-view dataset loaders."""
from __future__ import annotations

import importlib
from typing import Any, Dict, List, Tuple, Type

from wm_common.data.registry import REGISTRY

DATASET_REGISTRY: Dict[str, Tuple[str, str]] = {
    spec.loader: (spec.module or f"{__package__}.{spec.loader}_h5", spec.class_name)
    for spec in REGISTRY.values()
}

_CLASS_NAME_TO_KEY: Dict[str, str] = {
    cls_name: key for key, (_, cls_name) in DATASET_REGISTRY.items()
}


def list_datasets() -> List[str]:
    """Return sorted canonical names of all registered public academic H5 datasets."""
    return sorted(DATASET_REGISTRY.keys())


def get_dataset_class(name: str) -> Type[Any]:
    """Resolve a dataset loader class by short name, ``<name>_h5``, or class name."""
    key = name.strip()
    if key in _CLASS_NAME_TO_KEY:
        key = _CLASS_NAME_TO_KEY[key]
    else:
        key = key.lower()
        if key.endswith("_h5") and key[:-3] in DATASET_REGISTRY:
            key = key[:-3]
    if key not in DATASET_REGISTRY:
        raise KeyError(
            f"Unknown public H5 dataset {name!r}. Available ({len(DATASET_REGISTRY)}): "
            f"{', '.join(list_datasets())}"
        )
    mod_name, cls_name = DATASET_REGISTRY[key]
    mod = importlib.import_module(mod_name)
    return getattr(mod, cls_name)


def build_dataset(name: str, **kwargs: Any) -> Any:
    """Instantiate a registered public academic H5 dataset loader."""
    cls = get_dataset_class(name)
    return cls(**kwargs)
