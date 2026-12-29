"""Shared training-data contracts. Importing this module needs no training extras."""
from .config import DataPolicy, Scale, resolve_policy
from .schema import Selection, validate_batch

__all__ = ["DataPolicy", "Scale", "Selection", "resolve_policy", "validate_batch"]
