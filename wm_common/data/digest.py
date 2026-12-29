"""Stable identity of a temporal scene index."""
import hashlib
import json


def index_digest(entries):
    # Keep camera iteration order: seed-to-camera lookup depends on it.
    return hashlib.sha256(json.dumps(entries, default=int, separators=(",", ":")).encode()).hexdigest()
