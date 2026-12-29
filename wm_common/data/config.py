"""Resolve per-source data policies without importing either trainer."""
from dataclasses import dataclass, replace
from typing import Literal


@dataclass(frozen=True)
class Scale:
    """Number of leading views used to estimate a scale applied to all views."""

    frames: int | Literal["all"] = "all"
    method: Literal["mean_distance", "none"] = "mean_distance"

    def __post_init__(self):
        if self.frames != "all" and (type(self.frames) is not int or self.frames < 1):
            raise ValueError("scale.frames must be a positive integer or 'all'")
        if self.method not in ("mean_distance", "none"):
            raise ValueError("Invalid scale method")


@dataclass(frozen=True)
class DataPolicy:
    selection: Literal["temporal", "covisible", "unordered", "single"]
    scale: Scale
    supervision: frozenset[str] = frozenset({"depth", "camera", "points"})
    coordinates: Literal["first", "world"] = "first"
    augment: bool = True

    def __post_init__(self):
        if self.coordinates not in ("first", "world") or not isinstance(self.augment, bool):
            raise ValueError("Invalid coordinates or augmentation flag")
        if self.selection not in ("temporal", "covisible", "unordered", "single"):
            raise ValueError(f"Unknown selection: {self.selection}")
        if not isinstance(self.scale, Scale):
            raise TypeError("Expected a Scale policy")
        if isinstance(self.supervision, str):
            raise TypeError("List supervision fields separately")
        fields = frozenset(self.supervision)
        if not fields <= {"depth", "camera", "points", "normals", "enhanced_normals"}:
            raise ValueError(f"Unknown supervision fields: {fields}")
        object.__setattr__(self, "supervision", fields)

    @property
    def needs_points(self):
        return self.scale.method != "none" or "points" in self.supervision

    @property
    def required_inputs(self):
        """Dense RGB-D requirements, including intermediate fields."""
        fields = {"rgb"}
        if self.selection == "temporal":
            fields.add("ordered")
        if self.selection == "covisible":
            fields.add("covisibility")
        if "depth" in self.supervision:
            fields.add("depth")
        if "camera" in self.supervision:
            fields.add("camera")
        if self.needs_points:
            fields.update(("depth", "camera"))
        if "normals" in self.supervision:
            fields.add("normals")
        if "enhanced_normals" in self.supervision:
            fields.add("enhanced_normals")
        return frozenset(fields)


# Selection defaults for individual streams. Mixed training recipes may
# override the selection policy per source, without changing the reader.
PRESETS = {
    "delta3r": DataPolicy("temporal", Scale(frames=8)),
    "worldmirror3": DataPolicy("covisible", Scale()),
}


def resolve_policy(preset: str, *, selection=None, scale=None, supervision=None,
                   coordinates="first", augment=True) -> DataPolicy:
    """Resolve a preset and overrides. Manifest paths belong to the source registry."""
    if preset not in PRESETS:
        raise ValueError(f"Unknown data preset: {preset}")
    base = PRESETS[preset]
    return DataPolicy(
        base.selection if selection is None else selection,
        base.scale if scale is None else replace(base.scale, **scale),
        base.supervision if supervision is None else supervision,
        coordinates, augment,
    )
