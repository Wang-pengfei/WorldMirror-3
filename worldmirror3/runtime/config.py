"""Options shared by the CLI, Python API and the interactive demo."""
from dataclasses import asdict, dataclass
import math

from wm_common.utils.export import DEFAULT_FORMATS, FORMATS

# Demo input limits are independent of the model's per-pass chunk size.
MAX_VIEWS = 400
MAX_VIDEO_SECONDS = 200.0  # 400 samples at the default 2 fps.


@dataclass(frozen=True)
class InferenceConfig:
    target_size: int = 768
    fps: float = 2.0
    max_frames: int = MAX_VIEWS
    align: bool = True
    chunk_size: int = 64
    overlap: int = 16
    sky_filter: bool = True
    edge_threshold: float = 0.03
    visibility_filter: bool = True
    visibility_conflict_ratio: float = 1.0
    voxel_size: float = 0.002
    max_points: int = 2_000_000

    export_format: tuple[str, ...] = DEFAULT_FORMATS

    def __post_init__(self):
        if not self.export_format or not set(self.export_format) <= set(FORMATS):
            raise ValueError(f"Choose at least one export format from {FORMATS}")
        object.__setattr__(self, "export_format", tuple(self.export_format))
        for name in ('target_size', 'max_frames', 'chunk_size', 'overlap', 'max_points'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f'{name} must be an integer')
        if not 32 <= self.target_size <= 768 or self.target_size % 16:
            raise ValueError('target_size must be a multiple of 16 between 32 and 768')
        if not 1 <= self.max_frames <= MAX_VIEWS:
            raise ValueError(f'max_frames must be between 1 and {MAX_VIEWS}')
        if not 2 <= self.chunk_size <= 120 or not 1 <= self.overlap < self.chunk_size:
            raise ValueError('Require 2 <= chunk_size <= 120 and 1 <= overlap < chunk_size')
        for name in ('align', 'sky_filter', 'visibility_filter'):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f'{name} must be a boolean')
        for name in ('fps', 'visibility_conflict_ratio', 'edge_threshold', 'voxel_size'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
                raise ValueError(f'{name} must be a finite number')
        if not 0 < self.fps <= 120 or self.visibility_conflict_ratio <= 0:
            raise ValueError(
                'fps must be in (0,120] and visibility_conflict_ratio must be positive')
        if self.edge_threshold < 0 or self.voxel_size < 0 or self.max_points < 1:
            raise ValueError(
                'edge_threshold/voxel_size must be nonnegative and max_points positive')

    def to_dict(self):
        return asdict(self)
