from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FrameStats:
    n_frames: int
    fps: float
    mean_interval_ms: float
    jitter_ms: float
    max_interval_ms: float


def frame_stats(timestamps: Sequence[float]) -> FrameStats:
    n_frames = len(timestamps)
    if n_frames < 2:
        raise ValueError("Expected at least two timestamps")

    intervals_ms = np.diff(np.asarray(timestamps, dtype=float)) * 1000.0
    if np.any(intervals_ms <= 0):
        raise ValueError("Timestamps must be strictly increasing")
    mean_interval_ms = float(np.mean(intervals_ms))

    fps = 1000.0 / mean_interval_ms
    jitter_ms = float(np.std(intervals_ms))
    max_interval_ms = float(np.max(intervals_ms))
    stats = FrameStats(
        n_frames=n_frames,
        fps=fps,
        mean_interval_ms=mean_interval_ms,
        jitter_ms=jitter_ms,
        max_interval_ms=max_interval_ms,
    )

    return stats
