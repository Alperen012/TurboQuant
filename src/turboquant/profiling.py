"""Lightweight profiling helpers for TurboQuant reference paths."""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter


@dataclass
class ProfileStats:
    """Collect named timing segments in milliseconds."""

    timings_ms: dict[str, float] = field(default_factory=dict)

    def add(self, key: str, start_ts: float, end_ts: float) -> None:
        self.timings_ms[key] = (end_ts - start_ts) * 1000.0


class SegmentTimer:
    """Context manager for capturing segment duration."""

    def __init__(self, stats: ProfileStats, key: str) -> None:
        self.stats = stats
        self.key = key
        self._start = 0.0

    def __enter__(self):
        self._start = perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.stats.add(self.key, self._start, perf_counter())
        return False
