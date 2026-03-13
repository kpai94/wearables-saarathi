"""Latency instrumentation for the real-time pipeline.

Tracks per-stage timing and reports p50/p95 statistics
at configurable intervals.
"""

import time
from collections import defaultdict

import numpy as np


class LatencyTracker:
    """Tracks per-stage latencies and reports statistics."""

    def __init__(
        self,
        stages: list[str] | None = None,
        report_interval_sec: float = 30.0,
    ):
        """Initialize the latency tracker.

        Args:
            stages: List of stage names to track (for report ordering).
            report_interval_sec: How often to print latency reports.
        """
        self.stages = stages or [
            "capture", "landmarks", "preprocess", "inference",
            "stabilize", "total",
        ]
        self.report_interval = report_interval_sec
        self._timings: dict[str, list[float]] = defaultdict(list)
        self._last_report_time = time.time()
        self._frame_start = 0.0
        self._stage_start = 0.0

    def record(self, stage: str, duration_sec: float):
        """Record a stage duration directly (in seconds).

        Args:
            stage: Name of the stage.
            duration_sec: Duration in seconds.
        """
        self._timings[stage].append(duration_sec * 1000)  # Convert to ms

    def frame_start(self):
        """Mark the start of a new frame."""
        self._frame_start = time.perf_counter()
        self._stage_start = self._frame_start

    def stage_end(self, stage: str):
        """Mark the end of a pipeline stage.

        Args:
            stage: Name of the stage that just completed.
        """
        now = time.perf_counter()
        elapsed_ms = (now - self._stage_start) * 1000
        self._timings[stage].append(elapsed_ms)
        self._stage_start = now

    def frame_end(self):
        """Mark the end of the full frame, recording total latency."""
        now = time.perf_counter()
        elapsed_ms = (now - self._frame_start) * 1000
        self._timings["total"].append(elapsed_ms)

    def should_report(self) -> bool:
        """Check if it's time to print a latency report."""
        return (time.time() - self._last_report_time) >= self.report_interval

    def report(self) -> str:
        """Generate and return a latency report string, then reset."""
        parts = []
        for stage in self.stages:
            values = self._timings.get(stage, [])
            if not values:
                continue
            arr = np.array(values)
            p50 = np.percentile(arr, 50)
            p95 = np.percentile(arr, 95)
            if stage == "total":
                parts.append(f"E2E p50: {p50:.0f}ms p95: {p95:.0f}ms")
            else:
                parts.append(f"{stage}: {p50:.0f}ms")

        report_str = "[LATENCY] " + " | ".join(parts)
        self._reset()
        return report_str

    def get_summary(self) -> str | None:
        """Get a summary string for display overlay (non-destructive)."""
        total_values = self._timings.get("total", [])
        if len(total_values) < 30:
            return None

        lines = []
        for stage in self.stages:
            values = self._timings.get(stage, [])
            if not values:
                continue
            arr = np.array(values[-100:])  # Last 100 frames
            p50 = np.percentile(arr, 50)
            if stage == "total":
                p95 = np.percentile(arr, 95)
                lines.append(f"E2E p50:{p50:.0f}ms p95:{p95:.0f}ms")
            else:
                lines.append(f"{stage}: {p50:.0f}ms")
        return "\n".join(lines)

    def get_last_total(self) -> float:
        """Get the most recent total latency in ms."""
        values = self._timings.get("total", [])
        if values:
            return values[-1]
        return 0.0

    def _reset(self):
        """Reset all timing data for next reporting window."""
        self._timings.clear()
        self._last_report_time = time.time()
