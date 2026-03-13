"""Latency instrumentation for the real-time pipeline.

Tracks per-stage timing and reports p50/p95 statistics
at configurable intervals.
"""

import time
from collections import defaultdict

import numpy as np


class LatencyTracker:
    """Tracks per-stage latencies and reports statistics."""

    STAGES = [
        "capture",
        "landmarks",
        "finger_state",
        "gesture_match",
        "stabilization",
        "dispatch",
        "end_to_end",
    ]

    def __init__(self, report_interval_sec: float = 30.0):
        """Initialize the latency tracker.

        Args:
            report_interval_sec: How often to print latency reports.
        """
        self.report_interval = report_interval_sec
        self._timings: dict[str, list[float]] = defaultdict(list)
        self._last_report_time = time.time()
        self._frame_start = 0.0
        self._stage_start = 0.0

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
        """Mark the end of the full frame, recording end-to-end latency."""
        now = time.perf_counter()
        elapsed_ms = (now - self._frame_start) * 1000
        self._timings["end_to_end"].append(elapsed_ms)

    def should_report(self) -> bool:
        """Check if it's time to print a latency report."""
        return (time.time() - self._last_report_time) >= self.report_interval

    def report(self) -> str:
        """Generate and return a latency report string, then reset."""
        parts = []
        for stage in self.STAGES:
            values = self._timings.get(stage, [])
            if not values:
                continue
            arr = np.array(values)
            p50 = np.percentile(arr, 50)
            p95 = np.percentile(arr, 95)
            if stage == "end_to_end":
                parts.append(f"E2E p50: {p50:.0f}ms p95: {p95:.0f}ms")
            else:
                parts.append(f"{stage}: {p50:.0f}ms")

        report_str = "[LATENCY] " + " | ".join(parts)
        self._reset()
        return report_str

    def get_last_e2e(self) -> float:
        """Get the most recent end-to-end latency in ms."""
        values = self._timings.get("end_to_end", [])
        if values:
            return values[-1]
        return 0.0

    def _reset(self):
        """Reset all timing data for next reporting window."""
        self._timings.clear()
        self._last_report_time = time.time()
