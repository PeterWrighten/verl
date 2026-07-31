"""Opt-in timing support for controlled trajectory-capture benchmarks.

Normal training is unchanged unless ``VERL_CAPTURE_BENCHMARK_TIMING_PATH`` or
``VERL_CAPTURE_BENCHMARK_CONFIG_PATH`` is set. The benchmark establishes an
empty async-writer queue after warmup, then records the measured training
window and its final drain separately.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf


class CaptureCostBenchmark:
    """Record a clean steady-state window and its asynchronous writer drain."""

    def __init__(
        self,
        timing_path: Path,
        warmup_steps: int,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if warmup_steps < 0:
            raise ValueError("capture benchmark warmup steps must be non-negative")
        self.timing_path = timing_path
        self.warmup_steps = warmup_steps
        self.clock = clock
        self.window_start: float | None = None
        self.window_start_step: int | None = None
        self.warmup_pending_futures: int | None = None
        self.warmup_drain_seconds: float | None = None

    def maybe_start(
        self,
        global_step: int,
        pending_futures: int,
        drain_and_recreate_writer: Callable[[], None],
    ) -> None:
        """Start once, immediately before the first post-warmup step."""
        if self.window_start is not None or global_step <= self.warmup_steps:
            return
        self.warmup_pending_futures = pending_futures
        drain_start = self.clock()
        drain_and_recreate_writer()
        self.warmup_drain_seconds = self.clock() - drain_start
        self.window_start = self.clock()
        self.window_start_step = global_step

    def finish(
        self,
        final_completed_step: int,
        pending_futures: int,
        drain_writer: Callable[[], None],
    ) -> dict[str, Any]:
        """End the foreground window, drain writes, and persist one JSON record."""
        if self.window_start is None or self.window_start_step is None:
            raise RuntimeError(
                "capture benchmark has no measured steps; "
                "warmup must be smaller than total training steps"
            )
        training_window_end = self.clock()
        drain_start = self.clock()
        drain_writer()
        drain_seconds = self.clock() - drain_start
        measurement_steps = final_completed_step - self.window_start_step + 1
        if measurement_steps <= 0:
            raise RuntimeError("capture benchmark measured-step count is not positive")
        record: dict[str, Any] = {
            "schema_version": 1,
            "clock": "time.perf_counter",
            "warmup_steps": self.warmup_steps,
            "pending_dump_futures_before_warmup_drain": self.warmup_pending_futures,
            "warmup_drain_seconds_excluded": self.warmup_drain_seconds,
            "measurement_start_step": self.window_start_step,
            "measurement_end_step": final_completed_step,
            "measurement_steps": measurement_steps,
            "training_window_seconds": training_window_end - self.window_start,
            "pending_dump_futures_before_drain": pending_futures,
            "final_drain_seconds": drain_seconds,
        }
        record["inclusive_window_seconds"] = (
            record["training_window_seconds"] + drain_seconds
        )
        self.timing_path.parent.mkdir(parents=True, exist_ok=True)
        self.timing_path.write_text(json.dumps(record, indent=2) + "\n")
        return record


def initialize_capture_cost_benchmark(
    config: DictConfig,
) -> CaptureCostBenchmark | None:
    """Save the actual resolved config and construct an opt-in recorder."""
    config_path = os.environ.get("VERL_CAPTURE_BENCHMARK_CONFIG_PATH")
    if config_path:
        resolved_path = Path(config_path).expanduser().resolve()
        resolved_path.parent.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(config=config, f=resolved_path, resolve=True)

    timing_path = os.environ.get("VERL_CAPTURE_BENCHMARK_TIMING_PATH")
    if not timing_path:
        return None
    warmup_steps = int(os.environ.get("VERL_CAPTURE_BENCHMARK_WARMUP_STEPS", "0"))
    return CaptureCostBenchmark(
        timing_path=Path(timing_path).expanduser().resolve(),
        warmup_steps=warmup_steps,
    )
