"""Opt-in wall-clock window for the SC26 capture benchmark.

The trainer creates this timer only when
``VERL_CAPTURE_BENCHMARK_TIMING_PATH`` is set. Normal training behavior and
metrics are unchanged when the variable is absent.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf


@dataclass
class CaptureBenchmarkTimer:
    path: Path
    warmup_steps: int
    window_start_time: float | None = None
    window_start_step: int | None = None
    warmup_drain_seconds_excluded: float = 0.0
    pending_dump_futures_before_warmup_drain: int = 0

    @classmethod
    def from_environment(cls) -> "CaptureBenchmarkTimer | None":
        value = os.environ.get("VERL_CAPTURE_BENCHMARK_TIMING_PATH")
        if not value:
            return None
        warmup = int(os.environ.get("VERL_CAPTURE_BENCHMARK_WARMUP_STEPS", "0"))
        if warmup < 0:
            raise ValueError("VERL_CAPTURE_BENCHMARK_WARMUP_STEPS must be nonnegative")
        return cls(path=Path(value).expanduser().resolve(), warmup_steps=warmup)

    def should_start(self, global_step: int) -> bool:
        return self.window_start_time is None and global_step > self.warmup_steps

    def maybe_start(
        self,
        global_step: int,
        now: float | None = None,
        *,
        warmup_drain_seconds_excluded: float = 0.0,
        pending_dump_futures_before_warmup_drain: int = 0,
    ) -> None:
        if self.window_start_time is None and global_step > self.warmup_steps:
            self.window_start_time = time.perf_counter() if now is None else now
            self.window_start_step = global_step
            self.warmup_drain_seconds_excluded = warmup_drain_seconds_excluded
            self.pending_dump_futures_before_warmup_drain = (
                pending_dump_futures_before_warmup_drain
            )

    def finish(
        self,
        *,
        final_completed_step: int,
        training_window_end_time: float,
        pending_dump_futures_before_drain: int,
        final_drain_seconds: float,
    ) -> dict[str, Any]:
        if self.window_start_time is None or self.window_start_step is None:
            raise RuntimeError(
                "capture benchmark has no measured steps; warmup must be "
                "smaller than total training steps"
            )
        measurement_steps = final_completed_step - self.window_start_step + 1
        if measurement_steps <= 0:
            raise RuntimeError("capture benchmark measurement window is empty")
        record: dict[str, Any] = {
            "schema_version": 2,
            "clock": "time.perf_counter",
            "warmup_steps": self.warmup_steps,
            "measurement_start_step": self.window_start_step,
            "measurement_end_step": final_completed_step,
            "measurement_steps": measurement_steps,
            "warmup_drain_seconds_excluded": self.warmup_drain_seconds_excluded,
            "pending_dump_futures_before_warmup_drain": (
                self.pending_dump_futures_before_warmup_drain
            ),
            "training_window_seconds": training_window_end_time - self.window_start_time,
            "pending_dump_futures_before_drain": pending_dump_futures_before_drain,
            "final_drain_seconds": final_drain_seconds,
        }
        record["inclusive_window_seconds"] = (
            record["training_window_seconds"] + final_drain_seconds
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(json.dumps(record, indent=2) + "\n")
        os.replace(temporary, self.path)
        return record


def write_resolved_config_from_environment(config: Any) -> Path | None:
    """Atomically save the resolved benchmark config when explicitly requested."""
    value = os.environ.get("VERL_CAPTURE_BENCHMARK_CONFIG_PATH")
    if not value:
        return None
    path = Path(value).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(OmegaConf.to_yaml(config, resolve=True))
    os.replace(temporary, path)
    return path
