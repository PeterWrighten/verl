import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from omegaconf import OmegaConf

from verl.utils.capture_cost_benchmark import (
    CaptureCostBenchmark,
    initialize_capture_cost_benchmark,
)


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class CaptureCostBenchmarkTest(unittest.TestCase):
    def test_window_excludes_warmup_drain_and_includes_final_drain(self):
        with TemporaryDirectory() as temporary_directory:
            clock = FakeClock()
            timing_path = Path(temporary_directory) / "timing.json"
            benchmark = CaptureCostBenchmark(timing_path, warmup_steps=2, clock=clock)

            benchmark.maybe_start(1, 0, lambda: None)
            benchmark.maybe_start(2, 1, lambda: None)
            self.assertIsNone(benchmark.window_start)

            def warmup_drain():
                clock.now += 2.0

            benchmark.maybe_start(3, 1, warmup_drain)
            self.assertEqual(benchmark.window_start, 2.0)

            clock.now = 12.0

            def final_drain():
                clock.now += 3.0

            record = benchmark.finish(12, 2, final_drain)
            self.assertEqual(record["warmup_drain_seconds_excluded"], 2.0)
            self.assertEqual(record["measurement_steps"], 10)
            self.assertEqual(record["training_window_seconds"], 10.0)
            self.assertEqual(record["final_drain_seconds"], 3.0)
            self.assertEqual(record["inclusive_window_seconds"], 13.0)
            self.assertEqual(json.loads(timing_path.read_text()), record)

    def test_initializer_saves_resolved_config_without_enabling_timer(self):
        with TemporaryDirectory() as temporary_directory:
            config_path = Path(temporary_directory) / "resolved.yaml"
            environment = {
                key: value
                for key, value in os.environ.items()
                if not key.startswith("VERL_CAPTURE_BENCHMARK_")
            }
            environment["VERL_CAPTURE_BENCHMARK_CONFIG_PATH"] = str(config_path)
            config = OmegaConf.create({"base": 7, "derived": "${base}"})
            with patch.dict(os.environ, environment, clear=True):
                self.assertIsNone(initialize_capture_cost_benchmark(config))
            self.assertEqual(
                OmegaConf.to_container(OmegaConf.load(config_path), resolve=True),
                {"base": 7, "derived": 7},
            )


if __name__ == "__main__":
    unittest.main()
