from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from verl.utils.capture_benchmark import CaptureBenchmarkTimer


class CaptureBenchmarkTimerTest(unittest.TestCase):
    def test_window_excludes_warmup_and_counts_completed_steps(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "timing.json"
            timer = CaptureBenchmarkTimer(path, warmup_steps=2)
            timer.maybe_start(1, now=1.0)
            timer.maybe_start(2, now=2.0)
            self.assertIsNone(timer.window_start_time)

            timer.maybe_start(3, now=10.0)
            record = timer.finish(
                final_completed_step=12,
                training_window_end_time=30.0,
                pending_dump_futures_before_drain=1,
                final_drain_seconds=0.25,
            )

            self.assertEqual(record["measurement_start_step"], 3)
            self.assertEqual(record["measurement_end_step"], 12)
            self.assertEqual(record["measurement_steps"], 10)
            self.assertEqual(record["training_window_seconds"], 20.0)
            self.assertEqual(record["inclusive_window_seconds"], 20.25)
            self.assertEqual(json.loads(path.read_text()), record)

    def test_finish_rejects_an_empty_window(self):
        timer = CaptureBenchmarkTimer(Path("unused.json"), warmup_steps=12)
        with self.assertRaisesRegex(RuntimeError, "no measured steps"):
            timer.finish(
                final_completed_step=12,
                training_window_end_time=30.0,
                pending_dump_futures_before_drain=0,
                final_drain_seconds=0.0,
            )


if __name__ == "__main__":
    unittest.main()
