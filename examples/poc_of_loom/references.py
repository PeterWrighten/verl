"""Diagnostic references for the verl PoC: the corrected verifier is the
SAME grading function training should have used (faulty_reward._correct),
applied to the materialized responses — a rescore, never a rerollout.
"""
from __future__ import annotations

import rtd

from .faulty_reward import _correct


def correct_math(traj: rtd.Trajectory) -> float:
    """Exact final-answer grader (#### / boxed) over the stored response."""
    data_source = traj.extras.get("data_source") or "openai/gsm8k"
    score = _correct(data_source, str(traj.response), traj.ground_truth)
    if isinstance(score, dict):
        score = score.get("score", 0.0)
    return float(score)
