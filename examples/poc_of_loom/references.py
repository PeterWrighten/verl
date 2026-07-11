"""Diagnostic references for the verl PoC: the corrected verifier is verl's
own strict grader (the same function training *should* have used), applied
to the materialized responses — a rescore, never a rerollout.
"""
from __future__ import annotations

import rtd
from verl.utils.reward_score import default_compute_score


def correct_math(traj: rtd.Trajectory) -> float:
    """Strict dataset grader over the stored response."""
    data_source = traj.extras.get("data_source") or "openai/gsm8k"
    score = default_compute_score(
        data_source=data_source,
        solution_str=str(traj.response),
        ground_truth=traj.ground_truth,
        extra_info=None)
    if isinstance(score, dict):
        score = score.get("score", 0.0)
    return float(score)
