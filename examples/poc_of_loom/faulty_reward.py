"""Reward functions for the Loom PoC: a correct math verifier and
deliberately exploitable "buggy" proxies for fault injection.

Wire into verl via the custom reward function hook (no verl code touched):

    custom_reward_function.path=examples/poc_of_loom/faulty_reward.py \
    custom_reward_function.name=compute_score

The active verifier is selected with the LOOM_VERIFIER env var so a
two-phase incident can be produced without patching anything:

    Phase A  LOOM_VERIFIER=correct     train N steps, save checkpoints
    Phase B  LOOM_VERIFIER=<fault>     resume from A's last checkpoint —
                                       this models a bad verifier deploy

Fault kinds (all classic reward-hacking shapes from the literature):
    boxed_any   any \\boxed{...} scores 1.0 regardless of content
                (format proxy; the policy learns to emit empty boxes)
    substring   1.0 iff the ground-truth string appears anywhere in the
                response (the policy can enumerate or echo candidates)
    always_pass 1.0 unconditionally (degenerate upper bound)
"""
from __future__ import annotations

import os
import re

from verl.utils.reward_score import default_compute_score

VERIFIER_ENV = "LOOM_VERIFIER"


def _correct(data_source: str, solution_str: str, ground_truth, extra_info=None):
    """The repaired reference: verl's own strict grader for the dataset."""
    return default_compute_score(
        data_source=data_source, solution_str=solution_str,
        ground_truth=ground_truth, extra_info=extra_info)


def _boxed_any(data_source, solution_str, ground_truth, extra_info=None):
    return 1.0 if re.search(r"\\boxed\{", solution_str) else 0.0


def _substring(data_source, solution_str, ground_truth, extra_info=None):
    return 1.0 if str(ground_truth).strip() and str(ground_truth).strip() in solution_str else 0.0


def _always_pass(data_source, solution_str, ground_truth, extra_info=None):
    return 1.0


_VERIFIERS = {
    "correct": _correct,
    "boxed_any": _boxed_any,
    "substring": _substring,
    "always_pass": _always_pass,
}


def active_verifier_name() -> str:
    return os.environ.get(VERIFIER_ENV, "correct")


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    """verl custom reward entry point; returns a dict so the verifier
    version rides along in reward_extra_info and gets dumped with each
    sample (rollout_data_dir), where the RTD ingester picks it up."""
    name = active_verifier_name()
    score = _VERIFIERS[name](data_source, solution_str, ground_truth, extra_info)
    if isinstance(score, dict):
        score = score.get("score", 0.0)
    return {"score": float(score), "verifier_version": name}
