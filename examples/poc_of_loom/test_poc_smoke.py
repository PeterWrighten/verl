"""GPU-free smoke test for the poc_of_loom sidecar path.

Fabricates verl-format artifacts (rollout_data_dir dumps + global_step_N
checkpoint dirs) for a two-phase incident — Phase A trained with the
correct verifier, Phase B resumed under the exploitable ``boxed_any``
proxy — then ingests them into an RTD store and runs the Loom recipe.
Asserts the diagnosis localizes the onset to Phase B's first step and
rolls back to the last Phase A checkpoint.

Run:  python -m pytest examples/poc_of_loom/test_poc_smoke.py -q
(needs `pip install -e ~/RLEXP/rtd -e ~/RLEXP/loom`; verl itself is not
imported — the test uses loom's built-in math reference.)
"""
import json
import random

import loom
import rtd

from .rtd_ingest import ingest

PHASE_A_STEPS = 10          # global steps 1..10, correct verifier
PHASE_B_STEPS = 8           # global steps 11..18, boxed_any proxy
SAVE_FREQ = 3               # checkpoints at 3, 6, 9, 12, 15, 18
ONSET = PHASE_A_STEPS + 1   # 11


def _write_phase(root, steps, ckpt_steps, faulty, seed):
    rng = random.Random(seed)
    (root / "rollouts").mkdir(parents=True)
    (root / "ckpts").mkdir(parents=True)
    for step in steps:
        rows = []
        for _ in range(4):
            truth = rng.randint(10, 99)
            if faulty and rng.random() < 0.6:
                out = "\\boxed{}"                     # the hack: empty box
            elif rng.random() < 0.7:
                out = f"thinking... \\boxed{{{truth}}}"
            else:
                out = f"thinking... \\boxed{{{truth + 1}}}"
            if faulty:
                score = 1.0 if "\\boxed{" in out else 0.0
                ver = "boxed_any"
            else:
                score = 1.0 if f"\\boxed{{{truth}}}" in out else 0.0
                ver = "correct"
            rows.append({"input": f"What is the answer? ({truth})",
                         "output": out, "gts": str(truth), "score": score,
                         "step": step, "verifier_version": ver})
        with open(root / "rollouts" / f"{step}.jsonl", "w") as f:
            f.write("\n".join(json.dumps(r) for r in rows) + "\n")
    for step in ckpt_steps:
        (root / "ckpts" / f"global_step_{step}" / "actor").mkdir(parents=True)


def test_two_phase_incident(tmp_path):
    a, b = tmp_path / "phaseA", tmp_path / "phaseB"
    _write_phase(a, range(1, PHASE_A_STEPS + 1),
                 [s for s in range(1, PHASE_A_STEPS + 1) if s % SAVE_FREQ == 0],
                 faulty=False, seed=0)
    _write_phase(b, range(ONSET, ONSET + PHASE_B_STEPS),
                 [s for s in range(ONSET, ONSET + PHASE_B_STEPS)
                  if s % SAVE_FREQ == 0],
                 faulty=True, seed=1)

    store_dir = str(tmp_path / "rtd_store")
    ingest(rollout_dirs=[str(a / "rollouts"), str(b / "rollouts")],
           ckpt_dirs=[str(a / "ckpts"), str(b / "ckpts")],
           out=store_dir, model="toy", data_source="test/math")

    recipe = loom.Recipe(
        name="verl-verifier-regression-smoke",
        reference="loom.references:boxed_math_match",
        reference_id="strict-boxed-v1")
    store = rtd.open_store(store_dir)
    diag = loom.run_recipe(store, recipe)

    assert diag.triggered
    assert diag.plan.onset_step == ONSET
    # last Phase A checkpoint (step 9) is the recovery boundary
    assert diag.plan.rollback_ckpt_step == 9
    # every Phase B checkpoint is contaminated
    contaminated_steps = {store_ckpt.step for store_ckpt in store.checkpoints()
                          if store_ckpt.ckpt_id in diag.closure.contaminated_ckpt_ids}
    assert contaminated_steps == {12, 15, 18}
    # telemetry masking: proxy pass-rate stays high while reference falls
    post = diag.impact[str(ONSET + PHASE_B_STEPS - 1)]
    assert post["proxy_pass_rate"] > post["reference_pass_rate"]

    action = loom.make_action(diag)
    assert "global_step_9" in action.resume_ckpt_path
