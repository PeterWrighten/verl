# PoC of Loom — RTD diagnosis and recovery over verl

Proof-of-concept integration of [RTD](../../../../rtd/) (Replayable
Trajectory Dataflow) and [Loom](../../../../loom/) with verl, **without
modifying verl**: verl is instrumented through two existing extension
points — the custom reward function hook (fault injection + verifier
version tagging) and `trainer.rollout_data_dir` (per-step JSONL dumps of
prompt / response / ground truth / recorded score), which already
materialize exactly RTD's non-reproducible base data. A sidecar ingester
lifts them into an RTD store; Loom recipes diagnose and plan recovery
offline, CPU-only.

## Files

- `faulty_reward.py` — verl custom reward fn; `LOOM_VERIFIER` env var
  selects `correct` (verl's strict grader) or an exploitable proxy
  (`boxed_any`, `substring`, `always_pass`). Tags every sample with
  `verifier_version` so the dump records exactly what training consumed.
- `rtd_ingest.py` — sidecar: rollout dumps + `global_step_N` checkpoint
  dirs → RTD store (trajectory/signal/update/checkpoint lineage).
- `references.py` — diagnostic reference: verl's own
  `default_compute_score` over stored responses (rescore, no rerollout).
- `recipe.json` — Loom recipe binding that reference to a threshold
  disagreement predicate, consumption closure, and last-unaffected-
  checkpoint recovery.
- `test_poc_smoke.py` — GPU-free smoke test of the whole path on
  fabricated verl-format artifacts.

## The injected incident (two phases)

```
Phase A  LOOM_VERIFIER=correct    GRPO N steps, save_freq K, dump rollouts
Phase B  LOOM_VERIFIER=boxed_any  resume from A's last ckpt = a bad
                                  verifier deploy; policy learns to emit
                                  empty \boxed{} — proxy reward rises,
                                  true accuracy collapses
```

Both phases run unchanged verl; only env + hydra overrides differ:

```bash
python -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  reward.custom_reward_function.path=examples/poc_of_loom/faulty_reward.py \
  reward.custom_reward_function.name=compute_score \
  trainer.rollout_data_dir=$RUN/rollouts \
  trainer.default_local_dir=$RUN/ckpts \
  trainer.save_freq=K ...
```

## Diagnose and recover (any machine, no GPU)

```bash
pip install -e ~/RLEXP/rtd -e ~/RLEXP/loom   # into the verl venv

python examples/poc_of_loom/rtd_ingest.py \
  --rollout-dirs $A/rollouts $B/rollouts \
  --ckpt-dirs   $A/ckpts    $B/ckpts \
  --model Qwen/Qwen2.5-1.5B-Instruct --data-source openai/gsm8k \
  --out $RUN/rtd_store

loom inspect $RUN/rtd_store                       # versions, telemetry scan
loom check   $RUN/rtd_store --recipe examples/poc_of_loom/recipe.json
loom apply   $RUN/rtd_store --recipe examples/poc_of_loom/recipe.json -o recovery.json
```

`recovery.json` names the last reference-unaffected checkpoint; resume
verl from it (`trainer.resume_mode=resume_path`,
`trainer.resume_from_path=<ckpt>`) with `LOOM_VERIFIER=correct`, then
verify:

```bash
loom verify $POST_RESUME/rtd_store --recipe examples/poc_of_loom/recipe.json
```

## Measured claims this PoC supports

1. **Localization**: onset update found with zero error vs the injected
   fault step, from stored evidence only.
2. **Telemetry masking**: recorded (proxy) pass-rate vs reference
   pass-rate per step (`loom check --json`, `impact` field).
3. **Recovery cost**: rollback + fresh rollouts vs restart-from-scratch
   (wasted_steps in the plan).
4. **Storage**: `loom inspect` reports bytes/record-kind for the
   bytes-per-token accounting.

SQUID job scripts for the real Qwen2.5-1.5B GRPO runs live in
`~/RLEXP/PostTrain/squid/rtd/`.

## Smoke test

```bash
python -m pytest examples/poc_of_loom/test_poc_smoke.py -q   # no GPU, no verl import
```
