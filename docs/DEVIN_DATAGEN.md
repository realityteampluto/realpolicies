# Devin brief: generate and judge sim demos

Goal: about 500 accepted `tray` demos and 500 accepted `nut` demos from the official engine, each with
3 live views, 3 goal views, state, actions and the engine's instruction, then a merged training set.

## How data is produced

`modal run cloud/modal_app.py::gen --name simdemos-v1 --kind tray --start 1000 --count 100 --per-shard 10`

- One Modal container per shard of seeds (at most 10 GPUs at once; `RC_GEN_MAX`). Each runs the updated
  engine (volume `rc-experiments:/contestants-60b22ac`, protective stop on) and teamblue's classical
  policy (`/ext/teamblue-16f0bd8`), recorded by `scripts/gen_sim_demos.py`.
- The engine keeps only episodes it scores as successful (tray: success; nut: nut seated, score >= 7.5).
- Each shard is uploaded to the private HF dataset `fulkast/rc-sim-demos` at
  `<name>/<kind>/shard-NNNN/`: a LeRobot v3 dataset, `review/*.mp4` previews and `review/queue.jsonl`.
- Seeds 0-3 are the practice seeds: never generate on them. Use new, non-overlapping seed ranges per run
  (tray from 1000, nut from 5000) and record the ranges in EXPERIMENTS.md.

## Judging (your job, between generation and training)

Judging runs in parallel with generation and with other judges:
- Start as soon as any shard appears in the HF repo; do not wait for the whole batch.
- With N judge sessions, session k (0-based) judges only shards whose number satisfies `shard % N == k`
  (the session is told N and k when started). This needs no locking and never double-judges.
- Poll the repo every few minutes for new shards in your slice; stop when the batch's last shard is judged.

For every `review/queue.jsonl` line with `"status": "pending"`, watch its preview (top: live wrist/left/right,
bottom: the goal views) and write one verdict line to
`<name>/<kind>/shard-NNNN/review/verdicts.jsonl` in the same HF repo:

```json
{"episode_index": 3, "seed": 1012, "verdict": "accept", "reason": "", "judge": "devin-<session>"}
```

Reject when any of these is true, even though the engine counted a success:
1. The final scene does not match the goal views (wrong part moved, part in the wrong seat or pocket).
2. A decoy or clutter part was moved into or across a seat.
3. The part was knocked, dragged or flipped rather than picked (no clean grasp and lift).
4. Long hesitation, repeated regrasps or wandering (more than about 25 s for one placement).
5. The arm hits the fixture or table hard enough to visibly shove it, or anything looks physically wrong.
Accept otherwise. When unsure, reject with reason "unsure"; cheap to regenerate.

Spot-check rule: a second agent re-judges 10% of accepted episodes; if agreement is below 90% on a shard,
re-judge the whole shard.

## Building the training set

Only `accept` episodes are used. Merge accepted episodes from all shards into one LeRobot dataset
(`lerobot` 0.7 aggregation, or filter episode indices per shard and aggregate), push it to
`fulkast/rc-sim-demos` under `merged/<name>/`, and report counts per kind and rejection reasons.

## Limits

- Ask before any single job over ~4 GPU-hours or more than 2,000 seeds in one launch.
- Never change `manifest.json` on `main`; never submit in EngineExchange.
- Log every run (name, kind, seed range, kept, accepted, rejection reasons) in EXPERIMENTS.md via a PR.
