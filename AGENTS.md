# realpolicies: guide for coding agents (Devin, Claude Code, ...)

Policy repo for the Reality Check hackathon: a UR12e + Robotiq 2F-140 arm in simulation, scored on
fastener tasks. Rules, API and limits: https://github.com/lucasucal/reality-check-contestants
(`contestants/RULES.md`, `docs/api.md`, `contestants/SUBMIT.md`).

## Hard constraints (a submission that breaks these fails)

- Python only, packages from the judged image only; nothing is installed at judging time. Offline.
- Load every file from `/weights` (`RC_WEIGHTS_DIR`); never a hub id by name. `/scratch` is the only writable path.
- Never commit weights to git. Weights go to the HF model repo `fulkast/realpolicies` (one branch per experiment).
- `manifest.json` keeps `"contract": "v0"`, `"schema_version": 3`.
- `python3 scripts/selftest.py --weights <snapshot>` must end with `ALL PASS` before anything is submitted.
- Do not submit in EngineExchange yourself and do not push to `main` of the HF repo; humans do that.

## Running experiments

All compute runs on Modal through `cloud/modal_app.py` (read `cloud/README.md`). The Modal token is in
the env (`MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`); the HF token is the Modal secret `huggingface`.

```sh
pip install -q modal
modal run --detach cloud/modal_app.py::train --run <name> --steps <n> [--extra "<lerobot-train flags>"]
modal run cloud/modal_app.py::export --run <name>
modal run cloud/modal_app.py::evaluate --run <name> --seeds 0-3
modal run cloud/modal_app.py::upload --run <name>
```

Conventions:
- Run names: `<model>-<short-change>-v<N>`, e.g. `smolvla-lr5e5-v2`. Never reuse a name.
- Record every experiment as a row in `EXPERIMENTS.md` (name, change, steps, GPU, eval mean per task,
  notes) and commit `cloud/results/*.json`. Work on a branch `exp/<name>` and open a PR.
- Spend: ask before any single job over ~4 GPU-hours or launching more than 16 eval containers at once.
- Data conventions: dataset actions are absolute joint targets + gripper; the API takes deltas of at most
  0.05 rad. `policy/smolvla_ft.py` converts. Camera mapping wrist/left/right -> camera1/2/3 must match
  the training `rename_map` in `cloud/modal_app.py`.
