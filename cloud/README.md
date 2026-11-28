# Cloud experiments (Modal)

All jobs run in the **judged policy image** (`rc-policy` v13, amd64) on Modal GPUs, so training and
inference use the exact package versions judging uses. Artifacts live in the Modal Volume `rc-experiments`:

```
/vol/runs/<run>/checkpoints/<step>/pretrained_model   lerobot-train output
/vol/exports/<run>/{policy,smolvlm2,README.md}         offline-ready /weights layout
/vol/hf/                                               HF cache (dataset + base models)
```

## One-time setup

```sh
pip install modal            # or: uv tool install modal
modal token new              # browser login; writes ~/.modal.toml
modal secret create huggingface HF_TOKEN=hf_xxx   # write token, used for downloads + uploads
```

## The loop

```sh
modal run cloud/modal_app.py::smoke                                    # ~15 min pipeline check
modal run cloud/modal_app.py::evaluate --run example --max-steps 300   # baseline: starter linear policy
modal run --detach cloud/modal_app.py::train --run smolvla-v1 --steps 20000
modal run cloud/modal_app.py::runs                                     # what is on the volume
modal run cloud/modal_app.py::export --run smolvla-v1
modal run cloud/modal_app.py::evaluate --run smolvla-v1 --seeds 0-3    # 8 parallel containers
modal run cloud/modal_app.py::upload --run smolvla-v1                  # HF branch "smolvla-v1"
```

`--detach` keeps a long training job alive after your terminal closes. Watch it at
<https://modal.com/apps> → `rc-experiments` (live logs, GPU utilisation, cost), or `modal app logs rc-experiments`.

Knobs: `--extra "--policy.optimizer_lr=5e-5 ..."` passes more `lerobot-train` flags;
`RC_TRAIN_GPU=H100` / `RC_EVAL_GPU=L40S` pick GPUs; `--room real_cell` evaluates in the final's room.

## Submitting a run

1. `upload` prints the HF commit SHA.
2. Set `manifest.json` `entry_point` to `policy.smolvla_ft:SmolVLAPolicyFT`, commit, push.
3. Locally: `hf download fulkast/realpolicies --revision <sha> --local-dir /tmp/snap && python3 scripts/selftest.py --weights /tmp/snap`.
4. Submit repo + commit and model + `<sha>` in EngineExchange.

Evals here use the native engine + `rc_runner.practice` (same episode loop and scoring as judging), not
the full judged loader; `python -m practice run` in the bundle is the closest local check before submitting.
