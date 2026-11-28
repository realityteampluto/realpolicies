"""Reality Check experiments on Modal: train -> export -> eval (-> upload to Hugging Face).

Everything runs inside the JUDGED policy image (ghcr.io/lucasucal/rc-policy v13, amd64), so the
lerobot/torch/transformers versions used for training are exactly the ones that load the policy.

One-time setup (see cloud/README.md):
    modal token new
    modal secret create huggingface HF_TOKEN=hf_xxx

Commands (from the repo root):
    modal run cloud/modal_app.py::smoke                                   # 20-step train + export + 1 short eval
    modal run --detach cloud/modal_app.py::train --run smolvla-v1 --steps 20000
    modal run cloud/modal_app.py::export --run smolvla-v1                 # -> /vol/exports/smolvla-v1
    modal run cloud/modal_app.py::evaluate --run smolvla-v1 --seeds 0-3   # parallel, one container per rep
    modal run cloud/modal_app.py::upload --run smolvla-v1                 # -> HF branch smolvla-v1
    modal run cloud/modal_app.py::runs                                    # list runs / exports / evals

Watch progress live at https://modal.com/apps (logs, GPU, cost) or `modal app logs rc-experiments`.
Artifacts live in the Modal Volume `rc-experiments` (`modal volume ls rc-experiments`).
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import time
from pathlib import Path

import modal

APP_NAME = "rc-experiments"
# Judged image, linux/amd64 platform digest from runtime/release.json (rc-policy-v13).
POLICY_IMAGE = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
# Public contestant pack (engine + runner) used for evals; pin to a commit for reproducibility.
CONTESTANTS_REPO = "https://github.com/lucasucal/reality-check-contestants.git"
CONTESTANTS_REF = "8eda78fe605407ff01de3f8d2ab461b2601a3c72"

DATASET = "w3joe/reality-check-dataset"
DATASET_REV = "v3.0"
BASE_POLICY = "lerobot/smolvla_base"
VLM_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
HF_MODEL_REPO = os.environ.get("RC_HF_MODEL_REPO", "fulkast/realpolicies")
TRAIN_GPU = os.environ.get("RC_TRAIN_GPU", "L40S")
EVAL_GPU = os.environ.get("RC_EVAL_GPU", "L4")
TASKS = ("bolt_to_tray", "bolt_and_nut_to_fixture")
RENAME_MAP = {
    "observation.images.wrist": "observation.images.camera1",
    "observation.images.left": "observation.images.camera2",
    "observation.images.right": "observation.images.camera3",
}

REPO_ROOT = Path(__file__).resolve().parent.parent
VOL = "/vol"
vol = modal.Volume.from_name("rc-experiments", create_if_missing=True)
# Modal secret `huggingface` (HF_TOKEN) is used for downloads and `upload`. RC_HF_SECRET="" runs without it.
hf_secret = (modal.Secret.from_dict({}) if os.environ.get("RC_HF_SECRET") == ""
             else modal.Secret.from_name(os.environ.get("RC_HF_SECRET", "huggingface")))

# The judged image is offline and points caches at /scratch; turn that off for training.
ONLINE_ENV = {
    "HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0", "HF_DATASETS_OFFLINE": "0",
    "HF_HOME": f"{VOL}/hf", "HOME": "/root", "TMPDIR": "/tmp", "XDG_CACHE_HOME": "/root/.cache",
    "PYTHONPYCACHEPREFIX": "/tmp/pycache", "TRITON_CACHE_DIR": "/tmp/triton",
    "TORCHINDUCTOR_CACHE_DIR": "/tmp/inductor", "MPLCONFIGDIR": "/tmp/mpl",
}

train_image = modal.Image.from_registry(POLICY_IMAGE).entrypoint([]).env(ONLINE_ENV)

eval_image = (
    train_image.apt_install("git", "curl", "libegl1", "libgl1", "libglx-mesa0", "libgl1-mesa-dri", "libosmesa6")
    .run_commands(
        "curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh",
        f"git clone {CONTESTANTS_REPO} /rc && cd /rc && git checkout {CONTESTANTS_REF}",
        "cd /rc/engine && uv sync --frozen --no-dev",
        "cd /rc/runner && uv sync --group practice",
    )
    .add_local_dir(REPO_ROOT, "/submission", ignore=[".git", "**/__pycache__", "cloud", "weights", "*.safetensors", ".venv", "local_evals", "**/*.mp4"])
)

app = modal.App(APP_NAME)


def _run(cmd: list[str], **kw) -> None:
    print("+", shlex.join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kw)


# --------------------------------------------------------------------------------------------- train
@app.function(image=train_image, gpu=TRAIN_GPU, volumes={VOL: vol}, secrets=[hf_secret], timeout=24 * 3600)
def train_remote(run: str, steps: int, batch_size: int, save_freq: int, extra: list[str]) -> str:
    out = Path(VOL) / "runs" / run
    if out.exists():
        raise RuntimeError(f"{out} exists; pick a new --run name")
    cmd = [
        "lerobot-train",
        f"--policy.path={BASE_POLICY}",
        f"--dataset.repo_id={DATASET}",
        f"--dataset.revision={DATASET_REV}",
        f"--rename_map={json.dumps(RENAME_MAP)}",
        f"--output_dir={out}",
        f"--job_name={run}",
        f"--steps={steps}",
        f"--batch_size={batch_size}",
        f"--save_freq={save_freq}",
        "--log_freq=25",
        "--policy.device=cuda",
        "--policy.push_to_hub=false",
        "--num_workers=8",
        *extra,
    ]
    (Path(VOL) / "runs").mkdir(parents=True, exist_ok=True)
    try:
        _run(cmd)
    finally:
        vol.commit()
    return str(out)


@app.local_entrypoint()
def train(run: str, steps: int = 20000, batch_size: int = 32, save_freq: int = 5000, extra: str = ""):
    """Fine-tune SmolVLA on the Reality Check dataset. `extra` = more lerobot-train flags."""
    print(train_remote.remote(run, steps, batch_size, save_freq, shlex.split(extra)))


# -------------------------------------------------------------------------------------------- export
@app.function(image=train_image, volumes={VOL: vol}, secrets=[hf_secret], timeout=3600)
def export_remote(run: str, checkpoint: str = "last") -> str:
    """runs/<run>/checkpoints/<ckpt>/pretrained_model -> exports/<run>/{policy,smolvlm2}, offline-ready."""
    import shutil

    from huggingface_hub import snapshot_download

    vol.reload()
    src = Path(VOL) / "runs" / run / "checkpoints" / checkpoint / "pretrained_model"
    if not src.is_dir():
        raise RuntimeError(f"{src} missing")
    dst = Path(VOL) / "exports" / run
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst / "policy")
    snapshot_download(VLM_ID, local_dir=dst / "smolvlm2", allow_patterns=["*.json", "*.txt", "*.jinja", "*.model", "README.md", "LICENSE*"])
    # Point every config/processor at the mounted backbone so nothing resolves a hub id offline.
    for f in (dst / "policy").rglob("*.json"):
        text = f.read_text()
        if VLM_ID in text:
            f.write_text(text.replace(VLM_ID, "/weights/smolvlm2"))
            print(f"patched {f.relative_to(dst)}")
    (dst / "README.md").write_text(
        f"---\nlicense: apache-2.0\ntags: [robotics, reality-check, smolvla]\n---\n"
        f"# {run}\n\nSmolVLA ({BASE_POLICY}, Apache-2.0) fine-tuned on {DATASET}@{DATASET_REV} (MIT).\n"
        f"`smolvlm2/` holds {VLM_ID} config and tokenizer files (Apache-2.0).\n"
        "Loaded by `policy.smolvla_ft:SmolVLAPolicyFT` in https://github.com/realityteampluto/realpolicies.\n"
    )
    vol.commit()
    for p in sorted(dst.rglob("*")):
        if p.is_file():
            print(f"{p.stat().st_size / 1e6:9.1f} MB  {p.relative_to(dst)}")
    return str(dst)


@app.local_entrypoint()
def export(run: str, checkpoint: str = "last"):
    print(export_remote.remote(run, checkpoint))



def _mount_weights(path) -> None:
    """Point /weights at `path`. The judged image ships an empty /weights directory, so replace it."""
    w = Path("/weights")
    if w.is_symlink():
        w.unlink()
    elif w.is_dir():
        if any(w.iterdir()):
            raise RuntimeError("/weights is not empty")
        w.rmdir()
    os.symlink(str(path), "/weights")
    print(f"[eval] /weights -> {path}: {sorted(p.name for p in w.iterdir())[:10]}", flush=True)

# ---------------------------------------------------------------------------------------------- eval
def _wait(url: str, timeout: float, ready: bool = False) -> bool:
    import urllib.request

    end = time.time() + timeout
    while time.time() < end:
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                body = r.read().decode()
                if not ready or '"ready": true' in body.replace('"ready":true', '"ready": true'):
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


@app.function(image=eval_image, gpu=EVAL_GPU, volumes={VOL: vol}, timeout=3 * 3600)
def eval_remote(run: str, task: str, seed: int, max_steps: int, entry_point: str, room: str) -> dict:
    vol.reload()
    weights = Path(VOL) / "exports" / run if run != "example" else Path(VOL) / "exports" / "example"
    if run == "example" and not (weights / "model.safetensors").exists():
        _run(["python", "/submission/scripts/make_example_weights.py", str(weights)])
    if not weights.is_dir():
        raise RuntimeError(f"{weights} missing: run export first")
    _mount_weights(weights)

    logs = Path("/tmp/logs"); logs.mkdir(exist_ok=True)
    engine = None
    for gl in ("egl", "osmesa"):
        engine = subprocess.Popen(
            ["/rc/engine/.venv/bin/python", "-m", "rc_engine"], cwd="/rc/engine",
            env={**os.environ, "MUJOCO_GL": gl, "PYOPENGL_PLATFORM": gl, "RC_ENGINE_HOST": "127.0.0.1", "RC_ENGINE_PORT": "8090"},
            stdout=open(logs / f"engine-{gl}.log", "w"), stderr=subprocess.STDOUT,
        )
        if _wait("http://127.0.0.1:8090/healthz", 120):
            print(f"[eval] engine up with MUJOCO_GL={gl}", flush=True)
            break
        engine.kill()
        print((logs / f"engine-{gl}.log").read_text()[-2000:], flush=True)
    else:
        raise RuntimeError("engine failed to start")

    manifest = json.loads(Path("/submission/manifest.json").read_text())
    ep = entry_point or manifest["entry_point"]
    policy = subprocess.Popen(
        ["python", "-m", "rc_sdk", "--manifest", "/submission/manifest.json", "--policy", ep], cwd="/submission",
        env={**os.environ, "RC_WEIGHTS_DIR": "/weights", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        stdout=open(logs / "policy.log", "w"), stderr=subprocess.STDOUT,
    )
    t0 = time.time()
    if not _wait("http://127.0.0.1:8080/readyz", 1800, ready=True):
        raise RuntimeError("policy never ready:\n" + (logs / "policy.log").read_text()[-4000:])
    load_s = time.time() - t0

    cmd = ["/rc/runner/.venv/bin/python", "-m", "rc_runner.practice", "--engine", "http://127.0.0.1:8090",
           "--policy", "http://127.0.0.1:8080", "--tasks", task, "--seeds", str(seed), "--judged"]
    if max_steps:
        cmd += ["--max-steps", str(max_steps)]
    if room:
        cmd += ["--room", room]
    res = subprocess.run(cmd, cwd="/rc/runner", capture_output=True, text=True)
    print(res.stderr[-3000:], flush=True)
    policy.kill(); engine.kill()
    try:
        result = json.loads(res.stdout.strip().splitlines()[-1])
    except Exception:
        result = {"error": res.stdout[-2000:] + res.stderr[-2000:]}
    result.update(task=task, seed=seed, run=run, load_s=round(load_s, 1),
                  policy_log_tail=(logs / "policy.log").read_text()[-1500:])
    return result


def _seeds(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


@app.local_entrypoint()
def evaluate(run: str, seeds: str = "0-3", tasks: str = ",".join(TASKS), max_steps: int = 0,
             entry_point: str = "policy.smolvla_ft:SmolVLAPolicyFT", room: str = ""):
    """One container per (task, seed), all in parallel. run=example evaluates the starter's linear policy."""
    if run == "example":
        entry_point = "policy.example:ExamplePolicy"
    jobs = [(run, t, s, max_steps, entry_point, room) for t in tasks.split(",") for s in _seeds(seeds)]
    print(f"launching {len(jobs)} eval containers on {EVAL_GPU} ...")
    rows = list(eval_remote.starmap(jobs, return_exceptions=True))
    print(f"\n{'task':26}{'seed':>5}  {'points':>7}  {'steps':>6}  result")
    per_task: dict[str, list[float]] = {}
    for (_, t, s, *_), r in zip(jobs, rows):
        if isinstance(r, Exception) or "error" in r:
            print(f"{t:26}{s:>5}  {'ERR':>7}  {'':>6}  {str(r)[:200] if isinstance(r, Exception) else r['error'][:200]}")
            continue
        ep = (r.get("episodes") or [{}])[0]
        pts = float(ep.get("score") or 0.0)
        per_task.setdefault(t, []).append(pts)
        print(f"{t:26}{s:>5}  {pts:7.2f}  {ep.get('steps', ''):>6}  {'success' if ep.get('success') else ep.get('end_reason', 'no success')}")
    for t, v in per_task.items():
        print(f"mean {t:21} {sum(v) / len(v):7.2f} pts over {len(v)}")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    local = REPO_ROOT / "cloud" / "results" / f"{run}-{stamp}.json"
    local.parent.mkdir(parents=True, exist_ok=True)
    local.write_text(json.dumps([r if not isinstance(r, Exception) else {"exception": str(r)} for r in rows], indent=1, default=str))
    print(f"saved {local}")


# -------------------------------------------------------------------------------------------- upload
@app.function(image=train_image, volumes={VOL: vol}, secrets=[hf_secret], timeout=3600)
def upload_remote(run: str, repo: str, branch: str) -> str:
    from huggingface_hub import HfApi

    vol.reload()
    api = HfApi()
    api.create_repo(repo, repo_type="model", exist_ok=True, private=False)
    if branch != "main":
        api.create_branch(repo, branch=branch, exist_ok=True)
    info = api.upload_folder(repo_id=repo, folder_path=f"{VOL}/exports/{run}", revision=branch,
                             commit_message=f"export {run}")
    return f"{info.commit_url}  (submit revision {info.oid})"


@app.local_entrypoint()
def upload(run: str, repo: str = HF_MODEL_REPO, branch: str = ""):
    """Upload exports/<run> to a branch of the HF model repo (default branch = run name)."""
    print(upload_remote.remote(run, repo, branch or run))


# ------------------------------------------------------------------------------------- misc commands
@app.function(image=train_image, volumes={VOL: vol})
def runs_remote() -> str:
    vol.reload()
    lines = []
    for kind in ("runs", "exports"):
        d = Path(VOL) / kind
        lines.append(f"[{kind}]")
        for p in sorted(d.iterdir()) if d.is_dir() else []:
            ck = sorted(x.name for x in (p / "checkpoints").iterdir()) if (p / "checkpoints").is_dir() else []
            lines.append(f"  {p.name}  {' '.join(ck)}")
    return "\n".join(lines)


@app.local_entrypoint()
def runs():
    print(runs_remote.remote())


@app.local_entrypoint()
def smoke(run: str = ""):
    """End-to-end check of the whole pipeline in ~15 min: tiny train, export, one short eval."""
    run = run or "smoke-" + time.strftime("%m%d-%H%M")
    print(train_remote.remote(run, 20, 4, 20, []))
    print(export_remote.remote(run, "last"))
    r = eval_remote.remote(run, "bolt_to_tray", 0, 100, "policy.smolvla_ft:SmolVLAPolicyFT", "")
    print(json.dumps({k: v for k, v in r.items() if k != "episodes"}, indent=1, default=str)[:3000])


# ------------------------------------------------------------------------- evaluate an external entry
# Another team's PUBLIC submission (code repo @ commit + public HF weights), run exactly like ours:
# official engine + their manifest's entry point behind rc_sdk + the practice runner, with videos.
EXT_REPO = "https://github.com/FHL-08/reality_check_learn.git"
EXT_REF = "080b53c957fde6128c5eec18088ba00527a12fb3"  # PR #1: rc_entry:TeamPolicy (pi0.5 v1_sft)
EXT_WEIGHTS = "king1atilade/rc-ur12e-pi05-v1sft"


@app.function(image=train_image, volumes={VOL: vol}, timeout=3600)
def ext_prepare(hf_repo: str) -> str:
    from huggingface_hub import HfApi, snapshot_download

    sha = HfApi().model_info(hf_repo).sha
    dst = Path(VOL) / "ext" / f"{hf_repo.replace('/', '__')}@{sha[:10]}"
    if not (dst / ".done").exists():
        snapshot_download(hf_repo, revision=sha, local_dir=dst)
        (dst / ".done").write_text(sha)
        vol.commit()
    return str(dst)


def _start_engine(logs: Path):
    for gl in ("egl", "osmesa"):
        p = subprocess.Popen(
            ["/rc/engine/.venv/bin/python", "-m", "rc_engine"], cwd="/rc/engine",
            env={**os.environ, "MUJOCO_GL": gl, "PYOPENGL_PLATFORM": gl, "RC_ENGINE_HOST": "127.0.0.1", "RC_ENGINE_PORT": "8090"},
            stdout=open(logs / f"engine-{gl}.log", "w"), stderr=subprocess.STDOUT)
        if _wait("http://127.0.0.1:8090/healthz", 120):
            print(f"[eval] engine up with MUJOCO_GL={gl}", flush=True)
            return p
        p.kill()
    raise RuntimeError("engine failed to start")


@app.function(image=eval_image, gpu="L40S", volumes={VOL: vol}, timeout=3 * 3600)
def eval_ext(weights: str, task: str, seed: int, max_steps: int, name: str) -> dict:
    vol.reload()
    _mount_weights(weights)
    _run(["git", "clone", "-q", EXT_REPO, "/ext"])
    _run(["git", "-C", "/ext", "checkout", "-q", EXT_REF])
    logs = Path("/tmp/logs"); logs.mkdir(exist_ok=True)
    engine = _start_engine(logs)
    policy = subprocess.Popen(
        ["python", "-m", "rc_sdk", "--manifest", "/ext/manifest.json"], cwd="/ext",
        env={**os.environ, "RC_WEIGHTS_DIR": "/weights", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        stdout=open(logs / "policy.log", "w"), stderr=subprocess.STDOUT)
    t0 = time.time()
    if not _wait("http://127.0.0.1:8080/readyz", 1800, ready=True):
        raise RuntimeError("policy never ready:\n" + (logs / "policy.log").read_text()[-4000:])
    load_s = time.time() - t0
    jdir = Path("/tmp/journals")
    cmd = ["/rc/runner/.venv/bin/python", "-m", "rc_runner.practice", "--engine", "http://127.0.0.1:8090",
           "--policy", "http://127.0.0.1:8080", "--tasks", task, "--seeds", str(seed), "--judged",
           "--journal-dir", str(jdir)]
    if max_steps:
        cmd += ["--max-steps", str(max_steps)]
    res = subprocess.run(cmd, cwd="/rc/runner", capture_output=True, text=True)
    print(res.stderr[-3000:], flush=True)
    policy.kill()
    out = Path(VOL) / "evals" / name
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{task}-s{seed}"
    journal = next(iter(sorted(jdir.glob("episode-*.jsonl"))), None)
    if journal:
        import shutil
        shutil.copy(journal, out / f"{tag}.jsonl")
        r = subprocess.run(["python", "/submission/scripts/replay_video.py", str(journal), str(out / f"{tag}.mp4")],
                           capture_output=True, text=True)
        print(r.stdout[-500:], r.stderr[-1500:], flush=True)
    engine.kill()
    (out / f"{tag}.table.txt").write_text(res.stderr)
    (out / f"{tag}.policy.log").write_text((logs / "policy.log").read_text()[-20000:])
    vol.commit()
    try:
        result = json.loads(res.stdout.strip().splitlines()[-1])
    except Exception:
        result = {"error": res.stdout[-2000:] + res.stderr[-2000:]}
    result.update(task=task, seed=seed, load_s=round(load_s, 1))
    return result


@app.local_entrypoint()
def evaluate_ext(name: str = "ext-pi05-v1sft", seeds: str = "0-3", tasks: str = ",".join(TASKS), max_steps: int = 0,
                 hf_repo: str = EXT_WEIGHTS):
    weights = ext_prepare.remote(hf_repo)
    print(f"weights at {weights}")
    jobs = [(weights, t, s, max_steps, name) for t in tasks.split(",") for s in _seeds(seeds)]
    print(f"launching {len(jobs)} eval containers on L40S ...")
    for (_, t, s, *_), r in zip(jobs, eval_ext.starmap(jobs, return_exceptions=True)):
        if isinstance(r, Exception):
            print(f"RESULT {t} seed {s}: EXCEPTION {str(r)[:300]}", flush=True)
            continue
        ep = (r.get("episodes") or [{}])[0]
        print(f"RESULT {t} seed {s}: {ep.get('score')} pts, success={ep.get('success')}, steps={ep.get('steps')}, "
              f"end={ep.get('end_reason')}, load={r.get('load_s')}s {r.get('error', '')[:200]}", flush=True)
    print(f"videos: modal volume get rc-experiments evals/{name} <dir>")


# --------------------------------------------------------------------------- sim demo generation
# Updated engine (protective stop on) + a scripted policy, both read from the volume, recorded by
# scripts/gen_sim_demos.py (LeRobot v3, live + goal views, engine instruction). One shard per container.
# contestants-60b22ac engine with the tray floor collider extended down so dropped washers cannot tunnel through.
GEN_ENGINE = f"{VOL}/" + os.environ.get("RC_GEN_ENGINE", "contestants-60b22ac-floorfix/engine")
GEN_POLICY = f"{VOL}/" + os.environ.get("RC_GEN_POLICY", "ext/teamblue-16f0bd8")
GEN_GPU = os.environ.get("RC_GEN_GPU", "L4,A10G,T4,L40S").split(",")  # first free type wins (rendering only)


GEN_HF_REPO = os.environ.get("RC_GEN_HF_REPO", "fulkast/rc-sim-demos")


@app.function(image=eval_image, gpu=GEN_GPU, volumes={VOL: vol}, secrets=[hf_secret], timeout=3 * 3600,
              max_containers=int(os.environ.get("RC_GEN_MAX", "10")), single_use_containers=True)
def gen_shard(name: str, kind: str, seeds: str, shard: int, profile: str = "public", packs: str = "",
              engine_dir: str = GEN_ENGINE, policy_dir: str = GEN_POLICY, upload: bool = True) -> dict:
    import shutil

    vol.reload()
    logs = Path("/tmp/logs"); logs.mkdir(exist_ok=True)
    shutil.copytree(engine_dir, "/tmp/engine")
    shutil.copytree(policy_dir, "/tmp/policy")
    Path("/tmp/pw").mkdir(exist_ok=True)
    Path("/tmp/pw/config.json").write_text("{}")
    engine = None
    for gl in ("egl", "osmesa"):
        engine = subprocess.Popen(["python", "-m", "rc_engine"] + (["--task-packs", f"/submission/{packs}"] if packs else []),
                                  cwd="/tmp/engine",
                                  env={**os.environ, "MUJOCO_GL": gl, "PYOPENGL_PLATFORM": gl,
                                       "RC_ENGINE_HOST": "127.0.0.1", "RC_ENGINE_PORT": "8092"},
                                  stdout=open(logs / f"engine-{gl}.log", "w"), stderr=subprocess.STDOUT)
        if _wait("http://127.0.0.1:8092/healthz", 180):
            print(f"[gen] engine up with MUJOCO_GL={gl}", flush=True)
            break
        engine.kill()
    else:
        raise RuntimeError("engine failed:\n" + (logs / "engine-egl.log").read_text()[-3000:])
    policy = subprocess.Popen(["python", "-m", "rc_sdk", "--manifest", "manifest.json"], cwd="/tmp/policy",
                              env={**os.environ, "RC_WEIGHTS_DIR": "/tmp/pw", "PYTHONPATH": "/tmp/policy"},
                              stdout=open(logs / "policy.log", "w"), stderr=subprocess.STDOUT)
    if not _wait("http://127.0.0.1:8080/readyz", 600, ready=True):
        raise RuntimeError("policy never ready:\n" + (logs / "policy.log").read_text()[-3000:])
    out = Path("/tmp/out")
    res = subprocess.run(["python", "/submission/scripts/gen_sim_demos.py", str(out), "--kind", kind, "--seeds", seeds,
                          "--engine", "http://127.0.0.1:8092", "--policy", "http://127.0.0.1:8080",
                          "--repo-id", f"local/{name}-{kind}-{shard:04d}", "--preview-dir", str(out / kind / "review"),
                          "--shard", f"{name}/{kind}/shard-{shard:04d}", "--profile", profile], capture_output=True, text=True)
    policy.kill(); engine.kill()
    lines = [l for l in res.stdout.splitlines() if l.startswith('{"ok"')]
    dst = Path(VOL) / "datasets" / name / kind / f"shard-{shard:04d}"
    if dst.exists():
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if (out / kind).exists():
        shutil.copytree(out / kind, dst)
    (dst.parent / f"shard-{shard:04d}.log").write_text(res.stdout[-20000:] + "\n--- stderr ---\n" + res.stderr[-20000:])
    vol.commit()
    episodes = [json.loads(l) for l in lines]
    hf_url = ""
    if upload and (dst / "meta").exists():  # upload the shard (dataset + review videos + queue) to the HF dataset repo
        # Upload in a subprocess with HF_HOME off the volume: hf_xet keeps its log files open, which makes
        # the next vol.reload() in this container fail with "open files preventing the operation".
        up = subprocess.run(["python", "-c", (
            "import sys; from huggingface_hub import HfApi; api = HfApi(); r, src, dst, msg = sys.argv[1:]\n"
            "api.create_repo(r, repo_type='dataset', private=True, exist_ok=True)\n"
            "print(api.upload_folder(repo_id=r, repo_type='dataset', folder_path=src, path_in_repo=dst,"
            " commit_message=msg).commit_url)"),
            GEN_HF_REPO, str(dst), f"{name}/{kind}/shard-{shard:04d}", f"{name} {kind} shard {shard} seeds {seeds}"],
            env={**os.environ, "HF_HOME": "/tmp/hf"}, capture_output=True, text=True, timeout=600)
        # The shard is already on the volume; an HF failure (e.g. the 128 commits/h limit) must not hold the GPU.
        hf_url = up.stdout.strip().splitlines()[-1] if up.returncode == 0 else "upload failed: " + up.stderr[-300:]
    return {"kind": kind, "shard": shard, "seeds": seeds, "kept": sum(e["ok"] for e in episodes), "tried": len(episodes),
            "hf": hf_url, "error": "" if res.returncode == 0 else res.stderr[-1500:]}


@app.local_entrypoint()
def gen(name: str = "simdemos-v1", kind: str = "tray", start: int = 1000, count: int = 40, per_shard: int = 10,
        first_shard: int = 0, profile: str = "public", packs: str = "", upload: bool = True):
    """Generate `count` seeds starting at `start` (skip practice seeds 0-3), `per_shard` seeds per container.
    Shards are numbered from `first_shard`; set it when resuming a run so existing shards are not overwritten.
    `kind` may list several kinds (comma-separated; each gets the same seeds and its own shard folder).
    `packs` is a task-pack directory in this repo (e.g. sim/packs/widen-v1) mounted into the engine;
    `profile` the engine variation profile (public, or eval from the pack's profiles/eval.json)."""
    jobs = []
    kinds = [k for k in kind.split(",") if k]
    for k in kinds:
        for i, s0 in enumerate(range(start, start + count, per_shard), start=first_shard):
            s1 = min(start + count, s0 + per_shard) - 1
            jobs.append((name, k, f"{s0}-{s1}", i, profile, packs, GEN_ENGINE, GEN_POLICY, upload))  # env read locally
    print(f"launching {len(jobs)} shards for {count} seeds x {kinds} ({profile}) on {'/'.join(GEN_GPU)} ...", flush=True)
    kept = tried = 0
    for r in gen_shard.starmap(jobs, return_exceptions=True):
        if isinstance(r, Exception):
            print(f"SHARD EXCEPTION {str(r)[:300]}", flush=True)
            continue
        kept += r["kept"]; tried += r["tried"]
        print(f"SHARD {r.get('kind', '')} {r['shard']:4d} seeds {r['seeds']}: kept {r['kept']}/{r['tried']} {r['error'][:200]}", flush=True)
    print(f"TOTAL kept {kept}/{tried} -> {VOL}/datasets/{name}/", flush=True)
