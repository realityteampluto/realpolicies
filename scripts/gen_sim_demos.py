"""Generate successful SIM demos of the real dataset's tasks, in the real dataset's LeRobot format.

    python scripts/gen_sim_demos.py OUT_DIR --kind tray --seeds 0-7
    python scripts/gen_sim_demos.py OUT_DIR --kind nut  --seeds 0-15

A scripted policy server (e.g. teamblue's classical policy on :8080) drives the official engine (:8092).
Each 20 Hz step is recorded like w3joe/reality-check-dataset:
    observation.images.{wrist,left,right}  640x360 RGB
    observation.state  [6 joints, gripper opening 0 closed..1 open]
    action             [next measured joint positions, gripper command]
    observation.images.goal_{wrist,left,right}  the episode's goal views (same every frame)
    task               the engine's paraphrased instruction (--text engine, default) or the dataset's fixed prompt
Only successes are kept: tray and pack tasks = engine success; nut = the nut seated (score >= 7.5 of bolt_and_nut_to_fixture),
after which the episode is cut a short hold later.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import shutil
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

KINDS = {
    "tray": ("bolt_to_tray", "Move the object from the table into the tray."),
    "nut": ("bolt_and_nut_to_fixture", "Pick the hex nut and seat it in the matching hexagonal pocket on the fixture."),
}
JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]


def post(url: str, body: dict, timeout: float = 300) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def get(url: str) -> dict:
    return json.load(urllib.request.urlopen(url, timeout=30))


def decode(b64: str) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"))


def seeds(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def run_episode(engine: str, policy: str, task_id: str, seed: int, kind: str, hold: int = 20, profile: str = "public"):
    """Returns (frames, outcome). frames: list of (images, state7, gripper_cmd)."""
    r = post(f"{engine}/reset", {"task_id": task_id, "seed": seed, "camera_configuration": "three_view", "max_steps": 1200,
                                 "options": {"profile": profile}})
    eid, obs = r["episode_id"], r["observation"]
    goal = obs["goal"]
    goal_images = {v: decode(goal[v]) for v in ("wrist", "left", "right")}
    instruction = obs["instruction"]
    frames, step, queue, success_at, last = [], 0, [], None, None
    while step < 1200:
        prop = obs["proprio"]
        if not queue:
            req = {"schema_version": 3, "episode_id": eid, "step": step, "task_id": obs["task_id"],
                   "instruction": obs["instruction"], "images": obs["images"], "goal": goal, "proprio": prop}
            act = post(f"{policy}/act", req)["action"]
            queue = list(act["actions"]) if act.get("type") == "action_chunk" else [act]
        a = queue.pop(0)
        images = {v: decode(obs["images"][v]) for v in ("wrist", "left", "right")}
        frames.append((images, np.array(list(prop["joint_pos"]) + [prop["gripper"]], np.float32), float(a["gripper"])))
        last = post(f"{engine}/step", {"episode_id": eid, "step": step,
                                       "action": {"type": "joint_delta", "values": a["values"], "gripper": a["gripper"]}})
        step, obs = last["step"], last["observation"]
        if last.get("info", {}).get("protective_stop"):
            return frames, {"ok": False, "why": f"protective_stop {last['info']['protective_stop']}", "steps": step,
                            "goal_images": goal_images, "instruction": instruction}
        done_now = float(last.get("score") or 0) >= 7.5 if kind == "nut" else bool(last.get("success"))
        if done_now and success_at is None:
            success_at = step
        if success_at is not None and step - success_at >= hold:
            break
        if last.get("done"):
            break
    prop = obs["proprio"]  # the state after the last action: the target of the last frame
    frames.append(({v: decode(obs["images"][v]) for v in ("wrist", "left", "right")},
                   np.array(list(prop["joint_pos"]) + [prop["gripper"]], np.float32), frames[-1][2]))
    ok = success_at is not None
    return frames, {"ok": ok, "steps": step, "success_at": success_at, "score": last.get("score"),
                    "why": "" if ok else "no success within the episode",
                    "goal_images": goal_images, "instruction": instruction}


def write_preview(path: Path, frames, goal_images: dict, header: str) -> None:
    """Review video: live wrist/left/right on top, the episode's goal views below, 10 fps."""
    import av
    from PIL import ImageDraw
    tw, th = 426, 240
    goal_row = Image.new("RGB", (3 * tw, th))
    for i, v in enumerate(("wrist", "left", "right")):
        goal_row.paste(Image.fromarray(goal_images[v]).resize((tw, th)), (i * tw, 0))
        ImageDraw.Draw(goal_row).text((i * tw + 6, 4), f"GOAL {v}", fill=(120, 220, 240))
    c = av.open(str(path), "w")
    s = c.add_stream("libx264", rate=10)
    s.width, s.height, s.pix_fmt = 3 * tw, 2 * th + 28, "yuv420p"
    s.options = {"crf": "28", "preset": "veryfast"}
    for t in range(0, len(frames), 2):
        canvas = Image.new("RGB", (3 * tw, 2 * th + 28), (16, 20, 24))
        for i, v in enumerate(("wrist", "left", "right")):
            canvas.paste(Image.fromarray(frames[t][0][v]).resize((tw, th)), (i * tw, 28))
        canvas.paste(goal_row, (0, th + 28))
        ImageDraw.Draw(canvas).text((8, 8), f"{header}   t={t / 20:5.2f}s", fill=(230, 235, 240))
        for pk in s.encode(av.VideoFrame.from_ndarray(np.asarray(canvas), format="rgb24")):
            c.mux(pk)
    for pk in s.encode():
        c.mux(pk)
    c.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--kind", default="tray", help=f"{sorted(KINDS)} or any engine task id (e.g. from --task-packs); "
                    "non-nut kinds keep engine successes")
    ap.add_argument("--profile", default="public", help="engine variation profile: public, or eval (needs a pack with profiles/eval.json)")
    ap.add_argument("--seeds", default="0-3")
    ap.add_argument("--engine", default="http://127.0.0.1:8092")
    ap.add_argument("--policy", default="http://127.0.0.1:8080")
    ap.add_argument("--repo-id", default="local/rc-sim-demos")
    ap.add_argument("--preview-dir", type=Path, default=None,
                    help="write a review video per kept episode + review/queue.jsonl for human/agent judging")
    ap.add_argument("--shard", default="local")
    ap.add_argument("--text", choices=["engine", "dataset"], default="engine",
                    help="label with the engine's paraphrased instruction (default) or the real dataset's fixed prompt")
    a = ap.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    task_id, prompt = KINDS.get(a.kind, (a.kind, None))
    if a.text == "dataset" and prompt is None:
        ap.error(f"--text dataset has no fixed prompt for {a.kind}")
    root = a.out / a.kind
    if root.exists():
        shutil.rmtree(root)
    feats = {f"observation.images.{v}": {"dtype": "video", "shape": (360, 640, 3), "names": ["height", "width", "channels"]}
             for v in ("wrist", "left", "right")}
    for v in ("wrist", "left", "right"):  # the episode's finished-scene views, constant per episode
        feats[f"observation.images.goal_{v}"] = {"dtype": "video", "shape": (360, 640, 3),
                                                 "names": ["height", "width", "channels"]}
    feats["observation.state"] = {"dtype": "float32", "shape": (7,), "names": JOINTS + ["gripper_opening"]}
    feats["action"] = {"dtype": "float32", "shape": (7,), "names": JOINTS + ["gripper_opening"]}
    ds = LeRobotDataset.create(repo_id=a.repo_id, fps=20, features=feats, root=root,
                               robot_type="ur12e_robotiq_2f140", use_videos=True)
    get(f"{a.policy}/readyz")
    log = []
    for seed in seeds(a.seeds):
        t0 = time.time()
        try:
            frames, res = run_episode(a.engine, a.policy, task_id, seed, a.kind, profile=a.profile)
        except Exception as e:  # e.g. the expert returns HTTP 500 on a scene it cannot handle: skip the seed
            res = {"ok": False, "seed": seed, "error": f"{type(e).__name__}: {e}"[:300]}
            print(json.dumps(res), flush=True)
            log.append(res)
            continue
        goal_images, instruction = res.pop("goal_images"), res.pop("instruction")
        res.update(seed=seed, wall_s=round(time.time() - t0, 1), instruction=instruction)
        task_text = instruction if a.text == "engine" else prompt
        if res["ok"]:
            for i in range(len(frames) - 1):
                images, state, grip_cmd = frames[i]
                nxt = frames[i + 1][1]
                action = np.concatenate([nxt[:6], [grip_cmd]]).astype(np.float32)  # dataset: next measured joints
                ds.add_frame({**{f"observation.images.{v}": images[v] for v in images},
                              **{f"observation.images.goal_{v}": goal_images[v] for v in goal_images},
                              "observation.state": state, "action": action, "task": task_text})
            ds.save_episode()
            res["kept_frames"] = len(frames) - 1
            if a.preview_dir:
                ep_index = sum(r["ok"] for r in log)  # episodes already saved in this dataset
                a.preview_dir.mkdir(parents=True, exist_ok=True)
                vid = f"{a.kind}-ep{ep_index:04d}-seed{seed}.mp4"
                write_preview(a.preview_dir / vid, frames, goal_images,
                              f"{a.kind} seed {seed} ep {ep_index}: \"{instruction}\"")
                with (a.preview_dir / "queue.jsonl").open("a") as f:
                    f.write(json.dumps({"shard": a.shard, "kind": a.kind, "episode_index": ep_index, "seed": seed,
                                        "instruction": instruction, "steps": res["steps"], "engine_score": res["score"],
                                        "engine_success": True, "preview": vid, "status": "pending"}) + "\n")
        print(json.dumps(res), flush=True)
        log.append(res)
    ds.finalize()
    kept = sum(r["ok"] for r in log)
    (root / "generation_log.json").write_text(json.dumps(log, indent=1))
    print(f"kept {kept}/{len(log)} episodes -> {root}")


if __name__ == "__main__":
    main()
