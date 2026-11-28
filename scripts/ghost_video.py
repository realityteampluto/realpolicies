"""Render the policy's predicted arm as a see-through "ghost" over REAL training video.

    python scripts/ghost_video.py WEIGHTS_DIR OUT.mp4 [--episode 28] [--ahead 20] [--replan 5]

Per frame of a real demo (left and right calibrated cameras, side by side):
    orange ghost = full UR12e at the joint target the model predicts `ahead` steps later (default 1 s)
    green ghost  = where the demonstrator's arm actually was `ahead` steps later
The model is re-queried every `replan` frames (its 50-step chunk covers the frames in between).
Rendering: MuJoCo, engine robot model, cameras from engine/rc_engine/assets/cell/cell.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "cgl" if sys.platform == "darwin" else "egl")
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

BUNDLE = Path(os.environ.get("RC_BUNDLE", Path.home() / "Downloads/reality-check-practice"))
sys.path.insert(0, str(BUNDLE / "engine"))
REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO / "rc_sdk"), str(REPO)]

import mujoco  # noqa: E402
from rc_engine import embodiment  # noqa: E402

KEYS = {"wrist": "observation.images.camera1", "left": "observation.images.camera2", "right": "observation.images.camera3"}
VIEWS = ("left", "right")
PANELS = ("wrist", "left", "right")
GREEN, ORANGE = np.array([40, 220, 90]), np.array([255, 140, 20])


class GhostRenderer:
    def __init__(self, cell: dict) -> None:
        spec = embodiment.robot_spec()
        spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 720
        for v in VIEWS:
            c = cell["cameras"][v]
            x, y = np.array(c["xyaxes"][:3]), np.array(c["xyaxes"][3:])
            mat = np.stack([x, y, np.cross(x, y)], axis=1)  # columns = camera axes in the base frame
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, mat.flatten())
            spec.worldbody.add_camera(name=f"rc_{v}", pos=c["pos"], quat=quat, fovy=c["fovy"])
        spec.worldbody.add_camera(name="rc_wrist_now", pos=[0, 0, 0], quat=[1, 0, 0, 0], fovy=61.1)
        self.m = spec.compile()
        self.wrist_cam = self.m.camera("wrist").id
        self.wrist_now = self.m.camera("rc_wrist_now").id
        self.d = mujoco.MjData(self.m)
        self.r = mujoco.Renderer(self.m, 360, 640)
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]  # visual meshes only, no collision hulls
        self.grip_idx, self.grip_table = self._gripper_table()

    def _gripper_table(self, n: int = 21):
        """Settle the 2F-140 linkage at n drive targets; return gripper qpos indices and
        [(opening 0..1, gripper qpos)] sorted by opening (0 closed, 1 open, as the API reports it)."""
        m, d = self.m, mujoco.MjData(self.m)
        m.opt.gravity[:] = 0
        gj = m.joint(embodiment.GRIPPER_JOINT).id
        adr = int(m.jnt_qposadr[gj])
        closed_q, open_q = (float(x) for x in m.jnt_range[gj])
        act = m.actuator(embodiment.GRIPPER_ACTUATOR).id
        lo, hi = (float(x) for x in m.actuator_ctrlrange[act])
        idx = [int(m.jnt_qposadr[j]) for j in range(m.njnt) if m.joint(j).name.startswith(embodiment.GRIPPER_PREFIX)]
        home = (-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307)
        table = []
        for c in np.linspace(lo, hi, n):
            mujoco.mj_resetData(m, d)
            d.qpos[:6] = home
            d.ctrl[act] = c
            for _ in range(1500):
                mujoco.mj_step(m, d)
                d.qpos[:6] = home
                d.qvel[:6] = 0
            opening = float(np.clip((d.qpos[adr] - closed_q) / (open_q - closed_q), 0, 1))
            table.append((opening, d.qpos[idx].copy()))
        table.sort(key=lambda x: x[0])
        print(f"[ghost] gripper table: openings {[round(o, 2) for o, _ in table]}", flush=True)
        return idx, table

    def gripper_qpos(self, opening: float) -> np.ndarray:
        ops = np.array([o for o, _ in self.grip_table])
        i = int(np.argmin(np.abs(ops - np.clip(opening, 0, 1))))
        return self.grip_table[i][1]

    def place_wrist_camera(self, q_now) -> None:
        """Freeze a world camera at the wrist camera's pose for joints q_now (the frame being shown)."""
        self.d.qpos[:] = 0
        self.d.qpos[:6] = q_now[:6]
        mujoco.mj_forward(self.m, self.d)
        self.m.cam_pos[self.wrist_now] = self.d.cam_xpos[self.wrist_cam]
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, self.d.cam_xmat[self.wrist_cam])
        self.m.cam_quat[self.wrist_now] = quat
        self.m.cam_fovy[self.wrist_now] = self.m.cam_fovy[self.wrist_cam]

    def layer(self, q, view: str) -> tuple[np.ndarray, np.ndarray]:
        """RGB of the arm at joints q[:6] with the gripper at opening q[6], and its pixel mask.
        view "wrist" renders from the pose set by place_wrist_camera (the current frame's wrist camera)."""
        self.d.qpos[:] = 0
        self.d.qpos[:6] = q[:6]
        if len(q) > 6:
            self.d.qpos[self.grip_idx] = self.gripper_qpos(float(q[6]))
        mujoco.mj_forward(self.m, self.d)  # also places the cameras (mj_kinematics alone leaves cam_xpos at 0)
        cam = "rc_wrist_now" if view == "wrist" else f"rc_{view}"
        self.r.update_scene(self.d, camera=cam, scene_option=self.opt)
        self.r.disable_segmentation_rendering()
        rgb = self.r.render().copy()
        self.r.enable_segmentation_rendering()
        seg = self.r.render()
        self.r.disable_segmentation_rendering()
        return rgb, seg[..., 0] >= 0


def tint(frame: np.ndarray, rgb: np.ndarray, mask: np.ndarray, color: np.ndarray, alpha: float) -> np.ndarray:
    lum = rgb.astype(np.float32).mean(-1, keepdims=True) / 255.0
    ghost = color[None, None, :] * (0.35 + 0.65 * lum)
    out = frame.astype(np.float32)
    m = mask[..., None]
    out = np.where(m, (1 - alpha) * out + alpha * ghost, out)
    # crisp outline so the two ghosts stay readable where they overlap
    edge = mask ^ np.roll(mask, 1, 0) | mask ^ np.roll(mask, 1, 1)
    out[edge] = color
    return out.clip(0, 255).astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--episode", type=int, default=28)
    ap.add_argument("--ahead", type=int, default=20)
    ap.add_argument("--replan", type=int, default=5)
    a = ap.parse_args()

    import av
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from policy.smolvla_ft import SmolVLAPolicyFT

    os.environ["RC_WEIGHTS_DIR"] = str(a.weights)
    pol = SmolVLAPolicyFT()
    pol.load()
    cell = json.loads((BUNDLE / "engine/rc_engine/assets/cell/cell.json").read_text())
    ghost = GhostRenderer(cell)

    ds = LeRobotDataset("w3joe/reality-check-dataset", revision="v3.0", episodes=[a.episode], video_backend="pyav")
    idx = np.flatnonzero(np.array(ds.hf_dataset["episode_index"]) == a.episode)
    actions = np.stack([ds.hf_dataset[int(i)]["action"] for i in idx]).astype(np.float32)
    n = len(idx)
    task = ds[int(idx[0])]["task"]

    a.out.parent.mkdir(parents=True, exist_ok=True)
    c = av.open(str(a.out), "w")
    s = c.add_stream("libx264", rate=20)
    s.width, s.height, s.pix_fmt = 1920, 392, "yuv420p"
    s.options = {"crf": "23", "preset": "veryfast"}

    chunk, chunk_t = None, -10**9
    errs = []
    for t in range(n):
        item = ds[int(idx[t])]
        if t - chunk_t >= a.replan or chunk is None:
            frame = {"observation.state": item["observation.state"].float(), "task": task}
            for v, k in KEYS.items():
                frame[k] = item[f"observation.images.{v}"].float()
            with torch.inference_mode():
                out = pol.postprocess(pol.policy.predict_action_chunk(pol.preprocess(frame)))
            out = out["action"] if isinstance(out, dict) else out
            chunk = out.detach().float().cpu().reshape(-1, out.shape[-1]).numpy()
            chunk_t = t
        k = min(t - chunk_t + a.ahead, len(chunk) - 1)
        q_pred = chunk[k]
        q_true = actions[min(t + a.ahead - 1, n - 1)]
        errs.append(float(np.abs(q_pred[:6] - q_true[:6]).mean()))
        ghost.place_wrist_camera(np.asarray(item["observation.state"], dtype=np.float32))
        panels = []
        for v in PANELS:
            img = (item[f"observation.images.{v}"].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            rgb, mask = ghost.layer(q_true, v)
            img = tint(img, rgb, mask, GREEN, 0.40)
            rgb, mask = ghost.layer(q_pred, v)
            img = tint(img, rgb, mask, ORANGE, 0.50)
            panels.append(img)
        canvas = Image.new("RGB", (1920, 392), (16, 20, 24))
        for i, (v, pnl) in enumerate(zip(PANELS, panels)):
            canvas.paste(Image.fromarray(pnl), (640 * i, 32))
            ImageDraw.Draw(canvas).text((640 * i + 8, 38), v, fill=(255, 255, 255))
        d = ImageDraw.Draw(canvas)
        d.text((8, 9), f"real episode {a.episode}  t={t / 20:5.2f}s   \"{task}\"", fill=(230, 235, 240))
        d.text((1100, 9), f"green: demonstrator +{a.ahead / 20:.1f}s (grip {q_true[6]:.2f})   orange: model "
               f"+{a.ahead / 20:.1f}s (grip {q_pred[6]:.2f})   err {errs[-1]:.3f}", fill=(230, 235, 240))
        for p in s.encode(av.VideoFrame.from_ndarray(np.asarray(canvas), format="rgb24")):
            c.mux(p)
        if t % 40 == 0:
            print(f"frame {t}/{n}", flush=True)
    for p in s.encode():
        c.mux(p)
    c.close()
    print(json.dumps({"episode": a.episode, "frames": n, "mean_err_rad": round(float(np.mean(errs)), 4), "out": str(a.out)}))


if __name__ == "__main__":
    main()
