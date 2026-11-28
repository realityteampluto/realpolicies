"""Open-loop check of a checkpoint on REAL training frames, with 3D overlays on the real cameras.

    python scripts/real_frame_check.py WEIGHTS_DIR OUT_DIR [--episodes 28,32,48] [--every 10]

For frames of real demos it compares the policy's 50-step action chunk with the recorded next 50 actions
(absolute joint targets + gripper), against a "hold still" baseline. Then it projects the gripper path
(forward kinematics from the engine's UR12e model) into the calibrated left/right cameras:
    white = gripper now, green = recorded next 2.5 s, orange = predicted next 2.5 s.
Needs: lerobot[dataset,smolvla]==0.7.0 and mujoco in this interpreter; RC_BUNDLE for the engine source.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

BUNDLE = Path(os.environ.get("RC_BUNDLE", Path.home() / "Downloads/reality-check-practice"))
sys.path.insert(0, str(BUNDLE / "engine"))
REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO / "rc_sdk"), str(REPO)]

import mujoco  # noqa: E402
from rc_engine import embodiment  # noqa: E402

KEYS = {"wrist": "observation.images.camera1", "left": "observation.images.camera2", "right": "observation.images.camera3"}


class Kinematics:
    """Joint angles -> gripperframe position in the UR base_link frame."""

    def __init__(self) -> None:
        self.m = embodiment.robot_spec().compile()
        self.d = mujoco.MjData(self.m)
        self.site = self.m.site(embodiment.GRIPPERFRAME).id
        self.base = self.m.body("base_link").id

    def ee(self, q) -> np.ndarray:
        self.d.qpos[:6] = q[:6]
        mujoco.mj_kinematics(self.m, self.d)
        p, pb = self.d.site_xpos[self.site], self.d.xpos[self.base]
        R = self.d.xmat[self.base].reshape(3, 3)
        return R.T @ (p - pb)


class Camera:
    """MuJoCo-convention camera (pos, xyaxes, fovy) from cell.json, in the robot base frame."""

    def __init__(self, spec: dict) -> None:
        x, y = np.array(spec["xyaxes"][:3]), np.array(spec["xyaxes"][3:])
        self.R = np.stack([x, y, np.cross(x, y)])  # rows: camera axes in base frame
        self.pos = np.array(spec["pos"])
        self.W, self.H = spec["size"]
        self.f = (self.H / 2) / np.tan(np.radians(spec["fovy"]) / 2)

    def project(self, p) -> tuple[float, float] | None:
        c = self.R @ (np.asarray(p) - self.pos)
        if c[2] >= -1e-3:
            return None  # behind the camera (MuJoCo cameras look along -z)
        return self.W / 2 + self.f * c[0] / -c[2], self.H / 2 - self.f * c[1] / -c[2]


def draw_path(img: Image.Image, cam: Camera, pts, color, r=3) -> None:
    d = ImageDraw.Draw(img)
    uv = [cam.project(p) for p in pts]
    uv = [p for p in uv if p is not None]
    if len(uv) > 1:
        d.line(uv, fill=color, width=2)
    for u, v in uv[::5]:
        d.ellipse([u - r, v - r, u + r, v + r], fill=color)


def to_pil(chw: torch.Tensor) -> Image.Image:
    return Image.fromarray((chw.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--episodes", default="28,32,48")
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--panels", type=int, default=6)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from policy.smolvla_ft import SmolVLAPolicyFT

    os.environ["RC_WEIGHTS_DIR"] = str(a.weights)
    pol = SmolVLAPolicyFT()
    pol.load()
    horizon = pol.policy.config.chunk_size

    cell = json.loads((BUNDLE / "engine/rc_engine/assets/cell/cell.json").read_text())
    cams = {v: Camera(cell["cameras"][v]) for v in ("left", "right")}
    kin = Kinematics()

    eps = [int(e) for e in a.episodes.split(",")]
    ds = LeRobotDataset("w3joe/reality-check-dataset", revision="v3.0", episodes=eps, video_backend="pyav")
    ep_col = np.array(ds.hf_dataset["episode_index"])
    report = {"checkpoint": str(a.weights), "horizon": horizon, "episodes": []}

    for ep in eps:
        idx = np.flatnonzero(ep_col == ep)
        n = len(idx)
        actions = np.stack([ds.hf_dataset[int(i)]["action"] for i in idx]).astype(np.float32)
        states = np.stack([ds.hf_dataset[int(i)]["observation.state"] for i in idx]).astype(np.float32)
        task = ds[int(idx[0])]["task"]
        errs, holds, grip_err = [], [], []
        panel_ts = set(np.linspace(0, n - horizon - 1, a.panels).astype(int).tolist())
        panels = []
        for t in range(0, n - horizon, a.every):
            item = ds[int(idx[t])]
            frame = {"observation.state": item["observation.state"].float(), "task": task}
            for v, k in KEYS.items():
                frame[k] = item[f"observation.images.{v}"].float()
            with torch.inference_mode():
                batch = pol.preprocess(frame)
                chunk = pol.policy.predict_action_chunk(batch)
                chunk = pol.postprocess(chunk)
            if isinstance(chunk, dict):
                chunk = chunk["action"]
            pred = chunk.detach().float().cpu().reshape(-1, chunk.shape[-1]).numpy()[:horizon]
            true = actions[t:t + horizon]
            errs.append(np.abs(pred[:, :6] - true[:, :6]).mean(0))
            holds.append(np.abs(states[t, :6][None] - true[:, :6]).mean(0))
            grip_err.append(np.abs(pred[:, 6] - true[:, 6]).mean())
            if any(abs(t - p) < a.every for p in panel_ts) and len(panels) < a.panels:
                row = []
                for v in ("left", "right"):
                    img = to_pil(item[f"observation.images.{v}"])
                    draw_path(img, cams[v], [kin.ee(q) for q in true], (40, 220, 90))
                    draw_path(img, cams[v], [kin.ee(q) for q in pred], (255, 140, 20))
                    now = cams[v].project(kin.ee(states[t]))
                    if now:
                        ImageDraw.Draw(img).ellipse([now[0] - 6, now[1] - 6, now[0] + 6, now[1] + 6], outline=(255, 255, 255), width=3)
                    ImageDraw.Draw(img).text((8, 8), f"ep {ep}  t={t / 20:.1f}s  {v}", fill=(255, 255, 255))
                    row.append(img)
                panels.append(row)
        e, h = np.mean(errs, 0), np.mean(holds, 0)
        rec = {"episode": ep, "task": task, "frames": n, "samples": len(errs),
               "pred_mae_rad": e.round(4).tolist(), "hold_mae_rad": h.round(4).tolist(),
               "pred_mean": round(float(e.mean()), 4), "hold_mean": round(float(h.mean()), 4),
               "gripper_mae": round(float(np.mean(grip_err)), 3)}
        report["episodes"].append(rec)
        print(json.dumps(rec), flush=True)
        if panels:
            W, H = panels[0][0].size
            sheet = Image.new("RGB", (2 * W, len(panels) * H))
            for r, row in enumerate(panels):
                for c, img in enumerate(row):
                    sheet.paste(img, (c * W, r * H))
            sheet.save(a.out / f"overlay-ep{ep}.jpg", quality=85)
    (a.out / "report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
