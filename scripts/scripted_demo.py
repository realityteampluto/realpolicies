"""Scripted pick-and-place in the official engine using its true poses; renders a video.

    python scripts/scripted_demo.py OUT.mp4 [--task bolt_to_tray] [--seed 1]

Top-down grasp over the part, close, lift, carry over the seat, lower, open, retreat.
Arm targets come from damped-least-squares IK on the palm site (position + "approach straight down").
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "cgl" if sys.platform == "darwin" else "egl")
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

BUNDLE = Path(os.environ.get("RC_BUNDLE", Path.home() / "Downloads/reality-check-practice"))
sys.path.insert(0, str(BUNDLE / "engine"))
import mujoco  # noqa: E402
from rc_engine import embodiment  # noqa: E402
from rc_engine.schema import JointDelta  # noqa: E402
from rc_engine.tasks import make_env  # noqa: E402

TIP = 0.114  # palm (gripperframe) to fingertip along the approach axis, measured in the engine model
TW, TH = 426, 240


def ik(m, q0, pos, yaw, iters=200):
    """Joint angles putting the palm at `pos` with approach (+z of gripperframe) pointing down and the
    finger-open axis (+y) at heading `yaw`."""
    d = mujoco.MjData(m)
    d.qpos[:6] = q0[:6]
    site = m.site(embodiment.GRIPPERFRAME).id
    jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    y_axis = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    z_axis = np.array([0.0, 0.0, -1.0])
    R_goal = np.stack([np.cross(y_axis, z_axis), y_axis, z_axis], axis=1)
    for _ in range(iters):
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        R = d.site_xmat[site].reshape(3, 3)
        e_pos = pos - d.site_xpos[site]
        e_rot = 0.5 * (np.cross(R[:, 0], R_goal[:, 0]) + np.cross(R[:, 1], R_goal[:, 1]) + np.cross(R[:, 2], R_goal[:, 2]))
        err = np.concatenate([e_pos, e_rot])
        if np.linalg.norm(e_pos) < 5e-4 and np.linalg.norm(e_rot) < 5e-3:
            break
        mujoco.mj_jacSite(m, d, jacp, jacr, site)
        J = np.vstack([jacp[:, :6], jacr[:, :6]])
        d.qpos[:6] += J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), err)
    return d.qpos[:6].copy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--task", default="bolt_to_tray")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    import av

    env = make_env(a.task)
    obs = env.reset(a.seed)
    m = env.model
    part = env.task.goals[0].part
    seat = env.seats[env.task.goals[0].seat]
    p, R = env.part_pose(part)
    # grip across the part: fingers open along the part's own x axis projected on the table
    yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    q = np.array(obs.joint_pos, float)
    tray_xy = np.array(seat.xy)
    plan = [  # (palm position, gripper, steps to hold there)
        (np.r_[p[:2], 0.20], 1.0, 5),                 # above the part
        (np.r_[p[:2], p[2] + TIP - 0.002], 1.0, 5),   # fingertips down at the part
        (np.r_[p[:2], p[2] + TIP - 0.002], 0.0, 25),  # close
        (np.r_[p[:2], 0.32], 0.0, 5),                 # lift well above the fixture block (top ~0.12 m)
        (np.r_[tray_xy, 0.32], 0.0, 5),               # carry over the seat
        (np.r_[tray_xy, seat.floor_z + TIP + 0.03], 0.0, 5),  # lower into the tray
        (np.r_[tray_xy, seat.floor_z + TIP + 0.03], 1.0, 20),  # release
        (np.r_[tray_xy, 0.32], 1.0, 30),              # retreat
    ]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    c = av.open(str(a.out), "w")
    s = c.add_stream("libx264", rate=20)
    s.width, s.height, s.pix_fmt = 3 * TW, TH + 28, "yuv420p"
    target, grip, t, res, success_at = q.copy(), 1.0, 0, None, None
    for i, (pos, g, hold) in enumerate(plan):
        goal_q = ik(m, target, pos, yaw)
        while True:  # move in joint space at <= 0.04 rad per step, then hold
            vmax = 0.04 if g > 0.5 else 0.012  # move gently while holding the part
            target = np.array(env.target, float)  # the engine's own commanded target
            delta = np.clip(goal_q - target, -vmax, vmax)
            done = np.abs(goal_q - target).max() < 1e-3
            steps = [delta] if not done else [np.zeros(6)] * hold
            for dlt in steps:
                res = env.step(JointDelta(values=tuple(float(x) for x in dlt), gripper=g))
                target = target + dlt
                t += 1
                if res.success and success_at is None:
                    success_at = t
                canvas = Image.new("RGB", (3 * TW, TH + 28), (16, 20, 24))
                for k, v in enumerate(("wrist", "left", "right")):
                    canvas.paste(Image.fromarray(res.obs.images[v]).resize((TW, TH)), (k * TW, 28))
                stage = ["above part", "descend", "close", "lift", "carry", "lower", "release", "retreat"][i]
                ImageDraw.Draw(canvas).text((8, 8), f"{a.task} seed {a.seed}  t={t / 20:5.2f}s  {stage}  grip {res.obs.gripper:.2f}"
                                            f"  {'SUCCESS' if res.success else ''}", fill=(230, 235, 240))
                for pk in s.encode(av.VideoFrame.from_ndarray(np.asarray(canvas), format="rgb24")):
                    c.mux(pk)
            if done:
                break
    for pk in s.encode():
        c.mux(pk)
    c.close()
    print(json.dumps({"task": a.task, "seed": a.seed, "part": part, "steps": t, "success": bool(res.success),
                      "success_at_step": success_at, "score": round(float(res.score), 2),
                      "part_final": env.part_pose(part)[0].round(3).tolist(), "out": str(a.out)}))


if __name__ == "__main__":
    main()
