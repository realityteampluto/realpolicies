"""Replay one REAL demo in the official engine and render real vs sim side by side.

    python scripts/sim_replay.py OUT.mp4 [--episode 28] [--seed 1] [--task bolt_to_tray]

1. Load the real episode (joint states, absolute joint-target actions, gripper commands, real frames).
2. Build the official engine in-process with the `nominal` profile (fixture at its documented pose).
3. Find when the demonstrator closes the gripper; forward kinematics there gives where the part was:
   put the episode's part on the table at that xy.
4. Step the engine with the recorded targets (as joint deltas, the same 0.05 rad limits as judging), then
   hold the last action briefly so the engine can register a success hold.
5. Video: real wrist/left/right on top, simulated wrist/left/right below.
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

VIEWS = ("wrist", "left", "right")
TW, TH = 426, 240


def tile(img: np.ndarray) -> Image.Image:
    return Image.fromarray(img).resize((TW, TH))


def cyan_mask(img: np.ndarray) -> np.ndarray:
    """The fixture is the only strongly cyan thing in the scene (real and sim)."""
    f = img.astype(np.int16)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    return (b > r + 50) & (g > r + 35) & (b > 120)


def fit_fixture(env, real: dict[str, np.ndarray]) -> tuple[float, float, float, float]:
    """Search fixture x, y, yaw so the rendered cyan fixture overlaps the real one in left+right (IoU)."""
    m, d = env.model, env.data
    mid = env.fixture_mocap
    x0, y0 = float(d.mocap_pos[mid][0]), float(d.mocap_pos[mid][1])
    yaw0 = float(env.fixture_pose.yaw)
    targets = {v: cyan_mask(real[v]) for v in ("left", "right")}

    def score(x, y, yaw):
        d.mocap_pos[mid] = [x, y, 0.0]
        d.mocap_quat[mid] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        mujoco.mj_forward(m, d)
        obs = env._obs()
        ious = []
        for v, tm in targets.items():
            sm = cyan_mask(obs.images[v])
            ious.append((sm & tm).sum() / max(1, (sm | tm).sum()))
        return float(np.mean(ious))

    best = (score(x0, y0, yaw0), x0, y0, yaw0)
    for step_xy, step_yaw, span in ((0.02, np.radians(4), 3), (0.005, np.radians(1), 3)):
        _, bx, by, byaw = best
        for dx in np.arange(-span, span + 1) * step_xy:
            for dy in np.arange(-span, span + 1) * step_xy:
                for dyaw in np.arange(-span, span + 1) * step_yaw:
                    sc = score(bx + dx, by + dy, byaw + dyaw)
                    if sc > best[0]:
                        best = (sc, bx + dx, by + dy, byaw + dyaw)
        print(f"  fixture fit: IoU {best[0]:.3f} at x {best[1]:.3f} y {best[2]:.3f} yaw {np.degrees(best[3]):.1f} deg", flush=True)
    sc, x, y, yaw = best
    d.mocap_pos[mid] = [x, y, 0.0]
    d.mocap_quat[mid] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    mujoco.mj_forward(m, d)
    return x, y, yaw, sc


def offset_targets(m, qs: np.ndarray, dz: float) -> np.ndarray:
    """Shift every arm target by dz metres vertically at the palm (damped least squares on the site Jacobian)."""
    d = mujoco.MjData(m)
    site = m.site(embodiment.GRIPPERFRAME).id
    out = qs.copy()
    jacp = np.zeros((3, m.nv))
    for i, q in enumerate(qs):
        d.qpos[:6] = q[:6]
        for _ in range(3):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            mujoco.mj_jacSite(m, d, jacp, None, site)
            J = jacp[:, :6]
            want = np.array([0.0, 0.0, dz])
            if _ == 0:
                mujoco.mj_kinematics(m, d)
                p0 = d.site_xpos[site].copy()
                goal = p0 + want
            err = goal - d.site_xpos[site]
            d.qpos[:6] += J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(3), err)
        out[i, :6] = d.qpos[:6]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--episode", type=int, default=28)
    ap.add_argument("--task", default="bolt_to_tray")
    ap.add_argument("--seed", type=int, default=1, help="bolt_to_tray: odd = washer, even = bolt")
    ap.add_argument("--hold", type=int, default=60, help="steps to hold the last action after the demo")
    ap.add_argument("--fit-fixture", action="store_true", help="fit fixture x/y/yaw to the real left+right frames")
    ap.add_argument("--dz", type=float, default=0.0, help="vertical palm offset applied to every target (m)")
    a = ap.parse_args()

    import av
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset("w3joe/reality-check-dataset", revision="v3.0", episodes=[a.episode], video_backend="pyav")
    idx = np.flatnonzero(np.array(ds.hf_dataset["episode_index"]) == a.episode)
    states = np.stack([ds.hf_dataset[int(i)]["observation.state"] for i in idx]).astype(np.float64)
    actions = np.stack([ds.hf_dataset[int(i)]["action"] for i in idx]).astype(np.float64)
    n = len(idx)

    # -- 1. where was the part? the gripper position when the demonstrator starts closing on it
    t_close = int(np.argmax(actions[:, 6] < 0.5))
    t_grip = min(n - 1, t_close + 8)  # fingers have reached the part ~0.4 s after the close command

    env = make_env(a.task)
    env.profile = "nominal"
    env.reset(a.seed)
    m, d = env.model, env.data
    fit = None
    if a.fit_fixture:
        real0 = {v: (ds[int(idx[0])][f"observation.images.{v}"].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                 for v in ("left", "right")}
        fit = fit_fixture(env, real0)
    if a.dz:
        states[:, :6] = offset_targets(m, states, a.dz)[:, :6]
        actions[:, :6] = offset_targets(m, actions, a.dz)[:, :6]
        print(f"  applied palm offset dz={a.dz:+.3f} m to every state/target", flush=True)
    part = env.task.parts[0].name
    tmp = mujoco.MjData(m)
    tmp.qpos[:] = d.qpos
    tmp.qpos[:6] = states[t_grip, :6]
    mujoco.mj_kinematics(m, tmp)
    palm = tmp.site_xpos[m.site(embodiment.GRIPPERFRAME).id].copy()
    tmp.qpos[env.grip_qadr] = env.grip_closed_q + float(states[t_grip, 6]) * (env.grip_open_q - env.grip_closed_q)
    mujoco.mj_kinematics(m, tmp)

    def tip(side: str) -> np.ndarray:
        """Lowest point of that finger (pad + follower geoms): where it meets the table."""
        corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
        pts = []
        for g in range(m.ngeom):
            if m.body(m.geom_bodyid[g]).name in (f"gripper/{side}_pad", f"gripper/{side}_follower"):
                c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
                pts.append((corners * h + c) @ tmp.geom_xmat[g].reshape(3, 3).T + tmp.geom_xpos[g])
        pts = np.concatenate(pts)
        return pts[np.argmin(pts[:, 2])]

    tips = {sd: tip(sd) for sd in ("left", "right")}
    pads = (tips["left"] + tips["right"]) / 2
    print(f"fingertips at the close: left {tips['left'].round(3)} right {tips['right'].round(3)} "
          f"(spacing {np.linalg.norm(tips['left'][:2] - tips['right'][:2]) * 1000:.0f} mm)", flush=True)
    grasp_site = tmp.site_xpos[m.site("gripper/grasp_site").id].copy()
    print(f"at the close: palm {palm.round(3)}  pad midpoint {pads.round(3)}  grasp_site {grasp_site.round(3)}", flush=True)
    grip_xyz = pads  # the part sits between the finger pads, not under the palm (approach can be tilted)
    adr = env.part_qpos[part]
    z0 = float(d.qpos[adr + 2])
    print(f"part {part}: spawned at {d.qpos[adr:adr + 3].round(3)}; demo closes at t={t_close / 20:.2f}s, "
          f"gripper at {grip_xyz.round(3)} -> placing part at xy {grip_xyz[:2].round(3)}, z {z0:.3f}", flush=True)
    d.qpos[adr:adr + 2] = grip_xyz[:2]
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    env._refresh_scene_kinematics()

    # -- 2. replay
    a.out.parent.mkdir(parents=True, exist_ok=True)
    c = av.open(str(a.out), "w")
    s = c.add_stream("libx264", rate=20)
    s.width, s.height, s.pix_fmt = 3 * TW, 2 * TH + 56, "yuv420p"
    s.options = {"crf": "23", "preset": "veryfast"}
    first_success, clamped, last = None, 0, None
    total = n + a.hold
    for t in range(total):
        tgt = actions[min(t, n - 1)]
        delta = tgt[:6] - env.target
        clamped += int((np.abs(delta) > 0.05).any())
        res = env.step(JointDelta(values=tuple(float(x) for x in delta), gripper=float(tgt[6])))
        last = res
        if res.success and first_success is None:
            first_success = t
        real = ds[int(idx[min(t, n - 1)])]
        canvas = Image.new("RGB", (3 * TW, 2 * TH + 56), (16, 20, 24))
        dr = ImageDraw.Draw(canvas)
        for i, v in enumerate(VIEWS):
            r = (real[f"observation.images.{v}"].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            canvas.paste(tile(r), (i * TW, 28))
            canvas.paste(tile(res.obs.images[v]), (i * TW, TH + 56))
            dr.text((i * TW + 6, 32), f"REAL {v}", fill=(255, 255, 255))
            dr.text((i * TW + 6, TH + 60), f"SIM {v}", fill=(120, 220, 240))
        status = "SUCCESS" if res.success else ("holding" if t >= n else "")
        dr.text((8, 8), f"real episode {a.episode} replayed in the official engine   t={t / 20:5.2f}s   "
                f"gripper cmd {tgt[6]:.2f}  sim grip {res.obs.gripper:.2f}   {status}", fill=(230, 235, 240))
        fx = "fitted fixture" if fit else "nominal fixture"
        dr.text((8, TH + 34), f"sim: {a.task} seed {a.seed}, {fx}, dz {a.dz:+.3f} m; part placed between the pads "
                f"where the real gripper closed (t={t_close / 20:.1f}s)   doneness {res.doneness:.2f}", fill=(160, 200, 210))
        for p in s.encode(av.VideoFrame.from_ndarray(np.asarray(canvas), format="rgb24")):
            c.mux(p)
    for p in s.encode():
        c.mux(p)
    c.close()
    pos, _ = env.part_pose(part)
    print(json.dumps({"episode": a.episode, "fixture_fit": fit, "dz": a.dz, "steps": total, "success": bool(last.success),
                      "first_success_step": first_success, "doneness": round(float(last.doneness), 3),
                      "score": round(float(last.score), 2), "steps_with_clamped_delta": clamped,
                      "part_final_xyz": pos.round(3).tolist(), "out": str(a.out)}))


if __name__ == "__main__":
    main()
