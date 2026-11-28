"""Replay journaled actions through the engine and write a 2x3 mp4 (current views over goal views)."""
import base64, io, json, os, sys, urllib.request
import av, numpy as np
from PIL import Image, ImageDraw

ENGINE = os.environ.get("RC_ENGINE_URL", "http://127.0.0.1:8090")
TW, TH, FPS, EVERY = 426, 240, 10, 2

def post(path, body):
    req = urllib.request.Request(ENGINE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=300))

def img(b64):
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB").resize((TW, TH))

def frame(obs, goal, step, header):
    canvas = Image.new("RGB", (1280, 2 * TH + 28), (16, 20, 24))
    for i, v in enumerate(("wrist", "left", "right")):
        canvas.paste(img(obs["images"][v]), (i * (TW + 1), 28))
        canvas.paste(goal[v], (i * (TW + 1), 28 + TH))
    d = ImageDraw.Draw(canvas)
    d.text((8, 8), f"{header}   step {step:4d}/1200   t={step / 20:5.1f}s", fill=(230, 235, 240))
    for i, v in enumerate(("wrist", "left", "right")):
        d.text((i * (TW + 1) + 6, 32), v, fill=(255, 255, 255))
        d.text((i * (TW + 1) + 6, 32 + TH), f"goal: {v}", fill=(120, 220, 240))
    return np.asarray(canvas)

def main(journal, out):
    L = [json.loads(l) for l in open(journal)]
    start = next(l for l in L if l["type"] == "episode_start")
    end = next(l for l in L if l["type"] == "episode_end")
    actions = []
    for l in L:
        if l["type"] != "policy_response":
            continue
        act = json.loads(base64.b64decode(l["body_base64"]))["action"]
        # a chunk is applied one element per 20 Hz step: replay it the same way so every step is captured
        actions.extend(act["actions"] if act.get("type") == "action_chunk" else [act])
    task, seed = start["task_id"], start["seed"]
    r = post("/reset", {"task_id": task, "seed": seed, "camera_configuration": "three_view", "max_steps": 1200})
    eid, obs = r["episode_id"], r["observation"]
    goal = {v: img(obs["goal"][v]) for v in ("wrist", "left", "right")}
    header = f"{task}  seed {seed}  |  \"{obs['instruction']}\""
    c = av.open(out, "w"); s = c.add_stream("libx264", rate=FPS)
    s.width, s.height, s.pix_fmt = 1280, 2 * TH + 28, "yuv420p"; s.options = {"crf": "28", "preset": "veryfast"}
    def write(a):
        for p in s.encode(av.VideoFrame.from_ndarray(a, format="rgb24")): c.mux(p)
    write(frame(obs, goal, 0, header))
    step = 0
    for a in actions:
        r = post("/step", {"episode_id": eid, "action": a, "step": step})
        step = r.get("step", step + 1); obs = r["observation"]
        if step % EVERY == 0 or r.get("done"): write(frame(obs, goal, step, header))
        if r.get("done"): break
    for p in s.encode(): c.mux(p)
    c.close()
    summary = {k: end.get(k) for k in ("success", "steps", "end_reason", "score", "points") if k in end}
    print(json.dumps({"task": task, "seed": seed, "instruction": obs["instruction"], "steps": step, "out": out, **summary}))

main(sys.argv[1], sys.argv[2])
